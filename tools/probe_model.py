"""Frozen Yova/SmallCap7M, independent of any personal training run."""

import json
import math
import re

import torch
from model import Captioner
from transformers import (
    CLIPVisionConfig,
    CLIPVisionModel,
    GPT2Config,
    GPT2TokenizerFast,
)


def weights(folder, device):
    raw = json.loads((folder / "config.json").read_bytes())
    state = torch.load(
        folder / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    cfg = GPT2Config.from_dict(raw["decoder"])
    assert (cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.cross_attention_reduce_factor) == (
        12,
        12,
        768,
        4,
    )
    cfg.add_cross_attention = False
    model = Captioner(cfg).attach()
    vision = CLIPVisionModel(
        CLIPVisionConfig.from_dict(raw["encoder"]["vision_config"])
    )
    enc, dec = {}, {}
    for name, tensor in state.items():
        if name.startswith("encoder."):
            if not name.endswith(".position_ids"):
                enc["vision_model." + name[8:]] = tensor
            continue
        if not name.startswith("decoder."):
            raise KeyError(name)
        name = name[8:]
        if re.search(r"\.(attn|crossattention)\.(masked_bias|bias)$", name):
            continue  # old causal-mask buffers
        if ".crossattention." in name:
            for old, new in [("q_attn", "q"), ("c_attn", "kv"), ("c_proj", "out")]:
                name = name.replace("." + old + ".", "." + new + ".")
            if name.endswith(".weight"):
                tensor = tensor.T.contiguous()  # Conv1D -> Linear
        dec[name] = tensor
    vision.load_state_dict(enc, strict=True)
    model.load_state_dict(dec, strict=True)
    assert sum(p.numel() for p in model.trainable().values()) == 7094016
    return model.eval().requires_grad_(False).to(device), vision.eval().requires_grad_(
        False
    ).to(device)


def prompts(rows, tokenizer_path, template):
    tok = GPT2TokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
    tok.pad_token, tok.eos_token = "!", "."
    texts = [template.replace("||", "\n\n".join(r["retrieval"]) + ".") for r in rows]
    return tok, tok(texts, add_special_tokens=False)["input_ids"]


def pixels(rgb, device):
    x = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float() / 255
    mean = x.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
    std = x.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
    return (x - mean) / std


def pad(prompts, device):
    w = max(map(len, prompts))
    x = torch.tensor([[0] * (w - len(p)) + p for p in prompts], device=device)
    mask = (
        torch.arange(w, device=device)[None, :]
        >= w - torch.tensor(list(map(len, prompts)), device=device)[:, None]
    )
    return x, mask.long()


def decoded(model, tok, features, contexts, keep=1):
    ids, mask = pad(contexts, features.device)
    seq = model.generate(
        input_ids=ids,
        attention_mask=mask,
        encoder_hidden_states=features,
        max_new_tokens=25,
        num_beams=3,
        num_return_sequences=keep,
        length_penalty=0.0,
        early_stopping=True,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    out = []
    for t in seq[:, ids.shape[1] :].cpu().tolist():
        t = t[: t.index(tok.eos_token_id)] if tok.eos_token_id in t else t
        out.append((tok.decode(t).replace(tok.pad_token, "").strip(), t))
    return [out[i : i + keep] for i in range(0, len(out), keep)]


def replay(model, features, contexts, answers):
    """Attention used to predict each generated token, NOT attention after reading it."""
    ids, mask = pad(contexts, features.device)
    start = ids.shape[1] - 1
    steps = max(1, max(map(len, answers)))
    inputs = torch.tensor(
        [(a + [0] * steps)[: steps - 1] for a in answers],
        dtype=torch.long,
        device=ids.device,
    )
    mask = torch.cat((mask, torch.ones_like(inputs)), 1)
    layers = []

    def read_bridge(layer, args, kwargs):
        def heads(x):
            return x.reshape(len(x), x.size(1), layer.heads, 16).transpose(1, 2).float()

        q = heads(layer.q(args[0][:, start:]))
        k = heads(layer.kv(kwargs["encoder_hidden_states"]).chunk(2, dim=-1)[0])
        with torch.autocast(q.device.type, enabled=False):
            a = (q @ k.transpose(-1, -2) / math.sqrt(16)).softmax(-1)
        layers.append(a.mean(1))

    hooks = [
        b.crossattention.register_forward_pre_hook(read_bridge, with_kwargs=True)
        for b in model.transformer.h
    ]
    try:
        model.transformer(
            torch.cat((ids, inputs), 1),
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0),
            encoder_hidden_states=features,
            use_cache=False,
        )
    finally:
        for h in hooks:
            h.remove()
    result = torch.stack(layers, dim=1)
    if not torch.isfinite(result).all() or not torch.allclose(
        result.sum(-1), torch.ones_like(result[..., 0]), atol=2e-5
    ):
        raise ValueError("Invalid cross-attention")
    return result.cpu().numpy()
