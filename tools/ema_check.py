"""Optional small CPU smoke test with actual training rows and held-out validation.
Run after ema_probe.py using the same verified inputs and a separate output path.
No weights or training state are persisted or supplied to the Molab run.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from ema_distill import KD, StudentTeacher, losses
from ema_probe import audit, cases, encode_views, prompt_text
from ema_views import build_views
from probe_model import weights
from storage import digest, write
from transformers import GPT2TokenizerFast


def main(base, annotations, retrieval, gpt, shard, out):
    torch.manual_seed(42)
    for file, items in [
        ("inputs.json", [annotations, retrieval, gpt / "tokenizer.json"]),
        ("probe_inputs.json", [base / "config.json", base / "pytorch_model.bin"]),
    ]:
        keys = json.loads((Path(__file__).parent / file).read_bytes())
        for f in items:
            if digest(f) != keys[("gpt2/" if f.parent == gpt else "") + f.name]:
                raise ValueError(f.name)
    if (
        digest(shard)
        != json.loads((shard.parent / "verified.json").read_bytes())[shard.name]
    ):
        raise ValueError("Feature digest mismatch")
    with np.load(shard) as data:
        index = {int(k): i for i, k in enumerate(data["ids"])}
        images = [
            r
            for r in json.loads(annotations.read_bytes())["images"]
            if r["cocoid"] in index
        ]
        val = cases(images, index)[:128]
        train = [r for r in images if r["split"] in ("train", "restval")]
        random.Random(42).shuffle(train)
        train = train[:64]
        keys = [r["cocoid"] for r in train] + [k for k, _, _ in val]
        assert len(set(keys)) == len(keys)
        visual = torch.from_numpy(data["features"][[index[k] for k in keys]]).float()
    tok = GPT2TokenizerFast.from_pretrained(gpt, local_files_only=True)
    tok.eos_token, tok.pad_token = ".", "!"
    raw = json.loads(retrieval.read_bytes())
    template = Path("src/template.txt").read_text().strip() + " "
    prompts = tok(
        [prompt_text(template, raw[str(k)][:4]) for k in keys], add_special_tokens=False
    )["input_ids"]
    ids = [i for i, r in enumerate(train) for _ in r["sentences"]]
    tokens = tok(
        [" ".join(s["tokens"]) for r in train for s in r["sentences"]],
        add_special_tokens=False,
    )["input_ids"]
    refs, _ = build_views(train, {k: i for i, k in enumerate(keys)}, ids, tok)
    student, enc = weights(base, "cpu")
    del enc
    pair = StudentTeacher(student)
    opt = torch.optim.AdamW(pair.params, lr=1e-5)
    pair.bridge.train()
    start = [p.detach().clone() for p in pair.shadow]
    logs = []
    # One randomly chosen caption per training image. No validation update.
    rng = random.Random(42)
    selected = [
        rng.choice([i for i, key in enumerate(ids) if key == img])
        for img in range(len(train))
    ]
    for i in range(0, len(selected), 8):
        opt.zero_grad(set_to_none=True)
        ce, kd, stats = losses(
            pair, tok, prompts, refs, ids, tokens, visual, selected[i : i + 8]
        )
        (ce + KD * kd).backward()
        torch.nn.utils.clip_grad_norm_(pair.params, 1, error_if_nonfinite=True)
        opt.step()
        pair.update()
        logs.append([ce.item(), kd.item(), *stats.tolist()])
        print("Smoke step", len(logs), logs[-1], flush=True)
    report = audit(
        pair.student,
        pair.teacher,
        val,
        encode_views(val, raw, tok),
        visual,
        list(range(len(train), len(keys))),
        tok.pad_token_id,
        placebo=False,
    )
    report.update(
        steps=len(logs),
        train_images=len(train),
        batch=8,
        lr=1e-5,
        smoke_only=True,
        seed=42,
        train_steps_ce_kd_eligible_used_fixed_broken=logs,
        ema_tensors_changed=sum(
            int(not torch.equal(p, v)) for p, v in zip(pair.shadow, start, strict=True)
        ),
    )
    write(out, report)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k != "train_steps_ce_kd_eligible_used_fixed_broken"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
