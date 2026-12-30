"""Residual decomposition of frozen CLIP tokens for SmallCap 7M."""

import math

import torch
from torch import nn
from torch.nn import functional as F

WIDTH, SLOTS = 192, 8


def partition(patches, logits):
    """Competing assignments over slots, then mass-normalized pooling over patches."""
    with torch.autocast(patches.device.type, enabled=False):
        a = logits.float().softmax(-1)
        mix = a / a.sum(1, keepdim=True).clamp_min(1e-6)
        slots = mix.transpose(1, 2) @ patches.float()
        detail = patches.float() - a @ slots
    return a, slots, detail


def collapse_cost(a):
    # Encourage distinct assignments within an image without labeling individual slots.
    def entropy(x):
        return -(x * x.clamp_min(1e-7).log()).sum(-1)

    return 1 + (entropy(a).mean() - entropy(a.mean(1)).mean()) / math.log(a.shape[-1])


class Decomposer(nn.Module):
    """Build a new image memory once per image/prompt, before any beam expands."""

    def __init__(self, width=WIDTH, slots=SLOTS):
        super().__init__()
        self.patch = nn.Linear(768, width, bias=False)
        self.assign = nn.Linear(width, slots, bias=False)
        self.interact = nn.MultiheadAttention(width, 4, batch_first=True)
        self.local = nn.Linear(width, width, bias=False)
        self.region = nn.Linear(width, width, bias=False)
        self.word = nn.Linear(768, width, bias=False)
        self.bias = nn.Parameter(torch.tensor(-1.0))
        self.feedback = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.LayerNorm(width),
            nn.Linear(width, 768, bias=False),
        )
        nn.init.zeros_(self.feedback[-1].weight)

    def forward(self, visual, retrieval, embedding, *, uniform=False):
        # Retrieval contains only distinct BPEs from the four caption prompts.
        # Neither the current reference nor its continuation is an input.
        def norm(x):
            return F.layer_norm(x.float(), (x.shape[-1],))

        p = norm(self.patch(norm(visual[:, 1:])))
        group_logits = self.assign(p)
        if uniform:
            # Post-selection control: each slot receives the same scene mean.
            group_logits = torch.zeros_like(group_logits)
        assignment, slots, detail = partition(p, group_logits)
        s = norm(slots)
        context, _ = self.interact(s, s, s, need_weights=False)
        region = self.region(s + context)
        coarse = assignment @ region
        fine = self.local(norm(detail))
        words = self.word(norm(F.embedding(retrieval.clamp_min(0).long(), embedding)))

        # A token may be supported by just one region. Predict its reference
        # mention rate from visual matches, independently of the other tokens.
        score = ((coarse + fine) @ words.transpose(1, 2)).float() / math.sqrt(
            p.shape[-1]
        )
        logits = score.logsumexp(1) - math.log(score.size(1)) + self.bias
        valid = retrieval >= 0
        # Null entry is always allowed, including for empty retrieval.
        support = score + F.logsigmoid(logits)[:, None, :]
        support = support.masked_fill(~valid[:, None, :], -torch.inf)
        weights = F.pad(support, (0, 1), value=0.0).softmax(-1)[:, :, :-1]
        text = weights @ words
        residual = self.feedback(torch.cat((coarse, fine, text), -1))
        # Preserve original CLS, patch order and shape expected by all 12 bridges.
        corrected = visual[:, 1:].float() + 0.35 * residual.float().tanh()
        memory = torch.cat([visual[:, :1].float(), corrected], dim=1)
        return memory, logits.masked_fill(~valid, 0), assignment


def evidence_loss(logits, targets, weight):
    """IDF-weighted soft consensus. Unmentioned tokens may still be visually valid."""
    values = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), reduction="none"
    )
    return (values * weight).sum() / weight.sum().clamp_min(1)


def losses(model, head, table, rows, tok, prompts, ids, tokens, visual):
    from captions import batch

    x, labels, features = batch(rows, tok, prompts, ids, tokens, visual)
    im = torch.tensor([ids[i] for i in rows], device=x.device)
    emb = model.get_input_embeddings().weight
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
        memory, pred, a = head(features, table.keys[im], emb)
        # Keep autograd through GPT-2 so gradients reach the visual memory and any trainable bridges.
        h = model.transformer(
            x, encoder_hidden_states=memory, use_cache=False
        ).last_hidden_state
        active = labels.ne(-100)
        ce = F.cross_entropy(model.lm_head(h[active]), labels[active])
    mention = evidence_loss(pred, table.rate[im], table.weight[im])
    distinct = collapse_cost(a)
    loss = ce + 0.15 * mention + 0.01 * distinct
    return loss, torch.stack([ce, mention, distinct]).detach()


@torch.inference_mode()
def decode(model, head, tok, table, prompts, visual, pairs, batch_size=32):
    """Each pair indexes the source of image and the source of retrieval separately."""
    from probe_model import pad

    model.eval()
    head.eval()
    emb = model.get_input_embeddings().weight
    order = sorted(range(len(pairs)), key=lambda n: len(prompts[pairs[n][1]]))
    result = [None] * len(order)
    for start in range(0, len(order), batch_size):
        group = order[start : start + batch_size]
        ii, rr = zip(*(pairs[j] for j in group))
        x, mask = pad([prompts[r] for r in rr], visual.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
            memory, _, _ = head(visual[list(ii)], table.keys[list(rr)], emb)
        with torch.autocast("cuda", dtype=torch.float16, enabled=visual.is_cuda):
            y = model.caption(
                x, mask, memory.to(visual.dtype), tok.eos_token_id, tok.pad_token_id
            )
        for j, text in zip(group, tok.batch_decode(y.cpu()), strict=True):
            result[j] = (
                text.replace(tok.pad_token, "").removesuffix(tok.eos_token).strip()
            )
        if start % 800 == 0 or start + batch_size >= len(order):
            print("Decoded", min(len(order), start + batch_size), "/", len(order))
    return result
