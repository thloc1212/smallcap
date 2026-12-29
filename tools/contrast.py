"""Local visual comparisons between a proposed token and its strongest alternatives."""

import math

from contrast_data import K
from torch import nn
from torch.nn import functional as F


class Contrast(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.word = nn.Linear(768, width, bias=False)
        self.continuation = nn.Linear(768, width, bias=False)
        self.prefix = nn.Linear(768, width, bias=False)
        self.keys = nn.Linear(768, width, bias=False)
        self.values = nn.Linear(768, width, bias=False)
        # The very first forward leaves the released decoder unchanged.
        nn.init.zeros_(self.values.weight)

    def forward(self, visual, spans, embedding, hidden, candidates, details=False):
        """B images, T decoder positions, K candidate ids per position.

        The local evidence score changes sign when two fixed hypotheses swap.
        Reference tokens, ranks and logit gaps are not feature inputs.
        """

        def normalized(x):
            return F.layer_norm(x.float(), (x.size(-1),))

        b, t, k = candidates.shape
        flat = candidates.reshape(b, t * k)
        base = self.word(normalized(F.embedding(flat.long(), embedding)))
        # Retrieved continuation only, never the next tokens of a reference.
        tail = spans[:, :, 1:]
        follow = F.embedding(tail.clamp_min(0).long(), embedding)
        valid = (tail >= 0).unsqueeze(-1)
        follow = normalized(follow) * valid
        follow = self.continuation((follow[:, :, 0] + 0.5 * follow[:, :, 1]) / 1.5)
        hit = (flat[:, :, None] == spans[:, None, :, 0]).to(follow.dtype)
        extra = (hit @ follow) / hit.sum(-1, keepdim=True).clamp_min(1)
        lexical = (base + extra).reshape(b, t, k, -1)
        context = 1 + self.prefix(normalized(hidden)).tanh()
        q = (lexical[:, :, 1:] - lexical[:, :, :1]) * context.unsqueeze(2)
        q = q.flatten(1, 2)
        patches = normalized(visual[:, 1:])  # exclude CLS
        logits = (q @ self.keys(patches).transpose(1, 2)) / math.sqrt(q.size(-1))
        # Both poles of the difference select evidence. Signed values decide which wins.
        attn = (logits.softmax(-1) + (-logits).softmax(-1)) * 0.5
        evidence = attn @ self.values(patches)
        raw = (evidence.float() * q.float()).sum(-1) / math.sqrt(q.size(-1))
        delta = 2 * (raw / 2).tanh().reshape(b, t, k - 1)
        delta = F.pad(delta, (1, 0))
        if details:
            return delta, attn.reshape(b, t, k - 1, 49), hit.any(-1).reshape(b, t, k)
        return delta


def objective(delta, values, target, shuffled, strong):
    """Supervise all covered steps. Ground only contrasts with reference consensus."""
    valid = target >= 0
    pos = target.long().clamp_min(0)
    rival = (pos == 0).long()
    corrected = values.float() + delta

    def get(x, key):
        return x.gather(-1, key.unsqueeze(-1)).squeeze(-1)

    nll = -get(corrected.log_softmax(-1), pos)
    factual = get(delta, pos) - get(delta, rival)
    counter = get(shuffled, pos) - get(shuffled, rival)
    pair = F.softplus(counter - factual) + 0.5 * F.softplus(-factual)
    loss = nll + 0.03 * delta.square().mean(-1)
    strong = strong & valid
    return (loss * valid).sum() / valid.sum().clamp_min(1) + 0.2 * (
        pair * strong
    ).sum() / strong.sum().clamp_min(1)


def replace_top(scores, ids, values, delta):
    """Preserve the original probability mass of the shortlist and the full tail."""
    top = values.float()
    changed = top + delta.float()
    shift = top.logsumexp(-1, keepdim=True) - changed.logsumexp(-1, keepdim=True)
    return scores.scatter(-1, ids, (changed + shift).to(scores.dtype))


def caption(model, head, x, mask, visual, spans, tok):
    """Correct each live beam before pruning. Beam indices stay inside image groups."""
    if head is None:
        return model.caption(x, mask, visual, tok.eos_token_id, tok.pad_token_id)
    emb = model.get_input_embeddings().weight

    def adjust(layer, inputs, output):
        beams = output.shape[0] // visual.shape[0]
        scores = output[:, -1:]
        values, ids = scores.topk(K, dim=-1)
        delta = head(
            visual.repeat_interleave(beams, 0),
            spans.repeat_interleave(beams, 0),
            emb,
            inputs[0][:, -1:],
            ids,
        )
        output[:, -1:] = replace_top(scores, ids, values, delta)
        return output

    handle = model.lm_head.register_forward_hook(adjust)
    try:
        return model.caption(x, mask, visual, tok.eos_token_id, tok.pad_token_id)
    finally:
        handle.remove()
