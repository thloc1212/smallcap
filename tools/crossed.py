"""Train the existing visual bridge on two images under both retrieval prompts."""

import math
from collections import Counter

import torch
from captions import batch
from torch.nn import functional as F


def bridge_only(model):
    model.eval().requires_grad_(False)
    bridge = torch.nn.ModuleList(b.crossattention for b in model.transformer.h)
    return bridge.requires_grad_(True).eval()


def sample_pairs(pool, count, seed):
    """Downweight combinatorial explosions in repeated frames and word pairs."""
    if count > len(pool):
        raise ValueError("Insufficient unique image pairs for this epoch")
    frames = Counter(p.frame for p in pool)
    rivals = Counter(p.targets for p in pool)
    weights = torch.tensor(
        [max(frames[p.frame], rivals[p.targets]) ** -0.5 for p in pool],
        dtype=torch.float64,
    )
    order = torch.multinomial(
        weights, count, replacement=False, generator=torch.Generator().manual_seed(seed)
    )
    return [pool[j] for j in order.tolist()]


def contexts(pairs, prompts, pad, device):
    """Right padding is causal. Score at the end of the prefix, before the answer."""
    image, texts = [], []
    for pair in pairs:
        a, b = pair.a, pair.b
        image.extend((a, a, b, b))
        left = list(pair.prefix)
        texts.extend([prompts[a] + left, prompts[b] + left] * 2)
    n = max(map(len, texts))
    x = torch.tensor([t + [pad] * (n - len(t)) for t in texts], device=device)
    last = torch.tensor([len(t) - 1 for t in texts], device=device)
    return x, last, image


def margins(model, tok, prompts, visual, pairs):
    """z(word A) - z(word B) at AA, AB, BA, BB. Both words can be outside top-k."""
    x, last, image = contexts(pairs, prompts, tok.pad_token_id, visual.device)
    targets = torch.tensor([p.targets for p in pairs], device=x.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
        hidden = model.transformer(
            x, encoder_hidden_states=visual[image], use_cache=False
        ).last_hidden_state
    h = hidden[torch.arange(len(image), device=x.device), last].float()
    weights = model.lm_head.weight[targets].float()
    return (h.view(len(pairs), 4, -1) * (weights[:, 0] - weights[:, 1])[:, None]).sum(
        -1
    )


def objective(m):
    """Smooth maximum over the two retrieval-conditioned losses for each image."""
    signed = torch.stack((m[:, :2], -m[:, 2:]), dim=1)
    per_prompt = F.softplus(-signed)
    # log(mean(exp(loss))) = log(1 + mean(exp(-signed margin))).
    loss = (torch.logsumexp(per_prompt, dim=-1) - math.log(2)).mean()
    with torch.no_grad():
        good = signed > 0
        natural = good.diagonal(dim1=1, dim2=2).float().mean()
        swap = good.flip(-1).diagonal(dim1=1, dim2=2).float().mean()
        image = good.all(dim=2).all(dim=1).float().mean()
        prompt = (
            ((m[:, 0] > 0) & (m[:, 1] < 0) & (m[:, 2] > 0) & (m[:, 3] < 0))
            .float()
            .mean()
        )
    return loss, torch.stack((natural, swap, image, prompt))


def losses(model, bridge, tok, prompts, ids, tokens, visual, rows, pairs):
    """Regular caption training and a dropout-free, differentiable intervention."""
    x, labels, feats = batch(rows, tok, prompts, ids, tokens, visual)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
        ce = model.loss(x, labels, feats)
    was_training = bridge.training
    bridge.eval()
    try:
        aux, stats = objective(margins(model, tok, prompts, visual, pairs))
    finally:
        bridge.train(was_training)
    return ce, aux, stats
