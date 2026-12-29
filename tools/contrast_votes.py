"""Consensus mining on COCO train only."""

import torch


def vote_index(ids, tokens, eos, device):
    """Sorted (image, BPE) keys. Each reference contributes at most one vote."""
    from collections import Counter

    group = {}
    for n, text in zip(ids, tokens, strict=True):
        group.setdefault(n, Counter()).update(set(text[:25]) | {eos})
    keys = []
    counts = []
    for n, counts_i in sorted(group.items()):
        for tok, num in sorted(counts_i.items()):
            keys.append(n * 65536 + tok)
            counts.append(num)
    keys.append(2**62)
    counts.append(0)
    return torch.tensor(keys, device=device), torch.tensor(
        counts, device=device, dtype=torch.int8
    )


def consensus(candidates, images, target, votes):
    """Require at least two distinct references, with no supporting mention of rival."""
    keys, counts = votes
    correct = target.long().clamp_min(0)
    other = (correct == 0).long()
    pairs = torch.stack((correct, other), dim=-1)
    q = images[:, None, None] * 65536 + candidates.gather(-1, pairs)
    indexes = torch.searchsorted(keys, q.contiguous())
    found = counts[indexes] * (keys[indexes] == q)
    return (target >= 0) & (found[:, :, 0] >= 2) & (found[:, :, 1] == 0)
