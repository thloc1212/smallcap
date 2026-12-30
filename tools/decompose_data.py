"""Retrieval token sets, with training-only weak labels from per-image caption votes."""

from collections import Counter
from typing import NamedTuple

import torch


class TokenTable(NamedTuple):
    keys: torch.Tensor
    rate: torch.Tensor
    weight: torch.Tensor


def token_sets(tok, groups):
    # Use the same word-initial whitespace convention for every caption. Keep
    # original text and order intact for the unmodified SmallCap prompt.
    rows = []
    for start in range(0, len(groups), 1024):
        chunk = groups[start : start + 1024]
        texts = [" " + s.strip() for group in chunk for s in group[:4]]
        encoded = iter(tok(texts, add_special_tokens=False)["input_ids"])
        for group in chunk:
            if len(group) < 4:
                raise ValueError("Expected four retrieved captions")
            rows.append(list(dict.fromkeys(t for _ in range(4) for t in next(encoded))))
    return rows


def training_votes(tok, ids, tokens):
    votes, counts = {}, Counter()
    for start in range(0, len(ids), 2048):
        # Include the first word consistently even when a reference starts with it.
        texts = tok.batch_decode(
            tokens[start : start + 2048], clean_up_tokenization_spaces=False
        )
        rows = tok([" " + t.strip() for t in texts], add_special_tokens=False)[
            "input_ids"
        ]
        for n, row in zip(ids[start : start + 2048], rows, strict=True):
            counts[n] += 1
            votes.setdefault(n, Counter()).update(set(row))
        if start % (2048 * 50) == 0:
            print("Reference votes", min(start + 2048, len(ids)), "/", len(ids))
    if sum(counts.values()) != len(ids):
        raise ValueError("Reference count mismatch")
    return votes, counts


def make_table(rows, votes, counts, device):
    """Each COCO train image contributes at most one document per BPE to IDF."""
    import numpy as np

    if not votes or set(votes) != set(counts):
        raise ValueError("Missing training captions")
    df = Counter()
    for counter in votes.values():
        df.update(counter.keys())
    n = len(votes)
    width = max(1, max(map(len, rows)))
    keys = np.full((len(rows), width), -1, np.int32)
    rate = np.zeros_like(keys, np.float32)
    weight = np.zeros_like(rate)
    for i, row in enumerate(rows):
        k = len(row)
        keys[i, :k] = row
        if i in votes:
            rate[i, :k] = [votes[i][t] / counts[i] for t in row]
            weight[i, :k] = [df[t] for t in row]
            weight[i, :k] = np.log((n + 1) / (weight[i, :k] + 1))
    if weight.sum() <= 0:
        raise ValueError("No informative training tokens")
    return TokenTable(*(torch.from_numpy(x).to(device) for x in (keys, rate, weight)))


def supervision(tok, index, groups, ids, tokens, refs, device):
    if len(index) != len(groups) or len(ids) != len(tokens):
        raise ValueError("Image and caption index mismatch")
    held = {index[k] for split in refs.values() for k in split}
    if set(ids) & held:
        raise ValueError("Training and held-out image IDs overlap")
    print("Building token sets from top-4 retrieval", len(groups))
    rows = token_sets(tok, groups)
    print("Counting BPE votes and document frequencies on train only", len(ids))
    votes, counts = training_votes(tok, ids, tokens)
    table = make_table(rows, votes, counts, device)
    print(
        "Training tokens with nonzero IDF",
        int((table.weight > 0).sum()),
        "with reference support",
        int((table.rate > 0).sum()),
    )
    return table
