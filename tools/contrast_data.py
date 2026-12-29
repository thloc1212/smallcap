"""Mine competing next-token hypotheses from the actual frozen decoder.
The only target used by this module is the next reference BPE on train.
"""

import torch
from captions import batch

K = 8
LIMIT = 26


@torch.no_grad()
def teacher(model, tok, prompts, ids, tokens, visual, positions):
    """Teacher forcing, aligned to prediction positions exactly as in captions.batch."""
    x, labels, features = batch(positions, tok, prompts, ids, tokens, visual)
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        h = model.transformer(
            x, encoder_hidden_states=features, use_cache=False
        ).last_hidden_state
        # Last caption token, or the final position of the prompt, predicts EOS.
        lengths = torch.tensor(
            [len(prompts[ids[p]]) for p in positions], device=x.device
        )
        at = lengths[:, None] - 1 + torch.arange(LIMIT, device=x.device)[None, :]
        at = at.clamp_max(x.size(1) - 1)
        y = labels.gather(1, at)
        h = h.gather(1, at[:, :, None].expand(-1, -1, h.size(-1)))
        val, ind = model.lm_head(h).topk(K, dim=-1)
    # Extra padded steps must never become repeated EOS examples.
    counts = torch.tensor(
        [min(25, len(tokens[p])) + 1 for p in positions], device=x.device
    )
    valid = torch.arange(LIMIT, device=x.device)[None, :] < counts[:, None]
    matched = ind == y[:, :, None]
    target = matched.long().argmax(2).masked_fill(~(valid & matched.any(2)), -100)
    return {
        "h": h.half(),
        "values": val.half(),
        "ids": ind.int(),
        "target": target.to(torch.int8),
        "length": counts.to(torch.int8),
    }


def neighbors(tok, strings, device):
    """All adjacent retrieval spans, as BPE ids. No span crosses a caption boundary."""
    rows = []
    for start in range(0, len(strings), 1024):
        group = strings[start : start + 1024]
        encoded = tok(
            [" " + s.strip() for four in group for s in four], add_special_tokens=False
        )["input_ids"]
        for i in range(len(group)):
            spans = []
            for text in encoded[4 * i : 4 * i + 4]:
                padded = text + [-1, -1]
                spans.extend(zip(padded, padded[1:], padded[2:], strict=False))
            rows.append(spans)
    return torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row, dtype=torch.int32).reshape(-1, 3) for row in rows],
        batch_first=True,
        padding_value=-1,
    ).to(device)


def frozen_cache(model, tok, prompts, ids, tokens, visual, batch_size=64):
    """On the 96 GB worker cache teacher states once, only for train + restval."""
    import time

    start = time.monotonic()
    device = visual.device
    if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < 32 * 1024**3:
        raise RuntimeError("Use RTX PRO 6000 96 GB for the training cache")
    order = sorted(range(len(ids)), key=lambda i: len(prompts[ids[i]]) + len(tokens[i]))
    cache = {"image": torch.tensor([ids[p] for p in order], device=device)}
    for j in range(0, len(order), batch_size):
        data = teacher(
            model, tok, prompts, ids, tokens, visual, order[j : j + batch_size]
        )
        for name, x in data.items():
            if name not in cache:
                cache[name] = x.new_empty((len(order), *x.shape[1:]))
            cache[name][j : j + len(x)].copy_(x)
        if j == 0 or j // batch_size % 500 == 0 or j + batch_size >= len(order):
            print(
                "Frozen 7M proposals",
                min(j + batch_size, len(order)),
                "/",
                len(order),
                f"elapsed {time.monotonic() - start:.0f}s",
            )
    if not torch.isfinite(cache["values"]).all():
        raise ValueError("Non-finite proposal scores")
    return cache


def statistics(cache):
    target = cache["target"]
    total = int(cache["length"].long().sum())
    covered = int((target >= 0).sum())
    return dict(
        captions=len(target),
        positions=total,
        covered=covered,
        already_first=int((target == 0).sum()),
        alternatives=int((target > 0).sum()),
        outside_top8=total - covered,
    )


def choose(cache, indices, visual, spans):
    im = cache["image"][indices]
    return (
        visual[im],
        spans[im],
        cache["h"][indices],
        cache["ids"][indices],
        cache["values"][indices],
        cache["target"][indices],
    )
