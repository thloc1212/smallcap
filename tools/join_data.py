"""COCO train-only provenance and fixed-teacher word interventions for Left Join."""

from collections import Counter
from dataclasses import dataclass

import torch
from crossed_data import mine, train_refs


@dataclass
class Sources:
    donors: torch.Tensor  # [image, rank], feature-bank indices, -1 = unknown
    spans: torch.Tensor  # [image, span, (three BPEs, source rank, support x 100)]

    def read(self, rows, visual, *, shuffle=False):
        donors = self.donors[rows]
        if shuffle:
            # Rotate only source visuals, keeping the null mask and text fixed.
            # Skip nulls when rotating so a missing source cannot become a match.
            cols = torch.arange(4, device=donors.device)[None, :].expand_as(donors)
            nxt = cols
            for offset in (3, 2, 1):
                alt = (cols + offset) % 4
                nxt = torch.where(donors.gather(1, alt) >= 0, alt, nxt)
            donors = torch.where(donors >= 0, donors.gather(1, nxt), donors)
        known = donors >= 0
        patches = visual[donors.clamp_min(0)]
        patches = patches.masked_fill(~known[:, :, None, None], 0)
        return self.spans[rows], patches, known


def source_table(refs, retrieval, index, tok, device):
    """Recover only unambiguous sources. Auxiliary votes never use the top seven."""
    bank, lookup = {}, {}
    for key, caps in refs.items():
        i = index[key]
        bank[i] = list(dict.fromkeys(" ".join(t) for t in caps))
        for s in bank[i]:
            if lookup.setdefault(s, i) != i:
                lookup[s] = -1
    texts = list(lookup)
    encoded = {}
    for start in range(0, len(texts), 4096):
        chunk = texts[start : start + 4096]
        codes = tok([" " + s.strip() for s in chunk], add_special_tokens=False)[
            "input_ids"
        ]
        encoded.update(zip(chunk, codes, strict=True))
    donors, rows, counts = [], [], Counter()
    for key, i in index.items():
        if i != len(donors):
            raise ValueError("Feature bank must follow index order")
        raw = retrieval[str(key)]
        if len(raw) != 7:
            raise ValueError("Expected top seven")
        ids = [lookup[s] for s in raw[:4]]
        if i in ids:
            raise ValueError("Query appeared as its own retrieval source")
        donors.append(ids)
        spans = []
        for rank, (d, s) in enumerate(zip(ids, raw[:4], strict=True)):
            counts["unresolved" if d < 0 else "resolved"] += 1
            extra = [cap for cap in bank.get(d, ()) if cap not in raw]
            votes = Counter(w for cap in extra for w in set(encoded[cap]))
            tokens = encoded[s] + [-1, -1]
            for j, w in enumerate(tokens[:-2]):
                value = round(100 * votes[w] / len(extra)) if extra else -1
                spans.append((*tokens[j : j + 3], rank, value))
        rows.append(torch.tensor(spans, dtype=torch.int32))
        if (i + 1) % 30000 == 0:
            print("Source lookup", i + 1, "/", len(index))
    table = Sources(
        torch.tensor(donors, device=device),
        torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-1).to(
            device
        ),
    )
    return table, dict(counts)


@dataclass(frozen=True)
class Trial:
    owner: int
    other: int
    prefix: tuple
    cue: int
    rival: int


def trials(pairs, prompts, table, tok):
    """Use one direction per pair, alternating which word is interrogated.

    Exclude cross-pair source leakage. Restrict interventions to complete,
    single leading-space BPE words, disallow partial word matches.
    """
    donors = table.donors.cpu().tolist()
    starts = [
        s.startswith(" ") for s in tok.batch_decode([[i] for i in range(len(tok))])
    ]
    result = []
    for n, p in enumerate(pairs):
        a, b = p.a, p.b
        u, v = p.targets
        if n % 2:
            a, b, u, v = b, a, v, u
        if min(donors[a]) < 0 or b in donors[a] or a in donors[a]:
            continue
        prompt = prompts[a]
        positions = [j for j, w in enumerate(prompt) if w == u]
        if not positions or not starts[u]:
            continue
        # Exclude any multi-BPE suffix. Whitespace, period or newline ends a word.
        if any(
            j + 1 == len(prompt)
            or not (
                starts[prompt[j + 1]]
                or tok.decode([prompt[j + 1]]) in (".", "\n", "\n\n")
            )
            for j in positions
        ):
            continue
        result.append(Trial(a, b, p.prefix, u, v))
    return result


def intervention_batch(trials, prompts, pad, device):
    """Keep positions fixed. Block the cue as a key only within retrieval."""
    inputs, masks, targets, images, last = [], [], [], [], []
    for t in trials:
        prompt = prompts[t.owner]
        left = list(t.prefix)
        if t.cue not in prompt or not left:
            raise ValueError("Missing teacher intervention")
        for i, y in [(t.owner, t.cue), (t.other, t.rival)]:
            for hide in (False, True):
                inputs.append(prompt + left)
                images.append(i)
                targets.append(y)
                last.append(len(prompt) + len(left) - 1)
                masks.append(
                    [int(not hide or x != t.cue) for x in prompt] + [1] * len(left)
                )
    size = max(map(len, inputs))

    def padded(seq, value):
        return torch.tensor(
            [row + [value] * (size - len(row)) for row in seq], device=device
        )

    return (
        padded(inputs, pad),
        padded(masks, 0),
        images,
        torch.tensor(last, device=device),
        torch.tensor(targets, device=device),
    )


@torch.no_grad()
def utilities(teacher, cases, prompts, tok, visual, bs=32):
    """Frozen released SmallCap, before any student updates. One pass, no fit."""
    results = []
    teacher.eval()
    for start in range(0, len(cases), bs):
        group = cases[start : start + bs]
        x, mask, im, last, y = intervention_batch(
            group, prompts, tok.pad_token_id, visual.device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            h = teacher.transformer(
                x,
                attention_mask=mask,
                encoder_hidden_states=visual[im],
                use_cache=False,
            )[0]
        h = h[torch.arange(len(x), device=x.device), last].float()
        lp = teacher.lm_head(h).log_softmax(-1).gather(1, y[:, None]).view(-1, 2, 2)
        results.append(lp[:, :, 0] - lp[:, :, 1])
        if start % (bs * 40) == 0:
            print("Frozen teacher probes", start + len(group), "/", len(cases))
    result = torch.cat(results).cpu()
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite teacher signal")
    return result


def prepare(path, retrieval, index, tok, prompts, device, need_trials):
    refs = train_refs(path)
    table, counts = source_table(refs, retrieval, index, tok, device)
    print("Train-only source lookup", counts)
    if not need_trials:
        return table, counts, [], {}
    pairs, report = mine(refs, retrieval, index, tok)
    selected = trials(pairs, prompts, table, tok)
    report["teacher_pairs"] = len(selected)
    print("Training interventions", report)
    return table, counts, selected, report
