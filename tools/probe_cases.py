"""Deterministic contrasts on validation. Labels never appear in prompts."""

import random
import re
from collections import Counter


def mentions(text, aliases):
    words = re.findall(r"[a-z]+", text.lower())
    found = set()
    i = 0
    while i < len(words):
        for n in (3, 2, 1):
            label = aliases.get(" ".join(words[i : i + n]))
            if label is not None:
                found.add(label)
                i += n
                break
        else:
            i += 1
    return found


def annotate(rows, aliases):
    for r in rows:
        for field, dst in (("gt", "votes"), ("retrieval", "R")):
            r[dst] = Counter(c for t in r[field] for c in mentions(t, aliases))
        r["strong"] = {
            c
            for c, n in r["votes"].items()
            if n >= 3 and c in r["tiles"] and sum(r["tiles"][c])
        }
        r["seen"] = set(r["areas"]) | set(r["votes"])


def conflicts(rows, seed=42):
    # Each paired photo contains the same salient anchor. One has strong evidence
    # for the target, the other has no annotation or caption evidence of it.
    rng = random.Random(seed)
    pool = list(range(len(rows)))
    rng.shuffle(pool)
    used = set()
    cases = []
    for i in pool:
        a = rows[i]
        if i in used or len(a["strong"]) < 2:
            continue
        opts = sorted(a["strong"])
        rng.shuffle(opts)
        for obj in opts:
            if a["R"][obj] < 2:
                continue
            choices = []
            for j in pool:
                if j == i or j in used:
                    continue
                b = rows[j]
                if obj in b["seen"] or b["R"][obj]:
                    continue
                common = [
                    c
                    for c in sorted(a["strong"] & b["strong"])
                    if a["R"][c] and b["R"][c]
                ]
                if not common:
                    continue
                shared = (a["seen"] - {obj}) & b["seen"]
                similarity = len(shared) / len((a["seen"] - {obj}) | b["seen"])
                choices.append(
                    (
                        similarity,
                        -abs(
                            sum(map(len, a["retrieval"]))
                            - sum(map(len, b["retrieval"]))
                        ),
                        j,
                        common[0],
                    )
                )
            if choices:
                _, _, j, anchor = max(choices)
                cases.append((i, j, obj, anchor))
                used.update([i, j])
                break
    return cases


def tiles(row, target):
    # Pick the 32x32 region with most annotated pixels for this category.
    # Match the control by distance to center, then other-object pixel coverage.
    counts = row["tiles"][target]
    t = max(range(49), key=counts.__getitem__)
    others = [sum(x) - counts[i] for i, x in enumerate(zip(*row["tiles"].values()))]

    def radius(i):
        return (i // 7 - 3) ** 2 + (i % 7 - 3) ** 2

    options = [i for i, n in enumerate(counts) if not n]
    if not options:
        return None
    c = min(
        options,
        key=lambda i: (abs(radius(i) - radius(t)), abs(others[i] - others[t]), i),
    )
    return t, c, counts[t] / sum(counts)


def intervention_cases(rows):
    for i, r in enumerate(rows):
        for obj in sorted(r["strong"]):
            pair = tiles(r, obj)
            if pair is not None:
                yield i, obj, *pair


def area_cases(rows):
    """Hide at least 60% of a visible category, matching the number of control cells."""
    for i, obj, *_ in intervention_cases(rows):
        row = rows[i]
        counts = row["tiles"][obj]
        options = {j for j, n in enumerate(counts) if n == 0}
        other = [sum(x) - counts[j] for j, x in enumerate(zip(*row["tiles"].values()))]

        def radius(j):
            return (j // 7 - 3) ** 2 + (j % 7 - 3) ** 2

        group, control = [], []
        mass = 0
        for t in sorted(range(49), key=counts.__getitem__, reverse=True):
            if not options:
                break
            c = min(
                options,
                key=lambda j: (abs(radius(j) - radius(t)), abs(other[j] - other[t]), j),
            )
            options.remove(c)
            group.append(t)
            control.append(c)
            mass += counts[t]
            if mass >= 0.60 * sum(counts):
                yield i, obj, group, control, mass / sum(counts)
                break
