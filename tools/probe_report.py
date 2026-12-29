"""Summarize validation-only object proxies and paired interventions."""

import csv
from collections import defaultdict

import numpy as np
from probe_cases import mentions


def paired(data):
    """Percentage points. Cluster by image (or independent image pair)."""
    by_id = defaultdict(list)
    for k, v in data:
        by_id[k].append(v)
    if not by_id:
        return {"n": 0}
    num = np.array(list(map(sum, by_id.values())), dtype=float)
    den = np.array(list(map(len, by_id.values())))
    rng = np.random.default_rng(42)
    reps = []
    for _ in range(20):
        ix = rng.integers(0, len(num), size=(100, len(num)))
        reps.extend(100 * num[ix].sum(1) / den[ix].sum(1))
    return {
        "n": len(data),
        "clusters": len(num),
        "pp": round(100 * num.sum() / den.sum(), 2),
        "ci95": np.round(np.percentile(reps, [2.5, 97.5]), 2).tolist(),
    }


def first_step(tokens, target, aliases):
    # Select the step producing the first subtoken of the matched mention.
    import re

    text = "".join(tokens).lower()
    words = list(re.finditer("[a-z]+", text))
    for j in range(len(words)):
        for n in (3, 2, 1):
            term = " ".join(x.group() for x in words[j : j + n])
            if aliases.get(term) == target:
                return next(
                    i
                    for i in range(len(tokens))
                    if len("".join(tokens[: i + 1])) > words[j].start()
                )
    return None


def cider(baseline, rows):
    from score import Cider, tokenize

    gt = tokenize({r["id"]: rows[r["i"]]["gt"] for r in baseline})
    arrays = []
    for b in range(3):
        hyp = tokenize({r["id"]: [r["beams"][b]] for r in baseline})
        arrays.append(Cider().compute_score(gt, hyp)[1])
    scores = 100 * np.stack(arrays, axis=1)
    return {
        "top1": round(float(scores[:, 0].mean()), 4),
        "oracle3": round(float(scores.max(1).mean()), 4),
        "gain": round(float((scores.max(1) - scores[:, 0]).mean()), 4),
    }


def export(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(folder, rows, aliases, baseline, masks, swaps, full=False, areas=None):
    def objects(text):
        return mentions(text, aliases)

    summary = {"images": len(baseline)}
    base = {b["i"]: b for b in baseline}
    beams = []
    targets = []
    for b in baseline:
        r = rows[b["i"]]
        strong = r["strong"]
        top, alt1, alt2 = map(objects, b["beams"])
        missed = strong - top
        recovered = missed & (alt1 | alt2)
        candidates = [top, alt1, alt2]
        for obj in sorted(strong):
            targets.append((b["id"], obj in missed, obj in recovered, r["R"][obj]))
        beams.append(
            {
                "id": b["id"],
                "top": b["beams"][0],
                "second": b["beams"][1],
                "third": b["beams"][2],
                "missed": " | ".join(sorted(missed)),
                "found_in_alt": " | ".join(sorted(recovered)),
                "best_extra": max(len(s & strong) for s in candidates)
                - len(top & strong),
                "complete_alt": int(
                    bool(missed) and any(strong <= s for s in candidates[1:])
                ),
                "missed_with_support": " | ".join(sorted(missed & set(r["R"]))),
                "unconfirmed": " | ".join(sorted(top - r["seen"])),
                "unconfirmed_from_retrieval": " | ".join(
                    sorted((top - r["seen"]) & set(r["R"]))
                ),
                "gt": " / ".join(r["gt"]),
                "retrieval": " / ".join(r["retrieval"]),
            }
        )
    export(folder / "beams.csv", beams)
    summary["beam"] = {
        "targets": len(targets),
        "missed": sum(x[1] for x in targets),
        "found_in_any_alternative": sum(x[2] for x in targets),
        "images_with_misses": sum(bool(x["missed"]) for x in beams),
        "images_complete_in_one_alternative": sum(x["complete_alt"] for x in beams),
        "more_targets_in_single_beam": sum(x["best_extra"] > 0 for x in beams),
    }
    summary["natural_retrieval"] = {}
    for n in range(5):
        group = [x for x in targets if x[3] == n]
        summary["natural_retrieval"][str(n)] = {
            "targets": len(group),
            "missed": sum(x[1] for x in group),
            "recovered": sum(x[2] for x in group),
        }
    if full:
        summary["CIDEr"] = cider(baseline, rows)
    mask_summary(folder, summary, base, rows, aliases, masks, "patches", "mask")
    if areas is not None:
        mask_summary(folder, summary, base, rows, aliases, areas, "regions", "area")
    swap_summary(folder, summary, rows, aliases, swaps)
    return summary


def mask_summary(folder, summary, base, rows, aliases, masks, filename, prefix):
    table = []
    for m in masks:
        b = base[m["i"]]
        c = m["target"]
        r = rows[m["i"]]
        present = c in mentions(b["beams"][0], aliases)
        step = first_step(b["tokens"], c, aliases) if present else None
        w = b["maps"][step] if step is not None else None
        peak = int(np.argmax(w[1:])) if w is not None else None
        coverage = r["tiles"][c]

        def weight(t, w=w):
            if w is None:
                return None
            return sum(w[1 + j] for j in t) if isinstance(t, list) else w[1 + t]

        table.append(
            dict(
                **m,
                area=r["areas"][c],
                refs=r["votes"][c],
                retrieval=r["R"][c],
                original=b["beams"][0],
                present=int(present),
                keep_mask=int(c in mentions(m["masked"], aliases)),
                keep_control=int(c in mentions(m["placebo"], aliases)),
                attn_target=weight(m["tile"]),
                attn_control=weight(m["control"]),
                peak_tile=peak,
                peak_on_target=int(coverage[peak] > 0) if peak is not None else None,
                chance_hit=sum(v > 0 for v in coverage) / 49,
            )
        )
    export(folder / (filename + ".csv"), table)
    for label, group in [
        ("all", table),
        ("small", [x for x in table if x["area"] < 0.05]),
        ("large", [x for x in table if x["area"] >= 0.05]),
        ("retrieval_0_1", [x for x in table if x["retrieval"] <= 1]),
        ("retrieval_2_4", [x for x in table if x["retrieval"] >= 2]),
    ]:
        hit = [x for x in group if x["present"]]
        summary[prefix + "_" + label] = {
            "eligible": len(group),
            "original_mentions": len(hit),
            "removed_after_target": sum(1 - x["keep_mask"] for x in hit),
            "removed_after_control": sum(1 - x["keep_control"] for x in hit),
            "peak_on_target": sum(
                x["peak_on_target"] for x in hit if x["peak_on_target"] is not None
            ),
            "peak_vs_uniform": paired(
                [
                    (x["id"], x["peak_on_target"] - x["chance_hit"])
                    for x in hit
                    if x["peak_on_target"] is not None
                ]
            ),
            "excess_drop": paired(
                [(x["id"], x["keep_control"] - x["keep_mask"]) for x in hit]
            ),
            "attention_difference": paired(
                [
                    (x["id"], x["attn_target"] - x["attn_control"])
                    for x in hit
                    if x["attn_target"] is not None
                ]
            ),
            "mean_fraction_hidden": round(
                float(np.mean([x["fraction"] for x in hit])), 4
            )
            if hit
            else None,
        }


def swap_summary(folder, summary, rows, aliases, swaps):
    table = []
    for x in swaps:
        flags = {
            k: int(x["target"] in mentions(x[k], aliases))
            for k in ["AA", "AB", "BA", "BB"]
        }
        table.append(
            dict(
                **x,
                **{"mention_" + k: v for k, v in flags.items()},
                image=(flags["AA"] + flags["AB"] - flags["BA"] - flags["BB"]) / 2,
                retrieval=(flags["AA"] + flags["BA"] - flags["AB"] - flags["BB"]) / 2,
                R_A=" / ".join(rows[x["i"]]["retrieval"]),
                R_B=" / ".join(rows[x["j"]]["retrieval"]),
                refs_A=" / ".join(rows[x["i"]]["gt"]),
                refs_B=" / ".join(rows[x["j"]]["gt"]),
            )
        )
    export(folder / "conflicts.csv", table)
    summary["swap"] = dict(
        pairs=len(table),
        lost_A=sum(t["mention_AA"] and not t["mention_AB"] for t in table),
        gained_A=sum(t["mention_AB"] and not t["mention_AA"] for t in table),
        introduced_B=sum(t["mention_BA"] and not t["mention_BB"] for t in table),
        **{k: sum(t["mention_" + k] for t in table) for k in ("AA", "AB", "BA", "BB")},
        **{k: paired([(t["id"], t[k]) for t in table]) for k in ["image", "retrieval"]},
        image_minus_retrieval=paired(
            [(t["id"], t["image"] - t["retrieval"]) for t in table]
        ),
    )
