"""Post-selection validation probes and read-only comparison with existing run results."""

import csv
import json
from collections import Counter

import torch
from captions import batch
from contrast_train import BASE, compare_cider
from probe_cases import annotate, conflicts, mentions
from probe_report import export
from storage import REMOTE, rc, write


@torch.inference_mode()
def partition_control(root, model, head, tok, table, visual, index, prompts, refs):
    """Same image, decoder, retrieval and prefix. Change only the partition rule."""
    path = root / "validation-partition.json"
    if path.exists():
        return json.loads(path.read_bytes())
    keys = sorted(refs)
    ids = [index[k] for k in keys]
    tokens = tok([refs[k][0].strip().lower() for k in keys], add_special_tokens=False)[
        "input_ids"
    ]
    totals = torch.zeros((2, 2), device=visual.device, dtype=torch.float64)
    count = 0
    for start in range(0, len(keys), 64):
        group = list(range(start, min(start + 64, len(keys))))
        x, y, v = batch(group, tok, prompts, ids, tokens, visual)
        mask = y.ne(-100)
        expected = y[mask]
        count += len(expected)
        retrieved = table.keys[ids[start : start + len(group)]]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
            for which in (0, 1):
                mem, _, _ = head(
                    v,
                    retrieved,
                    model.get_input_embeddings().weight,
                    uniform=bool(which),
                )
                h = model.transformer(
                    x, encoder_hidden_states=mem, use_cache=False
                ).last_hidden_state
                z = model.lm_head(h[mask])
                nll = torch.nn.functional.cross_entropy(z, expected, reduction="sum")
                totals[which, 0] += nll
                totals[which, 1] += (z.argmax(-1) == expected).sum()
    result = {"images": len(keys), "positions": count}
    for name, (nll, accuracy) in zip(
        ("learned", "uniform"), (totals / count).tolist(), strict=True
    ):
        result[name] = {"nll": round(nll, 6), "accuracy": round(accuracy, 6)}
    write(path, result)
    print("Validation fixed-prefix partition control", result)
    return result


def classify(rows, aliases, cases, original, changed):
    """AA and AB use image A. AA and BA use A's prompt. 1100 follows the image."""
    records = []
    if len(changed) != 2 * len(cases):
        raise ValueError("Missing swapped captions")
    for n, (i, j, target, anchor) in enumerate(cases):
        a, b = rows[i]["id"], rows[j]["id"]
        texts = {
            "AA": original[a],
            "AB": changed[2 * n],
            "BA": changed[2 * n + 1],
            "BB": original[b],
        }
        hit = {
            "mention_" + k: int(target in mentions(t, aliases))
            for k, t in texts.items()
        }
        records.append(
            dict(
                A=a,
                B=b,
                target=target,
                anchor=anchor,
                pattern="".join(map(str, hit.values())),
                **texts,
                **hit,
            )
        )
    return records


def object_recall(rows, aliases, original):
    """Examine mask-supported objects split by reference count and retrieval coverage."""
    buckets = {}
    for r in rows:
        generated = mentions(original[r["id"]], aliases)
        for obj, n in r["votes"].items():
            if not sum(r["tiles"].get(obj, [])):
                continue
            key = ("1-2 refs" if n < 3 else "3+ refs") + f" / {r['R'][obj]} retrieved"
            pair = buckets.setdefault(key, [0, 0])
            pair[0] += int(obj in generated)
            pair[1] += 1
    return {
        label: {"mentioned": hits, "total": total, "fraction": round(hits / total, 5)}
        for label, (hits, total) in sorted(buckets.items())
    }


def swaps(root, index, generate, label):
    """Read only the selected validation captions. Never recompute either prior run."""
    out = root / "validation-swaps.json"
    if out.exists():
        return json.loads(out.read_bytes())
    data = json.loads((BASE / "val.json").read_bytes())
    rows, aliases = data["rows"], data["aliases"]
    annotate(rows, aliases)
    cases = conflicts(rows)
    original = {
        int(r["image_name"]): r["prediction"]
        for r in json.loads((root / (label + "-predictions.json")).read_bytes())
    }
    if set(original) != {r["id"] for r in rows} or len(cases) != 1040:
        raise ValueError("Unexpected validation pairs")
    ids = [index[r["id"]] for r in rows]
    pairs = [(ids[u], ids[v]) for i, j, _, _ in cases for u, v in [(i, j), (j, i)]]
    print("Selected model only, matched validation swaps", len(cases))
    changed = generate(pairs)
    records = classify(rows, aliases, cases, original, changed)
    export(root / "validation-swaps.csv", records)
    groups = Counter(r["pattern"] for r in records)
    count = {
        k: sum(r["mention_" + k] for r in records) for k in ("AA", "AB", "BA", "BB")
    }
    report = {
        "pairs": len(cases),
        "mentions": count,
        "patterns": dict(groups),
        "follows_image": groups["1100"],
        "follows_prompt": groups["1010"],
        "natural_object_mentions": object_recall(rows, aliases, original),
    }
    write(out, report)
    return report


@torch.inference_mode()
def inspect_slots(root, model, head, tok, table, visual, val_ids, index):
    """Expose assignments and estimated mention rates. Reference text stays out of forward."""
    focus = [559277, 446626, 125850, 118607, 273728, 432818]
    keys = list(
        dict.fromkeys([i for i in focus if i in val_ids] + sorted(val_ids)[:64])
    )
    group = [index[i] for i in keys]
    x = visual[group]
    words = table.keys[group]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
        mem, pred, weights = head(x, words, model.get_input_embeddings().weight)
    records = []
    probs = pred.sigmoid().cpu().tolist()
    assignments = weights.cpu()
    rms = (mem - x.float()).square().mean((1, 2)).sqrt().tolist()
    for j, row in enumerate(words.tolist()):
        wordscores = [
            [tok.decode([t]), round(probs[j][k], 4)]
            for k, t in enumerate(row)
            if t >= 0
        ]
        a = assignments[j]
        records.append(
            {
                "image_id": keys[j],
                "residual_rms": round(rms[j], 5),
                "slot_grid": a.argmax(1).reshape(7, 7).tolist(),
                "slot_mass": a.sum(0).tolist(),
                "retrieval_bpe_estimated_mention_rate": wordscores,
            }
        )
    write(root / "validation-slots.json", records)


def compare_prior(root, scores, test_label):
    """Fetch only saved scores. Deleting older checkpoints never blocks the new run."""
    prev = root / "prior"
    prev.mkdir(exist_ok=True)
    items = [
        "comparison.json",
        "baseline-test-cider.json",
        "contrast-test-cider.json",
        "validation-swaps.csv",
    ]
    filters = [
        arg for name in items for arg in ("--include", "/contrast-7m-01/" + name)
    ]
    rc("copy", REMOTE + "runs/coco", prev, "--checksum", *filters)
    source = prev / "contrast-7m-01"
    if not (source / "comparison.json").is_file():
        print("No previous comparison found. Reporting the new test scores only.")
        return {}
    prior = json.loads((source / "comparison.json").read_bytes())
    summary = {
        "sha": prior["sha"],
        "test": prior["test"],
        "delta": {},
        "paired": {},
        "patterns": {},
    }
    for name in ("baseline", "contrast"):
        ref = prior["test"][name]
        summary["delta"][name] = {
            k: round(v - ref[k], 4) for k, v in scores.items() if k in ref
        }
        if (source / (name + "-test-cider.json")).exists():
            summary["paired"][name] = compare_cider(
                root, "prior/contrast-7m-01/" + name + "-test", test_label
            )
    old_csv = source / "validation-swaps.csv"
    if old_csv.is_file():
        with old_csv.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        with (root / "validation-swaps.csv").open(encoding="utf-8-sig") as f:
            now = {
                (r["A"], r["B"], r["target"]): r["pattern"] for r in csv.DictReader(f)
            }
        prompt_followers = []
        for method in ("baseline", "contrast"):
            old = {
                (r["A"], r["B"], r["target"]): "".join(
                    r["mention_" + k] for k in ("AA", "AB", "BA", "BB")
                )
                for r in rows
                if r["method"] == method
            }
            if old.keys() == now.keys():
                prompt_followers.append({k for k in now if old[k] == "1010"})
                summary["patterns"][method] = {
                    "previous": dict(Counter(old.values())),
                    "transitions": dict(Counter(old[k] + " -> " + now[k] for k in now)),
                }
        if len(prompt_followers) == 2:
            common = prompt_followers[0] & prompt_followers[1]
            summary["both_follow_prompt"] = {
                "pairs": len(common),
                "new_patterns": dict(Counter(now[k] for k in sorted(common))),
            }
    return summary
