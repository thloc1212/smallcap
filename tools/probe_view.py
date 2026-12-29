"""Portable interactive attention report. All outputs are cached model predictions."""

import base64
import io
import json
from pathlib import Path

from PIL import Image
from probe_report import first_step

FOCUS = [559277, 446626, 191280, 364636, 349414, 411832, 500435, 464689, 321071, 21452]


def gallery(path, rows, aliases, rgb, baseline, sweeps, swaps, summary):
    sweeps = {s["i"]: s["captions"] for s in sweeps}
    by_index = {b["i"]: b for b in baseline}
    examples = {}
    for x in swaps:
        i, j = x["i"], x["j"]
        examples[i] = {
            "other": x["other"],
            "original": x["AA"],
            "swapped": x["AB"],
            "target": x["target"],
        }
        examples[j] = {
            "other": x["id"],
            "original": x["BB"],
            "swapped": x["BA"],
            "target": x["target"],
        }
    chosen = list(dict.fromkeys([*sweeps, *list(examples)[:56], *list(by_index)[:16]]))
    other_indices = {b["id"]: b["i"] for b in baseline}
    for i in list(chosen):
        if i in examples and other_indices[examples[i]["other"]] not in chosen:
            chosen.append(other_indices[examples[i]["other"]])
    if len(baseline) <= 200:
        chosen = list(dict.fromkeys([*chosen, *by_index]))
    items = []
    for i in chosen:
        b = by_index[i]
        r = rows[i]
        thumb = io.BytesIO()
        Image.fromarray(rgb[i]).save(thumb, "JPEG", quality=95)
        steps = [first_step(b["tokens"], c, aliases) for c in sorted(r["strong"])]
        if i in examples:
            steps.insert(0, first_step(b["tokens"], examples[i]["target"], aliases))
        token = next((t for t in steps if t is not None), 0)
        items.append(
            dict(
                **b,
                gt=r["gt"],
                retrieval=r["retrieval"],
                start=token,
                sweep=sweeps.get(i),
                swap=examples.get(i),
                photo=base64.b64encode(thumb.getvalue()).decode(),
            )
        )
    data = json.dumps(
        {"items": items, "summary": summary}, separators=(",", ":"), allow_nan=False
    )
    template = Path(__file__).with_name("attention.html").read_text(encoding="utf-8")
    path.write_text(
        template.replace("/*DATA*/", data.replace("<", "\\u003c")), encoding="utf-8"
    )
