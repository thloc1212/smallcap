"""SmallCap 7M diagnostics. No gradient steps, train images or test split."""

import gzip
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import transformers
from jdk4py import JAVA_HOME
from probe_cases import annotate, area_cases, conflicts, intervention_cases
from probe_eval import Study
from probe_report import analyze
from probe_view import FOCUS, gallery
from storage import BANK, DATA, HOME, REMOTE, SHA, Run, digest, rc, upload, write

HERE = Path(__file__).resolve().parent
FOLDER = HOME / "data/probe7/v1"
MODEL = "Yova/SmallCap7M@fd635f4025a5ccb638ed1e1b540c3671557b9a16"
NAME = "probe-7m-01"


def fetch():
    print(
        "Checking validation inputs, GPT-2 tokenizer, evaluator and released checkpoint"
    )
    manifest = json.loads((HERE / "probe_inputs.json").read_bytes())
    general = json.loads((HERE / "inputs.json").read_bytes())
    subset = {
        k: v
        for k, v in general.items()
        if k == "evaluation.zip"
        or (k.startswith("gpt2/") and k.endswith((".json", ".txt")))
    }
    for path, remote, files in [
        (FOLDER, REMOTE + "data/probe7/v1", manifest),
        (DATA, BANK, subset),
    ]:
        path.mkdir(parents=True, exist_ok=True)
        filters = [arg for name in files for arg in ["--include", "/" + name]]
        rc(
            "copy",
            remote,
            path,
            "--checksum",
            "--stats",
            "20s",
            "--stats-one-line",
            "--stats-log-level",
            "NOTICE",
            *filters,
        )
        for name, h in files.items():
            if digest(path / name) != h:
                raise ValueError("Corrupt input " + name)
            print("Verified", name)
    with zipfile.ZipFile(DATA / "evaluation.zip") as z:
        z.extractall(DATA)
    os.environ["PATH"] = str(Path(JAVA_HOME) / "bin") + os.pathsep + os.environ["PATH"]


def chunks(run, label, cases, fn, batch, block=1000):
    """Publish only whole chunks with their input indices. Corrupt files can't be reused."""
    answers = []
    for start in range(0, len(cases), block):
        path = run.path / f"{label}-{start:05d}.json.gz"
        part = cases[start : start + block]
        identity = json.loads(json.dumps(part))
        if path.is_file():
            obj = json.loads(gzip.decompress(path.read_bytes()))
            if (
                obj["sha"] != SHA
                or obj["cases"] != identity
                or len(obj["answers"]) != len(part)
            ):
                raise RuntimeError("Mismatched chunk " + path.name)
            print("Restored", path.name)
            answers.extend(obj["answers"])
            continue
        out = []
        for j in range(0, len(part), batch):
            items = part[j : j + batch]
            results = fn(items)
            if len(results) != len(items):
                raise RuntimeError("Missing outputs for " + label)
            out.extend(results)
            if j // batch % 8 == 0 or len(out) == len(part):
                print(f"{label} {start + len(out)}/{len(cases)}")
        obj = {"sha": SHA, "cases": part, "answers": out}
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(
            gzip.compress(json.dumps(obj, allow_nan=False).encode(), compresslevel=3)
        )
        tmp.replace(path)
        upload(run.path, run.remote, "--include", "/" + path.name)
        answers.extend(out)
    return answers


def evaluate(run, study, rows, aliases, rgb, plan):
    with torch.inference_mode():
        baseline = chunks(run, "beam", plan["beam"], study.baseline, 32)
        swaps = chunks(run, "swap", plan["swap"], study.swap, 8, 512)
        masks = chunks(run, "patch", plan["patch"], study.intervention, 16)
        areas = chunks(run, "region", plan["region"], study.intervention, 16)
        sweeps = chunks(
            run,
            "sweep",
            plan["sweep"],
            lambda xx: [study.sweep(i, 32) for i in xx],
            1,
            8,
        )
    if sorted(b["i"] for b in baseline) != list(range(len(rows))):
        raise ValueError("Incomplete validation IDs")
    baseline.sort(key=lambda x: x["i"])
    summary = analyze(
        run.path, rows, aliases, baseline, masks, swaps, full=True, areas=areas
    )
    summary["sweep_ids"] = [s["id"] for s in sweeps]
    top = {b["i"]: b["beams"][0] for b in baseline}
    summary["swap"]["repeat_decoding_disagreements"] = sum(
        int(x["AA"] != top[x["i"]]) + int(x["BB"] != top[x["j"]]) for x in swaps
    )
    write(run.path / "summary.json", summary)
    gallery(
        run.path / "attention.html",
        rows,
        aliases,
        rgb,
        baseline,
        sweeps,
        swaps,
        summary,
    )
    print(json.dumps(summary, indent=2))
    return summary


def main():
    if sys.argv[1:] != [NAME]:
        raise SystemExit("Use bash tools/molab.sh all coco " + NAME)
    run = Run(NAME)
    if run.completed:
        upload(run.path, run.remote, "--include", "/COMPLETE.json")
        print("Diagnostics already complete on Drive", run.remote)
        print((run.path / "summary.json").read_text())
        return
    fetch()
    data = json.loads((FOLDER / "val.json").read_bytes())
    rows, aliases = data["rows"], data["aliases"]
    rgb = np.load(FOLDER / "rgb.npy", allow_pickle=False, mmap_mode="r")
    assert rgb.shape == (5000, 224, 224, 3) and rgb.dtype == np.uint8
    assert len(rows) == len({r["id"] for r in rows}) == 5000
    assert all(len(r["retrieval"]) == 4 and len(r["gt"]) >= 5 for r in rows)
    annotate(rows, aliases)
    ids = {r["id"]: i for i, r in enumerate(rows)}
    template = (HERE.parent / "src/template.txt").read_text().strip() + " "
    study = Study(FOLDER, DATA / "gpt2", template, "cuda", rows, aliases, rgb)
    lengths = list(map(len, study.prompts))
    plan = {
        "beam": sorted(range(len(rows)), key=lengths.__getitem__),
        "swap": conflicts(rows),
        "patch": sorted(intervention_cases(rows), key=lambda c: lengths[c[0]]),
        "region": sorted(area_cases(rows), key=lambda c: lengths[c[0]]),
        "sweep": [ids[k] for k in FOCUS],
    }
    counts = {k: len(v) for k, v in plan.items()}
    print("Diagnostic plan", counts)
    config = {
        "sha": SHA,
        "model": MODEL,
        "split": "COCO Karpathy val",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(),
        "precision": "float32",
        "counts": counts,
        "beams": 3,
        "top_k": 4,
        "bootstrap_seed": 42,
    }
    if not (run.path / "config.json").exists():
        write(run.path / "config.json", config)
        upload(run.path, run.remote, "--include", "/config.json")
    summary = evaluate(run, study, rows, aliases, rgb, plan)
    log = HOME / "logs/coco" / f"{NAME}.log"
    if log.exists():
        shutil.copyfile(log, run.path / "probe.log")
    run.metadata()
    write(
        run.path / "COMPLETE.json",
        {"sha": SHA, "images": summary["images"], "model": MODEL},
    )
    upload(run.path, run.remote, "--include", "/COMPLETE.json")
    print("Verified validation report and attention.html on Drive", run.remote)


if __name__ == "__main__":
    main()
