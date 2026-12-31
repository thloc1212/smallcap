"""One-stage training of local evidence for frozen SmallCap beam expansion."""

import gc
import json
import os
import shutil
import subprocess as sp
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from captions import corpus
from contrast import Contrast, caption, objective
from contrast_check import check_visual
from contrast_data import K, choose, frozen_cache, neighbors, statistics, teacher
from contrast_votes import consensus, vote_index
from jdk4py import JAVA_HOME
from patches import load_visual
from probe_model import pad, weights
from storage import BANK, DATA, HOME, REMOTE, SHA, Run, digest, rc, write
from transformers import get_cosine_schedule_with_warmup

NAME = "contrast-7m-01"
BASE = HOME / "data/probe7/v1"
HERE = Path(__file__).resolve().parent
EPOCHS = 4
BS = 256
LR = 3e-4
SEED = 42


def fetch(joint=False):
    """Verify shared features and select GPT-2 or the released captioner for this run."""
    files = {}
    for manifest, folder, remote in [
        ("inputs.json", DATA, BANK),
        ("probe_inputs.json", BASE, REMOTE + "data/probe7/v1"),
    ]:
        hashes = json.loads((HERE / manifest).read_bytes())
        folder.mkdir(exist_ok=True, parents=True)
        skip = {"ViT-B-32.pt", "gpt2/model.safetensors", "rgb.npy"}
        if joint:
            skip.remove("gpt2/model.safetensors")
            skip.update({"pytorch_model.bin", "config.json"})
        subset = {
            k: v
            for k, v in hashes.items()
            if k not in skip
        }
        filters = [s for k in subset for s in ("--include", "/" + k)]
        rc(
            "copy",
            remote,
            folder,
            "--checksum",
            "--stats",
            "20s",
            "--stats-one-line",
            "--stats-log-level",
            "NOTICE",
            *filters,
        )
        for name, expected in subset.items():
            if digest(folder / name) != expected:
                raise RuntimeError("Unexpected input " + name)
            files[manifest + "/" + name] = expected
            print("Verified", name)
    cache = DATA / "patches"
    cache.mkdir(exist_ok=True, parents=True)
    rc("copyto", BANK + "/patches/verified.json", cache / "verified.json", "--checksum")
    shards = json.loads((cache / "verified.json").read_bytes())
    expected = {"val2017-000000.npz"} | {
        f"train2017-{i:06}.npz" for i in range(0, 118287, 5000)
    }
    if set(shards) != expected:
        raise RuntimeError("The original COCO patch cache is incomplete")
    files["patches/verified.json"] = digest(cache / "verified.json")
    with zipfile.ZipFile(DATA / "evaluation.zip") as archive:
        archive.extractall(DATA)
    os.environ["PATH"] = str(Path(JAVA_HOME) / "bin") + os.pathsep + os.environ["PATH"]
    return files


def snapshot(path, obj):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)
    return path.name, digest(path)


def log_copy(run):
    log = HOME / "logs/coco" / (run.path.name + ".log")
    if log.exists():
        shutil.copyfile(log, run.path / "train.log")


def update(head, emb, batch, strong, im):
    visual, spans, h, ids, values, target = batch
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
        delta = head(visual, spans, emb, h, ids)
        shuffled = head(visual.roll(1, 0), spans, emb, h, ids)
    strong = strong & (im != im.roll(1, 0))[:, None]
    return objective(delta, values, target, shuffled, strong)


@torch.inference_mode()
def generate(model, head, tok, visual, spans, prompts, pairs):
    """The second index only selects the source of retrieval, including in swaps."""
    if head is not None:
        head.eval()
    model.eval()
    order = sorted(range(len(pairs)), key=lambda n: len(prompts[pairs[n][1]]))
    texts = [None] * len(order)
    for j in range(0, len(order), 32):
        group = order[j : j + 32]
        images = [pairs[n][0] for n in group]
        neighbors_ = [pairs[n][1] for n in group]
        x, mask = pad([prompts[i] for i in neighbors_], visual.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=visual.is_cuda):
            context = spans[neighbors_] if spans is not None else None
            pred = caption(model, head, x, mask, visual[images], context, tok)
        for n, text in zip(group, tok.batch_decode(pred.cpu()), strict=False):
            texts[n] = (
                text.replace(tok.pad_token, "").removesuffix(tok.eos_token).strip()
            )
        if j % 800 == 0:
            print("Decoded", min(j + len(group), len(order)), "/", len(order))
    return texts


def score_once(root, label, full, make):
    """Resume an interrupted evaluation without rescoring an already finished one."""
    path = root / (label + "-predictions.json")
    result = root / (label + "-metrics.json")
    if not path.exists():
        write(path, make())
    if not result.exists() or not (root / (label + "-cider.json")).exists():
        sp.run(
            [
                sys.executable,
                "tools/score.py",
                str(path),
                str(result),
                "--cider-out",
                str(root / (label + "-cider.json")),
            ]
            + (["--full"] if full else []),
            check=True,
        )
    scores = json.loads(result.read_bytes())["scores_x100"]
    if "CIDEr" not in scores or (full and not {"SPICE", "METEOR"} <= scores.keys()):
        raise ValueError("Incomplete scores for " + label)
    print(label, scores)
    return scores


def compare_cider(root, first, second):
    import numpy as np

    before, after = [
        json.loads((root / (label + "-cider.json")).read_bytes())
        for label in (first, second)
    ]
    if not before or before.keys() != after.keys():
        raise ValueError("Expected the same evaluated images")
    diffs = np.array([after[k] - before[k] for k in sorted(before)])
    rng = np.random.default_rng(SEED)
    samples = np.concatenate(
        [rng.choice(diffs, (100, len(diffs))).mean(1) for _ in range(50)]
    )
    return dict(
        images=len(diffs),
        wins=int((diffs > 1e-6).sum()),
        losses=int((diffs < -1e-6).sum()),
        delta=round(float(diffs.mean()), 4),
        ci95=np.percentile(samples, [2.5, 97.5]).round(4).tolist(),
    )


def challenge(root, index, decode, head):
    """Matched retrieval swaps on validation only. Labels never enter generation."""
    from probe_cases import annotate, conflicts, mentions
    from probe_report import export, paired

    if (root / "validation-swaps.json").exists():
        return json.loads((root / "validation-swaps.json").read_bytes())
    data = json.loads((BASE / "val.json").read_bytes())
    rows, aliases = data["rows"], data["aliases"]
    annotate(rows, aliases)
    cases = conflicts(rows)
    pairs = [
        (index[rows[u]["id"]], index[rows[v]["id"]])
        for i, j, _, _ in cases
        for u, v in [(i, j), (j, i)]
    ]
    print("Validation only, matched retrieval swaps", len(cases))
    records = []
    report = {}
    for name, which in [("baseline", None), ("contrast", head)]:
        orig = {
            int(r["image_name"]): r["prediction"]
            for r in json.loads((root / (name + "-val-predictions.json")).read_bytes())
        }
        path = root / (name + "-swaps.json")
        if not path.exists():
            write(path, decode(which, pairs))
        changed = json.loads(path.read_bytes())
        t = []
        for n, (i, j, obj, anchor) in enumerate(cases):
            a, b = rows[i]["id"], rows[j]["id"]
            captions = dict(
                AA=orig[a], AB=changed[2 * n], BA=changed[2 * n + 1], BB=orig[b]
            )
            hit = {k: int(obj in mentions(v, aliases)) for k, v in captions.items()}
            records.append(
                dict(
                    method=name,
                    A=a,
                    B=b,
                    target=obj,
                    anchor=anchor,
                    **captions,
                    **{"mention_" + k: v for k, v in hit.items()},
                )
            )
            t.append(hit)
        report[name] = {k: sum(r[k] for r in t) for k in ["AA", "AB", "BA", "BB"]}
        if name == "baseline":
            old = t
        else:
            report["delta_pp"] = {
                k: paired([(n, r[k] - old[n][k]) for n, r in enumerate(t)])
                for k in ["AA", "AB", "BA", "BB"]
            }
    report["pairs"] = len(cases)
    export(root / "validation-swaps.csv", records)
    write(root / "validation-swaps.json", report)
    return report


def train(run):
    root = run.path
    inputs = fetch()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select the RTX PRO 6000 with native BF16")
    tok, index, prompts, ids, tokens, refs = corpus()
    if set(ids) & {index[k] for r in refs.values() for k in r}:
        raise ValueError("Training and held-out image IDs overlap")
    raw = json.loads((DATA / "retrieval.json").read_bytes())
    spans = neighbors(tok, [raw[str(k)][:4] for k in index], "cuda")
    del raw
    gc.collect()
    model, vision = weights(BASE, "cuda")
    del vision
    emb = model.get_input_embeddings().weight.detach()
    head = Contrast().cuda()
    steps = (len(ids) + BS - 1) // BS
    config = dict(
        sha=SHA,
        base="Yova/SmallCap7M",
        trainable=sum(p.numel() for p in head.parameters()),
        epochs=EPOCHS,
        lr=LR,
        batch=BS,
        seed=SEED,
        beams=3,
        retrieval=4,
        top_k=K,
        inputs=inputs,
        train_images=len(set(ids)),
        captions=len(ids),
        precision="BF16 head, FP16 teacher",
        steps=steps,
        optimizer="AdamW, cosine, 5% warmup",
        selection="validation CIDEr",
    )
    if (root / "config.json").exists() and config != json.loads(
        (root / "config.json").read_bytes()
    ):
        raise ValueError("Different run settings, use the original commit")
    write(root / "config.json", config)
    (root / "dependencies.txt").write_bytes(
        sp.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    print(
        "Frozen SmallCap 7M, one stage, training",
        config["trainable"],
        "parameters on",
        torch.cuda.get_device_name(),
    )
    run.metadata()
    visual = load_visual(index, "cuda")

    def decode(which, pairs):
        return generate(model, which, tok, visual, spans, prompts, pairs)

    def evaluate(which, label, split):
        def make():
            keys = sorted(refs[split])
            texts = decode(which, [(index[k], index[k]) for k in keys])
            return [
                dict(image_name=str(k), prediction=t, captions=refs[split][k])
                for k, t in zip(keys, texts, strict=False)
            ]

        return score_once(root, label, split == "test", make)

    state = run.state
    if state.get("epoch", 0) < EPOCHS:
        votes = vote_index(ids, tokens, tok.eos_token_id, "cuda")
        sample = list(range(0, 80, 5))
        smoke = teacher(model, tok, prompts, ids, tokens, visual, sample)
        smoke["image"] = torch.tensor([ids[i] for i in sample], device="cuda")
        signal = consensus(smoke["ids"], smoke["image"], smoke["target"], votes)
        check = update(
            head, emb, choose(smoke, slice(None), visual, spans), signal, smoke["image"]
        )
        check.backward()
        if not torch.isfinite(check) or any(
            p.grad is None or not torch.isfinite(p.grad).all()
            for p in head.parameters()
        ):
            raise ValueError("Invalid gradient or loss on one batch")
        head.zero_grad(set_to_none=True)
        sanity = [(ids[i], ids[i]) for i in range(0, 16, 5)]
        if decode(None, sanity) != decode(head, sanity):
            raise RuntimeError("Untrained head changed beam decoding")
        print("Smoke OK: forward, backward, unmodified initial beams", check.item())
    base_val = evaluate(None, "baseline-val", "val")
    log_copy(run)
    run.metadata()
    if state.get("epoch", 0) < EPOCHS:
        cache = frozen_cache(model, tok, prompts, ids, tokens, visual)
        counts = statistics(cache)
        strong = torch.empty_like(cache["target"], dtype=torch.bool)
        for start_row in range(0, len(ids), 8192):
            rows = slice(start_row, start_row + 8192)
            strong[rows] = consensus(
                cache["ids"][rows], cache["image"][rows], cache["target"][rows], votes
            )
        counts["consensus_pairs"] = int(strong.sum())
        counts["consensus_repairs"] = int((strong & (cache["target"] > 0)).sum())
        del votes
        print("Automatic train mining", counts)
        write(root / "mining.json", counts)
        del tokens
        opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.01, fused=True)
        scheduler = get_cosine_schedule_with_warmup(
            opt, int(0.05 * steps * EPOCHS), steps * EPOCHS
        )
        if state:
            saved = torch.load(
                root / state["latest"][0], map_location="cpu", weights_only=True
            )
            head.load_state_dict(saved["weights"])
            opt.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["schedule"])
            torch.cuda.set_rng_state(saved["cuda"])
            del saved
        future = None
        with ThreadPoolExecutor(1) as pool:
            for epoch in range(state.get("epoch", 0) + 1, EPOCHS + 1):
                head.train()
                order = torch.randperm(
                    len(ids), generator=torch.Generator().manual_seed(SEED + epoch)
                ).cuda()
                start = time.monotonic()
                total = 0.0
                for step, pos in enumerate(range(0, len(ids), BS), 1):
                    if future and future.done():
                        future.result()
                        future = None
                    opt.zero_grad(set_to_none=True)
                    sample = order[pos : pos + BS]
                    loss = update(
                        head,
                        emb,
                        choose(cache, sample, visual, spans),
                        strong[sample],
                        cache["image"][sample],
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        head.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    scheduler.step()
                    total += loss.item()
                    if step == 1 or step % 100 == 0 or step == steps:
                        print(
                            f"epoch {epoch}/{EPOCHS} step {step}/{steps} loss {total / step:.4f} "
                            f"lr {scheduler.get_last_lr()[0]:.3g} elapsed {time.monotonic() - start:.0f}s"
                        )
                if future:
                    future.result()
                # Epoch labels are bound to the exact state, including after an interrupted backup.
                name = f"val-{epoch:02}"
                params = {k: p.detach().cpu() for k, p in head.state_dict().items()}
                tag = digest_weights(params)
                label = name + "-" + tag[:12]
                scores = evaluate(head, label, "val")
                previous = state
                state = dict(
                    previous,
                    sha=SHA,
                    epoch=epoch,
                    loss=total / steps,
                    validation=scores,
                    weights_hash=tag,
                )
                if scores["CIDEr"] > previous.get("best_cider", -1):
                    state.update(
                        best=snapshot(root / f"best-{epoch:02}.pt", params),
                        best_cider=scores["CIDEr"],
                        best_epoch=epoch,
                        best_label=label,
                    )
                state["latest"] = snapshot(
                    root / f"resume-{epoch:02}.pt",
                    dict(
                        weights=params,
                        optimizer=opt.state_dict(),
                        schedule=scheduler.state_dict(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                )
                print(
                    "Best trained validation CIDEr",
                    state["best_cider"],
                    "epoch",
                    state["best_epoch"],
                    "vs frozen baseline",
                    base_val["CIDEr"],
                )
                log_copy(run)
                future = pool.submit(run.backup, state, previous)
            if future:
                future.result()
        del cache
    head.load_state_dict(
        torch.load(root / state["best"][0], map_location="cpu", weights_only=True)
    )
    shutil.copyfile(
        root / (state["best_label"] + "-predictions.json"),
        root / "contrast-val-predictions.json",
    )
    swaps = challenge(root, index, decode, head)
    print("Validation swaps", swaps)
    controls = root / "val-token-control.json"
    validation_control = (
        json.loads(controls.read_bytes())
        if controls.exists()
        else check_visual(
            root, model, head, tok, visual, spans, index, prompts, refs["val"]
        )
    )
    run.metadata()
    tests = {}
    for label, which in [("baseline", None), ("contrast", head)]:
        tests[label] = evaluate(which, label + "-test", "test")
        log_copy(run)
        run.metadata()

    def delta(a, b):
        return {k: round(b[k] - v, 4) for k, v in a.items()}

    summary = dict(
        sha=SHA,
        best_epoch=state["best_epoch"],
        best_validation=state["best_cider"],
        baseline_validation=base_val["CIDEr"],
        validation_delta=round(state["best_cider"] - base_val["CIDEr"], 4),
        paired_test_cider=compare_cider(root, "baseline-test", "contrast-test"),
        paired_val_cider=compare_cider(root, "baseline-val", state["best_label"]),
        test=tests,
        test_delta=delta(tests["baseline"], tests["contrast"]),
        validation_swaps=swaps,
        token_control=validation_control,
    )
    write(root / "comparison.json", summary)
    print(json.dumps(summary, indent=2))
    log_copy(run)
    run.metadata()
    write(root / "COMPLETE.json", summary)
    run.metadata()
    print("Verified contrast results", run.remote)


def digest_weights(params):
    import hashlib

    h = hashlib.sha256()
    for k, x in sorted(params.items()):
        h.update(k.encode())
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    if sys.argv[1:] != [NAME]:
        raise SystemExit("Unexpected run. Use bash tools/molab.sh all coco " + NAME)
    run = Run(NAME)
    if run.completed:
        run.metadata()
        print("Already completed", run.remote, (run.path / "COMPLETE.json").read_text())
    else:
        train(run)
