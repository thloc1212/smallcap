"""Molab job: one optimizer updates the released bridge, Contrast and both new paths."""

import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from captions import corpus
from contrast import Contrast
from contrast_train import BASE, fetch, log_copy, score_once
from crossed_train import POOL_SHA, compare_swaps
from decompose_eval import compare_prior, swaps
from decompose_train import restore, save_state
from join_data import prepare, utilities
from left_join import (
    NEW,
    UTILITY_WEIGHT,
    VISUAL_WEIGHT,
    Parts,
    caption_loss,
    generate,
    transfer_loss,
)
from patches import load_visual
from probe_model import weights
from storage import DATA, HOME, REMOTE, SHA, Run, digest, rc, write

NAME = "leftjoin-7m-01"
EPOCHS, BS, SEED = 4, 192, 42
PARENT = "contrast-7m-01/best-03.pt"
PARENT_HASH = "d6e2b352c06ee2b5772617342a26d9bfeca403d7f071079cd58b15b5d1c94db1"
RATES = {"bridge": 3e-6, "contrast": 1e-5, "proposal": 1e-4, "transfer": 1e-4}


def load_contrast():
    path = HOME / "data/leftjoin" / PARENT
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or digest(path) != PARENT_HASH:
        rc("copyto", REMOTE + "runs/coco/" + PARENT, path, "--checksum")
    if digest(path) != PARENT_HASH:
        raise ValueError("Unexpected Contrast weights")
    head = Contrast()
    head.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return head


def optimizer(parts, total):
    groups = [
        {"name": name, "lr": lr, "params": list(getattr(parts, name).parameters())}
        for name, lr in RATES.items()
    ]
    all_params = [p for g in groups for p in g["params"]]
    if len({id(p) for p in all_params if p.requires_grad}) != len(all_params) or len(
        all_params
    ) != len(list(parts.parameters())):
        raise ValueError(
            "Optimizer groups overlap, missed parameters or include a frozen tensor"
        )
    opt = torch.optim.AdamW(groups, weight_decay=0.01, fused=all_params[0].is_cuda)
    warm = max(1, int(total * 0.05))

    def scale(t):
        if t < warm:
            return (t + 1) / warm
        return (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))) / 2

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, scale)


def teacher_labels(run, model, cases, tok, prompts, visual):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Teacher must be frozen before the first student step")
    path = run.path / "teacher.json"
    signature = hashlib.sha256(repr(cases).encode()).hexdigest()
    if path.exists():
        data = json.loads(path.read_bytes())
        if data["sha"] != SHA or data["signature"] != signature:
            raise ValueError("Wrong cached teacher inputs")
        u = torch.tensor(data["utility"])
    else:
        u = utilities(model, cases, prompts, tok, visual)
        data = {
            "sha": SHA,
            "signature": signature,
            "utility": u.tolist(),
            "mean_own": u[:, 0].mean().item(),
            "mean_other": u[:, 1].mean().item(),
            "own_greater": (u[:, 0] > u[:, 1]).float().mean().item(),
            "opposite_sign": int(((u[:, 0] > 0) & (u[:, 1] < 0)).sum()),
        }
        write(path, data)
        log_copy(run)
        run.metadata()
    if u.shape != (len(cases), 2) or not torch.isfinite(u).all() or u.abs().sum() == 0:
        raise ValueError("Invalid cached teacher measurements")
    print(
        "Teacher log probability effects",
        {k: v for k, v in data.items() if k != "utility"},
    )
    return u.to(visual.device)


def smoke(parts, forward, n):
    device = next(parts.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        selected = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))[
            :BS
        ].tolist()
        ce, aux, kd, _ = forward(selected, [0, 1])
        loss = ce + VISUAL_WEIGHT * aux + UTILITY_WEIGHT * kd
        if not torch.isfinite(loss):
            raise FloatingPointError("Bad smoke loss")
        loss.backward()
        for name in RATES:
            ps = list(getattr(parts, name).parameters())
            g = torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True)
            if not g.item() or any(p.grad is None for p in ps):
                raise ValueError("Disconnected: " + name)
            print(
                f"Smoke OK {name}: {sum(p.numel() for p in ps):,} weights, grad={g.item():.5g}"
            )
        parts.zero_grad(set_to_none=True)


def fit(run, parts, n, n_pairs, forward, evaluate):
    state = run.state
    first = state.get("epoch", 0) + 1
    if first > EPOCHS:
        return state
    steps = math.ceil(n / BS)
    if n_pairs < steps or n_pairs < 2:
        raise ValueError("Too few training interventions")
    opt, sched = optimizer(parts, steps * EPOCHS)
    if state:
        saved = torch.load(
            run.path / state["latest"][0], map_location="cpu", weights_only=True
        )
        restore(saved, state, parts, opt, sched)
        if sched.last_epoch != (first - 1) * steps:
            raise ValueError("Incorrect resume step")
        del saved
    parts.train()
    smoke(parts, forward, n)
    device = next(parts.parameters()).device
    future = None
    with ThreadPoolExecutor(1) as worker:
        for epoch in range(first, EPOCHS + 1):
            parts.train()
            rng = torch.Generator().manual_seed(SEED + epoch)
            order = torch.randperm(n, generator=rng).tolist()
            pairs = torch.randperm(n_pairs, generator=rng).tolist()
            total = torch.zeros(7, device=device, dtype=torch.float64)
            start = time.monotonic()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for j, pos in enumerate(range(0, n, BS), 1):
                if future and future.done():
                    future.result()
                    future = None
                opt.zero_grad(set_to_none=True)
                ce, aux, kd, stats = forward(
                    order[pos : pos + BS],
                    pairs[(j - 1) * n_pairs // steps : j * n_pairs // steps],
                )
                loss = ce + VISUAL_WEIGHT * aux + UTILITY_WEIGHT * kd
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    parts.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                sched.step()
                total[:3] += torch.stack([ce.detach(), aux.detach(), kd.detach()])
                total[3:] += stats
                if j == 1 or j % 100 == 0 or j == steps:
                    c, v, u, count, top, extra, correct = total.tolist()
                    avg = {
                        "loss": (c + VISUAL_WEIGHT * v + UTILITY_WEIGHT * u) / j,
                        "ce": c / j,
                        "visual": v / j,
                        "utility": u / j,
                        "top8": top / max(count, 1),
                        "union": (top + extra) / max(count, 1),
                        "added": int(extra),
                        "accuracy": correct / max(count, 1),
                    }
                    if not math.isfinite(avg["loss"]):
                        raise FloatingPointError("Nonfinite training loss")
                    eta = (time.monotonic() - start) * (steps - j) / j / 60
                    peak = (
                        torch.cuda.max_memory_allocated() / 2**30
                        if device.type == "cuda"
                        else 0
                    )
                    print(
                        f"Join {epoch}/{EPOCHS} step {j}/{steps} CE={c / j:.4f} visual={v / j:.4f} transfer={u / j:.4f} "
                        f"coverage={avg['top8']:.2%}->{avg['union']:.2%} peak={peak:.1f}GiB ETA={eta:.1f}min"
                    )
            if future:
                future.result()
            parts.eval()
            previous = state
            state = save_state(
                run.path, epoch, previous, parts, opt, sched, evaluate, avg
            )
            print(
                "Best validation CIDEr",
                state["best_cider"],
                "epoch",
                state["best_epoch"],
            )
            log_copy(run)
            future = worker.submit(run.backup, state, previous)
        if future:
            future.result()
    return state


@torch.inference_mode()
def controls(model, parts, tok, prompts, clean, visual, table, index, refs):
    """Fixed validation prefixes, never used to select the checkpoint."""
    keys = sorted(refs)
    ids = [index[i] for i in keys]
    tokens = tok([refs[i][0].strip().lower() for i in keys], add_special_tokens=False)[
        "input_ids"
    ]
    report = {"images": len(keys)}
    for shuffle, label in [(False, "real"), (True, "rotated_source_patches")]:
        totals = torch.zeros(5, dtype=torch.float64, device=visual.device)
        for start in range(0, len(ids), 64):
            rows = list(range(start, min(start + 64, len(ids))))
            ce, _, s = caption_loss(
                model,
                parts,
                tok,
                prompts,
                clean,
                ids,
                tokens,
                rows,
                visual,
                table,
                shuffle,
            )
            totals[0] += ce * (s[0] + len(rows))
            totals[1:] += s
        nll, n, covered, extra, hits = totals.tolist()
        report[label] = {
            "nll": nll / (n + len(keys)),
            "positions": int(n),
            "top8": covered / n,
            "union": (covered + extra) / n,
            "extra": int(extra),
            "top1": hits / n,
        }
    print("Validation source shuffle control", report)
    return report


def train(run):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a BF16 CUDA GPU")
    root = run.path
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    inputs = fetch()
    contrast = load_contrast()
    tok, index, prompts, ids, tokens, refs = corpus()
    if set(ids) & {index[k] for split in refs.values() for k in split}:
        raise RuntimeError("Unexpected validation/test training IDs")
    clean = tok.encode("This image shows ", add_special_tokens=False)
    training = run.state.get("epoch", 0) < EPOCHS
    print("Recovering train sources, BPE spans and donor votes")
    table, counts, cases, report = prepare(
        DATA / "dataset_coco.json",
        json.loads((DATA / "retrieval.json").read_bytes()),
        index,
        tok,
        prompts,
        "cuda",
        training,
    )
    if training:
        if report["pairs_sha256"] != POOL_SHA or report["captions"] != len(ids):
            raise RuntimeError("Unexpected training pairs")
        write(root / "mining.json", report)
    gc.collect()
    model, vision = weights(BASE, "cuda")
    del vision
    visual = load_visual(index, "cuda")
    if training:
        # The teacher is evaluated once with its original frozen weights.
        # The model becomes the student only AFTER these labels are detached.
        u = teacher_labels(run, model, cases, tok, prompts, visual)
    parts = Parts(model, contrast).cuda()
    params = {
        key: sum(p.numel() for p in getattr(parts, key).parameters()) for key in RATES
    }
    if (
        len(parts.bridge) != 12
        or params["bridge"] != 7094016
        or params["contrast"] != 368640
    ):
        raise ValueError("Unexpected 7M or Contrast architecture")
    if {id(p) for p in model.trainable().values()} != {
        id(p) for p in parts.bridge.parameters()
    }:
        raise RuntimeError("Unexpected backbone gradients")
    config = {
        "sha": SHA,
        "seed": SEED,
        "inputs": inputs,
        "stages": 1,
        "trainable": params,
        "total_trainable": sum(params.values()),
        "initialization": ["Yova/SmallCap7M", PARENT],
        "contrast_sha256": PARENT_HASH,
        "provenance": counts,
        "epochs": EPOCHS,
        "batch": BS,
        "lr": RATES,
        "steps": math.ceil(len(ids) / BS),
        "teacher": "frozen released SmallCap, key masking on train",
        "loss": {"caption": 1, "visual": VISUAL_WEIGHT, "transfer": UTILITY_WEIGHT},
        "retrieval": 4,
        "top_k": 8,
        "extra_candidates": NEW,
        "query_prompt": clean,
        "beams": 3,
        "precision": "BF16 train, FP16 beam",
        "selection": "validation CIDEr",
    }
    path = root / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        raise RuntimeError("Config changed. Resume the original SHA.")
    write(path, config)
    (root / "dependencies.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    print(
        f"Left Join joint fine-tuning, {params}, {EPOCHS} epochs x {config['steps']} steps, batch={BS}, {torch.cuda.get_device_name()}"
    )
    log_copy(run)
    run.metadata()

    def forward(rows, subset):
        ce, aux, stats = caption_loss(
            model, parts, tok, prompts, clean, ids, tokens, rows, visual, table
        )
        kd = transfer_loss(
            model, parts, clean, table, visual, cases, u, subset, tok.pad_token_id
        )
        return ce, aux, kd, stats

    def decode(pairs):
        return generate(model, parts, tok, visual, table, prompts, clean, pairs)

    def evaluate(label, split):
        def make():
            keys = sorted(refs[split])
            texts = decode([(index[i], index[i]) for i in keys])
            return [
                {"image_name": str(i), "prediction": s, "captions": refs[split][i]}
                for i, s in zip(keys, texts, strict=True)
            ]

        return score_once(root, label, split == "test", make)

    if training:
        # Catch any live beam/API mismatch before committing GPU time to epoch 1.
        examples = decode([(ids[0], ids[0]), (ids[7], ids[7])])
        print("Initial train beam smoke", examples)
    state = fit(run, parts, len(ids), len(cases), forward, evaluate)
    parts.load_state_dict(
        torch.load(root / state["best"][0], map_location="cpu", weights_only=True)
    )
    model.eval()
    parts.eval()
    label = "leftjoin-test"
    print("Full COCO test, best validation epoch", state["best_epoch"])
    test = evaluate(label, "test")
    log_copy(run)
    run.metadata()
    swap = swaps(root, index, decode, state["best_label"])
    control_path = root / "validation-control.json"
    if not control_path.exists():
        write(
            control_path,
            controls(
                model, parts, tok, prompts, clean, visual, table, index, refs["val"]
            ),
        )
    prior = compare_prior(root, test, label)
    comparison = {
        "sha": SHA,
        "best_epoch": state["best_epoch"],
        "best_validation": state["best_cider"],
        "test": test,
        "validation_swaps": swap,
        "source_control": json.loads(control_path.read_bytes()),
        "previous": prior,
        "swap_changes": compare_swaps(swap, prior),
    }
    print("Left Join test", test, "deltas vs stored results", prior.get("delta"))
    write(root / "comparison.json", comparison)
    log_copy(run)
    run.metadata()
    write(root / "COMPLETE.json", comparison)
    run.metadata()
    print("Verified Left Join results", run.remote)


if __name__ == "__main__":
    if sys.argv[1:] != [NAME]:
        raise SystemExit("Launch tools/molab.sh all coco " + NAME)
    run = Run(NAME)
    if run.completed:
        run.metadata()
        print("Already completed", run.remote)
    else:
        train(run)
