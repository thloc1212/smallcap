"""One-stage joint training with an online privileged SmallCap teacher."""

import gc
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from captions import corpus
from contrast_train import BASE, fetch, generate, log_copy, score_once
from crossed_train import LR, SEED, compare_swaps, optimizer
from decompose_eval import compare_prior, swaps
from decompose_train import restore, save_state
from ema_distill import KD, MOMENTUM, StudentTeacher, losses
from ema_probe import audit, cases, encode_views
from ema_views import build_views
from patches import load_visual
from probe_model import weights
from storage import DATA, SHA, Run, write

NAME = "ema-7m-01"
EPOCHS, BS = 4, 192


def smoke(pair, forward, rows):
    device = pair.params[0].device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        ce, kd, stats = forward(rows)
        for name, term in [("CE", ce), ("KL", kd)]:
            pair.bridge.zero_grad(set_to_none=True)
            term.backward(retain_graph=name == "CE")
            norm = torch.nn.utils.clip_grad_norm_(
                pair.params, 1.0, error_if_nonfinite=True
            )
            if (
                not torch.isfinite(term)
                or norm.item() == 0
                or any(p.grad is None for p in pair.params)
                or any(
                    p.grad is not None or p.requires_grad
                    for p in pair.teacher.parameters()
                )
            ):
                raise RuntimeError("Unexpected gradient path: " + name)
            print(
                f"Smoke {name} OK loss={term.item():.5f} student grad={norm.item():.5f} teacher frozen"
            )
        print("Smoke eligible, used, fixes, regressions", stats.tolist())
    pair.bridge.zero_grad(set_to_none=True)


def fit(run, pair, n, forward, evaluate, probe):
    state = run.state
    first = state.get("epoch", 0) + 1
    if first > EPOCHS:
        return state
    steps = math.ceil(n / BS)
    opt, schedule = optimizer(pair.bridge, steps * EPOCHS)
    if state:
        saved = torch.load(
            run.path / state["latest"][0], map_location="cpu", weights_only=True
        )
        restore(saved, state, pair.bridge, opt, schedule)
        pair.ema.load_state_dict(saved["ema"], strict=True)
        if schedule.last_epoch != (first - 1) * steps:
            raise ValueError("Unexpected optimizer step")
        del saved
    pair.bridge.train()
    smoke(pair, forward, list(range(min(BS, n))))
    device = pair.params[0].device
    future = None
    with ThreadPoolExecutor(1) as worker:
        for epoch in range(first, EPOCHS + 1):
            pair.bridge.train()
            order = torch.randperm(
                n, generator=torch.Generator().manual_seed(SEED + epoch)
            ).tolist()
            total = torch.zeros(6, device=device, dtype=torch.float64)
            start = time.monotonic()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for step, i in enumerate(range(0, n, BS), 1):
                if future and future.done():
                    future.result()
                    future = None
                opt.zero_grad(set_to_none=True)
                ce, kd, stats = forward(order[i : i + BS])
                (ce + KD * kd).backward()
                torch.nn.utils.clip_grad_norm_(
                    pair.params, 1.0, error_if_nonfinite=True
                )
                opt.step()
                pair.update()
                schedule.step()
                total[:2] += torch.stack((ce.detach(), kd.detach()))
                total[2:] += stats
                if step == 1 or step % 100 == 0 or step == steps:
                    a, b, c, d, e, f = total.tolist()
                    avg = {
                        "ce": a / step,
                        "kd": b / step,
                        "loss": (a + KD * b) / step,
                        "eligible": int(c),
                        "distilled": int(d),
                        "coverage": d / max(1, c),
                        "fixes": int(e),
                        "regressions": int(f),
                    }
                    if not math.isfinite(avg["loss"]):
                        raise FloatingPointError("Nonfinite loss")
                    eta = (time.monotonic() - start) * (steps - step) / step
                    peak = (
                        torch.cuda.max_memory_allocated(device) / 2**30
                        if device.type == "cuda"
                        else 0.0
                    )
                    print(
                        f"EMA epoch {epoch}/{EPOCHS} step {step}/{steps} CE={avg['ce']:.4f} "
                        f"KD={avg['kd']:.4f} used={avg['coverage']:.1%} "
                        f"lr={schedule.get_last_lr()[0]:.3g} peak={peak:.1f}GiB ETA={eta / 60:.1f}min"
                    )
            if future:
                future.result()
            pair.student.eval()
            previous = state
            state = save_state(
                run.path,
                epoch,
                previous,
                pair.bridge,
                opt,
                schedule,
                evaluate,
                avg,
                ema=pair.ema,
            )
            print(
                "Best validation CIDEr",
                state["best_cider"],
                "student epoch",
                state["best_epoch"],
            )
            print("Teacher vs student token audit, validation only")
            report = probe()
            write(run.path / f"teacher-val-{epoch:02}.json", report)
            for view, z in report.items():
                print(
                    f"{view}: delta top1 {z['top1_delta_pp']:+.3f} pp, "
                    f"delta NLL {z['nll_delta']:+.4f}, fixes {z['fixes']}, regressions {z['regressions']}"
                )
            log_copy(run)
            future = worker.submit(run.backup, state, previous)
        if future:
            future.result()
    return state


def train(run):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a BF16 CUDA GPU")
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    root = run.path
    inputs = fetch()
    tok, index, prompts, ids, tokens, refs = corpus()
    if set(ids) & {index[k] for v in refs.values() for k in v}:
        raise ValueError("Validation/test images in training")
    print("Preparing leave-one-caption-out teacher prompts, train + restval only")
    images = json.loads((DATA / "dataset_coco.json").read_bytes())["images"]
    val = cases(images, set(refs["val"]))
    views, coverage = build_views(images, index, ids, tok)
    del images
    print("Teacher prompt coverage", coverage)
    if coverage["with_teacher"] != 565357 or len(val) != 4993:
        raise ValueError("Unexpected COCO annotation counts")
    encoded = encode_views(val, json.loads((DATA / "retrieval.json").read_bytes()), tok)
    indices = [index[k] for k, _, _ in val]
    if any(p != prompts[i] for p, i in zip(encoded[1], indices, strict=True)):
        raise ValueError("Student prompt misalignment")
    gc.collect()
    student, vision = weights(BASE, "cuda")
    del vision
    pair = StudentTeacher(student)
    count = sum(p.numel() for p in pair.params)
    if count != 7094016 or len(pair.bridge) != 12:
        raise ValueError("Expected all twelve SmallCap 7M bridges")
    config = {
        "sha": SHA,
        "inputs": inputs,
        "seed": SEED,
        "stages": 1,
        "trainable": count,
        "added_parameters_at_inference": 0,
        "initialization": "Yova/SmallCap7M released weights",
        "teacher": "EMA of student cross-attention",
        "teacher_prompt": "four other distinct train references",
        "momentum": MOMENTUM,
        "student_prompt": "original top four retrieved captions",
        "loss": {"ce": 1.0, "gated_kl": KD},
        "gate": "higher teacher likelihood on train token, no top-1 regression, EOS excluded",
        "coverage": coverage,
        "train_images": len(set(ids)),
        "audit_images": len(val),
        "epochs": EPOCHS,
        "batch": BS,
        "steps": math.ceil(len(ids) / BS),
        "lr": LR,
        "optimizer": "AdamW 5% warmup + cosine",
        "precision": "BF16 train, FP16 beam",
        "beams": 3,
        "selection": "student validation CIDEr without privileged prompts",
    }
    path = root / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        raise RuntimeError("Resume with the same run configuration")
    write(path, config)
    (root / "dependencies.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    print(
        f"Student {count} trainable, teacher EMA={MOMENTUM}, {EPOCHS} epochs x {config['steps']} steps, "
        f"batch={BS}, LR={LR}, KL weight={KD}, {torch.cuda.get_device_name()}"
    )
    log_copy(run)
    run.metadata()
    visual = load_visual(index, "cuda")

    def forward(rows):
        return losses(pair, tok, prompts, views, ids, tokens, visual, rows)

    def decode(pairs):
        return generate(student, None, tok, visual, None, prompts, pairs)

    def evaluate(label, split):
        def make():
            keys = sorted(refs[split])
            texts = decode([(index[k], index[k]) for k in keys])
            return [
                {"image_name": str(k), "prediction": text, "captions": refs[split][k]}
                for k, text in zip(keys, texts, strict=True)
            ]

        return score_once(root, label, split == "test", make)

    def probe():
        return audit(
            student,
            pair.teacher,
            val,
            encoded,
            visual,
            indices,
            tok.pad_token_id,
            bs=64,
            placebo=False,
        )

    state = fit(run, pair, len(ids), forward, evaluate, probe)
    student.eval()
    pair.bridge.load_state_dict(
        torch.load(root / state["best"][0], map_location="cpu", weights_only=True)
    )
    print(
        "Student-only test, best epoch",
        state["best_epoch"],
        "validation CIDEr",
        state["best_cider"],
    )
    label = "ema-student-test"
    test = evaluate(label, "test")
    log_copy(run)
    run.metadata()
    probe_swaps = swaps(root, index, decode, state["best_label"])
    prior = compare_prior(root, test, label)
    check = json.loads(
        (root / f"teacher-val-{state['best_epoch']:02}.json").read_bytes()
    )
    summary = {
        "sha": SHA,
        "best_epoch": state["best_epoch"],
        "best_validation": state["best_cider"],
        "test": test,
        "teacher_validation": check,
        "validation_swaps": probe_swaps,
        "previous": prior,
        "swap_changes": compare_swaps(probe_swaps, prior),
    }
    print("Student test", test, "deltas vs stored results", prior.get("delta"))
    write(root / "comparison.json", summary)
    log_copy(run)
    run.metadata()
    write(root / "COMPLETE.json", summary)
    run.metadata()
    print("Verified teacher/student results", run.remote)


if __name__ == "__main__":
    if sys.argv[1:] != [NAME]:
        raise SystemExit("Launch tools/molab.sh all coco " + NAME)
    run = Run(NAME)
    if run.completed:
        run.metadata()
        print("Already completed", run.remote)
    else:
        train(run)
