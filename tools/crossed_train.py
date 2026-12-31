"""One-stage caption CE and image/retrieval interventions on the published bridge."""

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
from crossed import bridge_only, losses, sample_pairs
from crossed_data import mine, train_refs
from decompose_eval import compare_prior, swaps
from decompose_train import restore, save_state
from patches import load_visual
from probe_model import weights
from storage import DATA, SHA, Run, write

NAME = "crossed-7m-01"
SEED, EPOCHS, BS, PAIRS = 42, 4, 192, 2
LR, AUX = 1e-5, 0.03
POOL_SHA = "bd76f84fc2dd057191b8eeb40eb6e98c1b917f93f31c4e1322dbafdb3f94b51b"
DETAILS = ("loss", "ce", "crossed", "natural", "swapped", "image", "prompt")


def optimizer(bridge, steps):
    opt = torch.optim.AdamW(
        [{"name": "bridge", "params": bridge.parameters()}],
        lr=LR,
        weight_decay=0.01,
        fused=next(bridge.parameters()).is_cuda,
    )
    warm = max(1, int(steps * 0.05))

    def decay(n):
        if n < warm:
            return (n + 1) / warm
        return (1 + math.cos(math.pi * (n - warm) / max(1, steps - warm))) / 2

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, decay)


def smoke(bridge, forward, n, pool):
    device = next(bridge.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        rows = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))[
            :BS
        ].tolist()
        ce, aux, _ = forward(rows, sample_pairs(pool, min(16, len(pool)), SEED))
        for name, term in (("caption", ce), ("crossed", aux)):
            bridge.zero_grad(set_to_none=True)
            term.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                bridge.parameters(), 1.0, error_if_nonfinite=True
            )
            if (
                not torch.isfinite(term)
                or norm.item() == 0
                or any(p.grad is None for p in bridge.parameters())
            ):
                raise RuntimeError("Disconnected or non-finite gradient for " + name)
            print(
                f"Smoke {name} OK loss {term.item():.5f} gradient norm {norm.item():.5f}"
            )
    bridge.zero_grad(set_to_none=True)


def fit(run, bridge, n, pool, forward, evaluate):
    state = run.state
    first = state.get("epoch", 0) + 1
    if first > EPOCHS:
        return state
    steps = math.ceil(n / BS)
    opt, schedule = optimizer(bridge, steps * EPOCHS)
    if state:
        saved = torch.load(
            run.path / state["latest"][0], map_location="cpu", weights_only=True
        )
        restore(saved, state, bridge, opt, schedule)
        if schedule.last_epoch != (first - 1) * steps:
            raise ValueError("Restored step count disagrees with epoch")
        del saved
    bridge.train()
    smoke(bridge, forward, n, pool)
    device = next(bridge.parameters()).device
    future = None
    with ThreadPoolExecutor(1) as worker:
        for epoch in range(first, EPOCHS + 1):
            bridge.train()
            order = torch.randperm(
                n, generator=torch.Generator().manual_seed(SEED + epoch)
            ).tolist()
            sampled = sample_pairs(pool, PAIRS * steps, SEED + 1000 + epoch)
            totals = torch.zeros(len(DETAILS), device=device)
            start = time.monotonic()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for step, i in enumerate(range(0, n, BS), 1):
                if future and future.done():
                    future.result()
                    future = None
                opt.zero_grad(set_to_none=True)
                pairs = sampled[(step - 1) * PAIRS : step * PAIRS]
                ce, aux, detail = forward(order[i : i + BS], pairs)
                loss = ce + AUX * aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    bridge.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                schedule.step()
                totals += torch.cat((torch.stack((loss, ce, aux)).detach(), detail))
                if step == 1 or step % 100 == 0 or step == steps:
                    elapsed = time.monotonic() - start
                    peak = (
                        torch.cuda.max_memory_allocated() / 2**30
                        if device.type == "cuda"
                        else 0
                    )
                    averages = dict(zip(DETAILS, (totals / step).tolist(), strict=True))
                    stats = " ".join(f"{k} {v:.4f}" for k, v in averages.items())
                    print(
                        f"Crossed epoch {epoch}/{EPOCHS} step {step}/{steps} {stats} "
                        f"lr {schedule.get_last_lr()[0]:.3g} peak {peak:.1f} GiB "
                        f"train ETA {elapsed * (steps - step) / step:.0f}s"
                    )
            if future:
                future.result()
            bridge.eval()
            previous = state
            state = save_state(
                run.path, epoch, previous, bridge, opt, schedule, evaluate, averages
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


def compare_swaps(report, previous):
    """Separate genuine 1010 -> 1100 repairs from merely suppressing mentions."""
    out = {}
    for method, record in previous.get("patterns", {}).items():
        old = record["previous"]
        edges = record["transitions"]
        out[method] = {
            "image_delta": report["follows_image"] - old.get("1100", 0),
            "prompt_delta": report["follows_prompt"] - old.get("1010", 0),
            "prompt_to_image": edges.get("1010 -> 1100", 0),
            "image_to_prompt": edges.get("1100 -> 1010", 0),
            "prompt_to_no_mention": edges.get("1010 -> 0000", 0),
            "persistent_prompt": edges.get("1010 -> 1010", 0),
        }
    return out


def train(run):
    root = run.path
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a GPU supporting BF16")
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    inputs = fetch()
    tok, index, prompts, ids, tokens, refs = corpus()
    print("Mining COCO train+restval only, checking the top four retrieved captions")
    training = train_refs(DATA / "dataset_coco.json")
    if {index[i] for i in training} != set(ids) or any(
        training.keys() & r.keys() for r in refs.values()
    ):
        raise RuntimeError("Invalid split for crossed pairs")
    pool, report = mine(
        training, json.loads((DATA / "retrieval.json").read_bytes()), index, tok
    )
    del training
    gc.collect()
    if report["pairs_sha256"] != POOL_SHA or report["captions"] != len(ids):
        raise ValueError("Mined pairs or tokenizer differ from the audited COCO data")
    print(
        "Train pairs",
        len(pool),
        "unique images",
        report["images"],
        "frames",
        report["frames"],
    )
    model, encoder = weights(BASE, "cuda")
    del encoder
    bridge = bridge_only(model)
    count = sum(p.numel() for p in model.trainable().values())
    if (
        count != 7_094_016
        or len(bridge) != 12
        or any(".crossattention." not in k for k in model.trainable())
    ):
        raise ValueError("Expected exactly twelve trainable SmallCap cross-attentions")
    steps = math.ceil(len(ids) / BS)
    config = {
        "sha": SHA,
        "inputs": inputs,
        "initialization": "Yova/SmallCap7M released bridge",
        "stages": 1,
        "trainable": count,
        "added_parameters": 0,
        "teacher": None,
        "batch": BS,
        "epochs": EPOCHS,
        "lr": LR,
        "steps": steps,
        "seed": SEED,
        "optimizer": "AdamW, 5% warmup cosine",
        "precision": "BF16 train, FP16 beam",
        "retrieval": 4,
        "beams": 3,
        "selection": "best trained validation CIDEr",
        "train_images": len(set(ids)),
        "captions": len(ids),
        "pool_sha256": POOL_SHA,
        "pairs_per_step": PAIRS,
        "pairs_per_epoch": PAIRS * steps,
        "candidates": len(pool),
        "losses": {"ce": 1.0, "crossed": AUX},
    }
    path = root / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        raise ValueError("Use the original code, data and settings for resume")
    write(path, config)
    write(root / "mining.json", report)
    (root / "dependencies.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    print(
        f"Fine-tune {count} parameters on {torch.cuda.get_device_name()}, {EPOCHS} epochs, "
        f"{steps} steps/epoch, batch {BS} + {PAIRS} pairs x 4, LR {LR}, crossed weight {AUX}"
    )
    log_copy(run)
    run.metadata()
    visual = load_visual(index, "cuda")

    def forward(rows, pairs):
        return losses(model, bridge, tok, prompts, ids, tokens, visual, rows, pairs)

    def decode(pairs):
        return generate(model, None, tok, visual, None, prompts, pairs)

    def evaluate(label, split):
        def make():
            keys = sorted(refs[split])
            texts = decode([(index[k], index[k]) for k in keys])
            return [
                {"image_name": str(k), "prediction": text, "captions": refs[split][k]}
                for k, text in zip(keys, texts, strict=True)
            ]

        return score_once(root, label, split == "test", make)

    state = fit(run, bridge, len(ids), pool, forward, evaluate)
    bridge.load_state_dict(
        torch.load(root / state["best"][0], map_location="cpu", weights_only=True)
    )
    bridge.eval()
    print(
        "Selected validation epoch", state["best_epoch"], "CIDEr", state["best_cider"]
    )
    label = "crossed-test"
    test = evaluate(label, "test")
    log_copy(run)
    run.metadata()
    probe = swaps(root, index, decode, state["best_label"])
    previous = compare_prior(root, test, label)
    changes = compare_swaps(probe, previous)
    if "both_follow_prompt" in previous:
        print(
            "Where both previous models followed retrieval",
            previous["both_follow_prompt"],
        )
    summary = {
        "sha": SHA,
        "best_epoch": state["best_epoch"],
        "best_validation": state["best_cider"],
        "test": test,
        "validation_swaps": probe,
        "swap_changes": changes,
        "previous": previous,
    }
    print("Test", test, "deltas vs saved scores", previous.get("delta"))
    print(
        "Validation swaps",
        probe["pairs"],
        "image",
        probe["follows_image"],
        "prompt",
        probe["follows_prompt"],
        "changes",
        changes,
    )
    write(root / "comparison.json", summary)
    log_copy(run)
    run.metadata()
    write(root / "COMPLETE.json", summary)
    run.metadata()
    print("Verified crossed results", run.remote)


if __name__ == "__main__":
    if sys.argv[1:] != [NAME]:
        raise SystemExit("Use bash tools/molab.sh all coco " + NAME)
    run = Run(NAME)
    if run.completed:
        run.metadata()
        print(
            "Already completed", run.remote, (run.path / "comparison.json").read_text()
        )
    else:
        train(run)
