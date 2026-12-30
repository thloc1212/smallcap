"""One-stage COCO training. Only the visual token decomposer is trainable."""

import gc
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from captions import corpus
from contrast_train import BASE, digest_weights, fetch, log_copy, score_once, snapshot
from decompose import SLOTS, WIDTH, Decomposer, decode, losses
from decompose_data import supervision
from decompose_eval import compare_prior, inspect_slots, partition_control, swaps
from patches import load_visual
from probe_model import weights
from storage import DATA, SHA, Run, write
from transformers import get_cosine_schedule_with_warmup

NAME = "decompose-7m-01"
SEED, EPOCHS, BS, LR = 42, 4, 192, 1e-4


def optimizer(head, steps):
    opt = torch.optim.AdamW(
        head.parameters(),
        lr=LR,
        weight_decay=0.01,
        fused=next(head.parameters()).is_cuda,
    )
    return opt, get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)


def save_state(root, epoch, previous, head, opt, schedule, evaluate, averages):
    cpu = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    label = f"val-{epoch:02}-" + digest_weights(cpu)[:12]
    scores = evaluate(label, "val")
    if not math.isfinite(scores["CIDEr"]):
        raise ValueError("Non-finite validation CIDEr")
    state = dict(previous, sha=SHA, epoch=epoch, validation=scores, loss=averages)
    if scores["CIDEr"] > previous.get("best_cider", -math.inf):
        state.update(
            best=snapshot(root / f"best-{epoch:02}.pt", cpu),
            best_epoch=epoch,
            best_label=label,
            best_cider=scores["CIDEr"],
        )
    state["latest"] = snapshot(
        root / f"resume-{epoch:02}.pt",
        {
            "weights": cpu,
            "optimizer": opt.state_dict(),
            "schedule": schedule.state_dict(),
            "epoch": epoch,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state()
            if next(head.parameters()).is_cuda
            else None,
        },
    )
    return state


def resume(root, state, head, opt, schedule):
    saved = torch.load(root / state["latest"][0], map_location="cpu", weights_only=True)
    if saved["epoch"] != state["epoch"]:
        raise ValueError("Wrong checkpoint epoch")
    head.load_state_dict(saved["weights"])
    opt.load_state_dict(saved["optimizer"])
    schedule.load_state_dict(saved["schedule"])
    torch.set_rng_state(saved["cpu"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"])


def fit(run, head, steps, n, forward, evaluate):
    state = run.state
    if state.get("epoch", 0) >= EPOCHS:
        return state
    opt, schedule = optimizer(head, steps * EPOCHS)
    if state:
        resume(run.path, state, head, opt, schedule)
    device = next(head.parameters()).device
    head.train()
    sample = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))[
        :BS
    ].tolist()
    loss, metrics = forward(sample)
    loss.backward()
    grads = [p.grad for p in head.parameters()]
    grad = torch.nn.utils.clip_grad_norm_(
        head.parameters(), 1.0, error_if_nonfinite=True
    )
    if (
        any(g is None for g in grads)
        or grad.item() == 0
        or not torch.isfinite(loss)
        or head.feedback[-1].weight.grad.norm().item() == 0
    ):
        raise RuntimeError("Disconnected or non-finite decomposer")
    opt.zero_grad(set_to_none=True)
    print(
        "Smoke OK, caption CE / token BCE / partition cost",
        metrics.tolist(),
        "grad norm",
        grad.item(),
    )
    future = None
    with ThreadPoolExecutor(1) as pool:
        for epoch in range(state.get("epoch", 0) + 1, EPOCHS + 1):
            head.train()
            order = torch.randperm(
                n, generator=torch.Generator().manual_seed(SEED + epoch)
            ).tolist()
            start = time.monotonic()
            totals = torch.zeros(4, device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for step, i in enumerate(range(0, n, BS), 1):
                if future and future.done():
                    future.result()
                    future = None
                opt.zero_grad(set_to_none=True)
                loss, detail = forward(order[i : i + BS])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                schedule.step()
                totals += torch.cat((loss.detach()[None], detail))
                if step == 1 or step % 100 == 0 or step == steps:
                    total, ce, aux, part = (totals / step).tolist()
                    elapsed = time.monotonic() - start
                    peak = (
                        torch.cuda.max_memory_allocated() / 2**30
                        if device.type == "cuda"
                        else 0
                    )
                    print(
                        f"Decompose epoch {epoch}/{EPOCHS} step {step}/{steps} loss {total:.4f} "
                        f"CE {ce:.4f} mention {aux:.4f} partition {part:.4f} "
                        f"lr {schedule.get_last_lr()[0]:.3g} peak {peak:.1f} GiB "
                        f"elapsed {elapsed:.0f}s train ETA {elapsed * (steps - step) / step:.0f}s"
                    )
            if future:
                future.result()
            head.eval()
            previous = state
            state = save_state(
                run.path,
                epoch,
                previous,
                head,
                opt,
                schedule,
                evaluate,
                {"total": total, "ce": ce, "mention": aux, "partition": part},
            )
            print(
                "Best validation CIDEr",
                state["best_cider"],
                "epoch",
                state["best_epoch"],
            )
            log_copy(run)
            future = pool.submit(run.backup, state, previous)
        if future:
            future.result()
    return state


def train(run):
    root = run.path
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select RTX PRO 6000 with native BF16")
    inputs = fetch()
    tok, index, prompts, ids, tokens, refs = corpus()
    model, encoder = weights(BASE, "cuda")
    del encoder
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Expected frozen SmallCap")
    head = Decomposer().cuda()
    steps = math.ceil(len(ids) / BS)
    config = {
        "sha": SHA,
        "initialization": "Yova/SmallCap7M frozen + zero residual",
        "trainable": sum(p.numel() for p in head.parameters()),
        "slots": SLOTS,
        "width": WIDTH,
        "epochs": EPOCHS,
        "batch": BS,
        "lr": LR,
        "seed": SEED,
        "steps": steps,
        "beams": 3,
        "retrieval": 4,
        "losses": {"ce": 1.0, "reference_mention": 0.15, "partition": 0.01},
        "optimizer": "AdamW + 5% warmup cosine",
        "precision": "BF16 adapter/train, FP16 beam",
        "selection": "validation CIDEr",
        "train_images": len(set(ids)),
        "captions": len(ids),
        "inputs": inputs,
    }
    path = root / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        raise ValueError("Resume using original code, inputs and config")
    write(path, config)
    (root / "dependencies.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    run.metadata()
    print(
        "Frozen SmallCap, trainable decomposition",
        config["trainable"],
        "on",
        torch.cuda.get_device_name(),
        "steps/epoch",
        steps,
        "batch",
        BS,
    )
    raw = json.loads((DATA / "retrieval.json").read_bytes())
    table = supervision(
        tok, index, [raw[str(k)][:4] for k in index], ids, tokens, refs, "cuda"
    )
    del raw
    gc.collect()
    visual = load_visual(index, "cuda")

    def forward(rows):
        return losses(model, head, table, rows, tok, prompts, ids, tokens, visual)

    def generate(pairs):
        return decode(model, head, tok, table, prompts, visual, pairs)

    def evaluate(label, split):
        def make():
            keys = sorted(refs[split])
            outputs = generate([(index[k], index[k]) for k in keys])
            return [
                {"image_name": str(k), "prediction": t, "captions": refs[split][k]}
                for k, t in zip(keys, outputs, strict=True)
            ]

        return score_once(root, label, split == "test", make)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        sample = ids[::5][:8]
        memory, _, _ = head(
            visual[sample], table.keys[sample], model.get_input_embeddings().weight
        )
        if not torch.equal(visual[sample].float(), memory):
            raise RuntimeError("Zero-initialized adapter changed visual memory")
    state = fit(run, head, steps, len(ids), forward, evaluate)
    head.load_state_dict(
        torch.load(root / state["best"][0], map_location="cpu", weights_only=True)
    )
    head.eval()
    print(
        "Selected validation epoch", state["best_epoch"], "CIDEr", state["best_cider"]
    )
    test_label = "decompose-test"
    test = evaluate(test_label, "test")
    log_copy(run)
    run.metadata()
    inspect_slots(root, model, head, tok, table, visual, refs["val"], index)
    control = partition_control(
        root, model, head, tok, table, visual, index, prompts, refs["val"]
    )
    probe = swaps(root, index, generate, state["best_label"])
    previous = compare_prior(root, test, test_label)
    summary = {
        "sha": SHA,
        "best_epoch": state["best_epoch"],
        "best_validation": state["best_cider"],
        "test": test,
        "validation_partition": control,
        "validation_swaps": probe,
        "previous": previous,
    }
    write(root / "comparison.json", summary)
    print("Test scores", test, "delta vs saved runs", previous.get("delta"))
    print("Validation swaps", probe)
    log_copy(run)
    run.metadata()
    write(root / "COMPLETE.json", summary)
    run.metadata()
    print("Verified decompose results", run.remote)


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
