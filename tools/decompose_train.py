"""Train the decomposer alone or jointly fine-tune the released SmallCap bridge."""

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
from storage import DATA, REMOTE, SHA, Run, digest, rc, write
from transformers import get_cosine_schedule_with_warmup

NAME = "decompose-7m-01"
FT_NAME = "decompose-ft-7m-01"
EXT_NAME = "decompose-ft-7m-02"
SOURCE_SHA = "252e3b59ea6a54f81e72dece2c7bc5c1e019ea75"
EXTRA_EPOCHS, EXT_LR, EXT_BRIDGE_LR = 3, 1e-5, 1e-6
SEED, EPOCHS, BS, LR = 42, 4, 192, 1e-4
FT_EPOCHS, BRIDGE_LR = 6, 1e-5


class FineTune(torch.nn.Module):
    """Only references to the trainable modules. The decoder owns these same bridges."""

    def __init__(self, model, head):
        super().__init__()
        model.eval().requires_grad_(False)
        self.decomposer = head
        self.bridge = torch.nn.ModuleList(
            block.crossattention for block in model.transformer.h
        ).requires_grad_(True)


def optimizer(parts, steps, *, extend=False):
    head = parts.decomposer if isinstance(parts, FineTune) else parts
    groups = [
        {
            "name": "decomposer",
            "params": head.parameters(),
            "lr": EXT_LR if extend else LR,
        }
    ]
    if isinstance(parts, FineTune):
        groups.append(
            {
                "name": "bridge",
                "params": parts.bridge.parameters(),
                "lr": EXT_BRIDGE_LR if extend else BRIDGE_LR,
            }
        )
    opt = torch.optim.AdamW(
        groups,
        weight_decay=0.01,
        fused=next(head.parameters()).is_cuda,
    )
    # Start both groups above zero even on the first optimizer update.
    warmup = int(0.05 * steps)

    def ratio(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    if isinstance(parts, FineTune):
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, ratio)
    return opt, get_cosine_schedule_with_warmup(opt, warmup, steps)


def save_state(root, epoch, previous, parts, opt, schedule, evaluate, averages, *, ema=None):
    cpu = {k: v.detach().cpu().clone() for k, v in parts.state_dict().items()}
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
            **({"ema": ema.state_dict()} if ema is not None else {}),
            "optimizer": opt.state_dict(),
            "schedule": schedule.state_dict(),
            "epoch": epoch,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state()
            if next(parts.parameters()).is_cuda
            else None,
        },
    )
    return state


def restore(saved, state, parts, opt, schedule, *, restart=False):
    if saved["epoch"] != state["epoch"]:
        raise ValueError("Wrong checkpoint epoch")
    parts.load_state_dict(saved["weights"])
    if [g["name"] for g in saved["optimizer"]["param_groups"]] != [
        g["name"] for g in opt.param_groups
    ]:
        raise ValueError("Wrong AdamW parameter groups")
    opt.load_state_dict(saved["optimizer"])
    if restart:
        # Keep Adam moments and update counts, but not the expired cosine's zero LRs.
        for group, base, first in zip(
            opt.param_groups, schedule.base_lrs, schedule.get_last_lr(), strict=True
        ):
            group.update(initial_lr=base, lr=first)
    else:
        schedule.load_state_dict(saved["schedule"])
    torch.set_rng_state(saved["cpu"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"])


def source_metadata(root, config):
    """Keep the parent read-only. Nested metadata never becomes a child epoch marker."""
    folder = root / "source"
    folder.mkdir(exist_ok=True)
    files = ("config.json", "epoch-06.json", "COMPLETE.json")
    if not all((folder / name).is_file() for name in files):
        filters = [arg for name in files for arg in ("--include", "/" + name)]
        rc("copy", REMOTE + "runs/coco/" + FT_NAME, folder, "--checksum", *filters)
    parent, epoch, report = [json.loads((folder / name).read_bytes()) for name in files]
    if (
        parent != dict(config, sha=SOURCE_SHA)
        or epoch["sha"] != SOURCE_SHA
        or report["sha"] != SOURCE_SHA
    ):
        raise ValueError("Unexpected parent code, inputs or training settings")
    if (
        epoch["epoch"] != FT_EPOCHS
        or epoch["best_epoch"] != FT_EPOCHS
        or report["best_epoch"] != FT_EPOCHS
        or epoch["latest"][0] != "resume-06.pt"
        or epoch["best_cider"] != report["best_validation"]
        or not math.isfinite(epoch["best_cider"])
    ):
        raise ValueError("Expected the validated epoch-6 joint checkpoint")
    return epoch, report


def start_extension(root, source, parts, opt, schedule, steps):
    name, expected = source["latest"]
    path = root.parent / FT_NAME / name
    if not path.is_file() or digest(path) != expected:
        path = root / "source" / name
        if not path.is_file() or digest(path) != expected:
            rc(
                "copyto",
                REMOTE + "runs/coco/" + FT_NAME + "/" + name,
                path,
                "--checksum",
            )
        if digest(path) != expected:
            raise RuntimeError("Parent checkpoint checksum mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["schedule"]["last_epoch"] != FT_EPOCHS * steps
        or saved["schedule"]["_last_lr"] != [0.0, 0.0]
        or not saved["optimizer"]["state"]
        or source["best_label"] != "val-06-" + digest_weights(saved["weights"])[:12]
    ):
        raise ValueError("Wrong source weights, optimizer or schedule")
    restore(saved, source, parts, opt, schedule, restart=True)
    # A child-owned copy lets normal retention operate even when epoch 6 stays best.
    state = {k: source[k] for k in ("epoch", "best_epoch", "best_label", "best_cider")}
    state["best"] = snapshot(root / "best-06.pt", saved["weights"])
    print(
        "Verified source epoch",
        state["epoch"],
        "best validation",
        state["best_cider"],
        "AdamW moments restored, new cosine first LRs",
        schedule.get_last_lr(),
    )
    return state


def fit(run, parts, steps, n, forward, evaluate, *, source=None):
    joint = isinstance(parts, FineTune)
    extend = source is not None
    if extend and not joint:
        raise ValueError("Extension requires both trainable groups")
    epochs = FT_EPOCHS if joint else EPOCHS
    duration = EXTRA_EPOCHS if extend else epochs
    if extend:
        epochs += EXTRA_EPOCHS
    head = parts.decomposer if joint else parts
    state = run.state
    if state.get("epoch", 0) >= epochs:
        return state
    opt, schedule = optimizer(parts, steps * duration, extend=extend)
    if state:
        saved = torch.load(
            run.path / state["latest"][0], map_location="cpu", weights_only=True
        )
        restore(saved, state, parts, opt, schedule)
        del saved
    elif extend:
        state = start_extension(run.path, source, parts, opt, schedule, steps)
    device = next(head.parameters()).device
    parts.train()
    sample = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))[
        :BS
    ].tolist()
    # Bridge dropout consumes RNG. Smoke checks must not shift the resumed sequence.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        loss, metrics = forward(sample)
        loss.backward()
    norms = {}
    for group in opt.param_groups:
        params = group["params"]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if any(p.grad is None for p in params) or norm.item() == 0:
            raise RuntimeError("Disconnected gradient for " + group["name"])
        norms[group["name"]] = norm.item()
    if not torch.isfinite(loss) or head.feedback[-1].weight.grad.norm().item() == 0:
        raise RuntimeError("Missing caption gradient or non-finite loss")
    opt.zero_grad(set_to_none=True)
    print(
        "Smoke OK, caption CE / token BCE / partition cost",
        metrics.tolist(),
        "grad norm",
        norms,
    )
    future = None
    with ThreadPoolExecutor(1) as pool:
        for epoch in range(state.get("epoch", 0) + 1, epochs + 1):
            parts.train()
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
                    parts.parameters(), 1.0, error_if_nonfinite=True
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
                    rates = " ".join(
                        f"{g['name']}={g['lr']:.3g}" for g in opt.param_groups
                    )
                    print(
                        f"Decompose epoch {epoch}/{epochs} step {step}/{steps} loss {total:.4f} "
                        f"CE {ce:.4f} mention {aux:.4f} partition {part:.4f} "
                        f"lr {rates} peak {peak:.1f} GiB "
                        f"elapsed {elapsed:.0f}s train ETA {elapsed * (steps - step) / step:.0f}s"
                    )
            if future:
                future.result()
            parts.eval()
            previous = state
            state = save_state(
                run.path,
                epoch,
                previous,
                parts,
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
            # The initial parent checkpoint was never uploaded to the child run.
            future = pool.submit(
                run.backup, state, previous if "latest" in previous else {}
            )
        if future:
            future.result()
    return state


def finish(run, summary):
    write(run.path / "comparison.json", summary)
    log_copy(run)
    run.metadata()
    write(run.path / "COMPLETE.json", summary)
    run.metadata()
    print("Verified decompose results", run.remote)


def train(run, *, joint, extend=False):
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
    parts = FineTune(model, head) if joint else head
    bridge_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if bridge_count != (7_094_016 if joint else 0):
        raise RuntimeError("Unexpected number of trainable bridge parameters")
    if any(
        p.requires_grad and ".crossattention." not in k
        for k, p in model.named_parameters()
    ):
        raise RuntimeError("A GPT-2 weight was unfrozen")
    steps = math.ceil(len(ids) / BS)
    config = {
        "sha": SHA,
        "initialization": "Yova/SmallCap7M pretrained bridge + zero residual"
        if joint
        else "Yova/SmallCap7M frozen + zero residual",
        "trainable": sum(p.numel() for p in parts.parameters()),
        "stages": 1,
        "bridge_trainable": bridge_count,
        "decomposer_trainable": sum(p.numel() for p in head.parameters()),
        "slots": SLOTS,
        "width": WIDTH,
        "epochs": FT_EPOCHS if joint else EPOCHS,
        "batch": BS,
        "lr": LR,
        "bridge_lr": BRIDGE_LR if joint else None,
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
    source = None
    if extend:
        source, parent_report = source_metadata(root, config)
        config.update(
            initialization="Resume both groups and AdamW from " + FT_NAME,
            source_sha=SOURCE_SHA,
            source_checkpoint=source["latest"],
            source_epoch=FT_EPOCHS,
            epochs=FT_EPOCHS + EXTRA_EPOCHS,
            lr=EXT_LR,
            bridge_lr=EXT_BRIDGE_LR,
            optimizer="Restored AdamW + new 5% warmup cosine for extra epochs",
        )
    path = root / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        raise ValueError("Resume using original code, inputs and config")
    write(path, config)
    (root / "dependencies.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    run.metadata()
    print(
        "Joint fine-tuning" if joint else "Frozen SmallCap, trainable decomposition",
        config["trainable"],
        "on",
        torch.cuda.get_device_name(),
        "steps/epoch",
        steps,
        "batch",
        BS,
        "epochs",
        config["epochs"],
        "peak LR decomposer",
        config["lr"],
        "bridge",
        config["bridge_lr"],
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
    state = fit(run, parts, steps, len(ids), forward, evaluate, source=source)
    if extend and state["best_epoch"] == FT_EPOCHS:
        print(
            "Epoch 6 retained by validation CIDEr. Reusing its saved test and diagnostics."
        )
        finish(
            run,
            dict(
                parent_report,
                sha=SHA,
                source_run=FT_NAME,
                source_sha=SOURCE_SHA,
                reused_test=True,
                last_epoch=state["epoch"],
                validation_gain=0.0,
            ),
        )
        return
    parts.load_state_dict(
        torch.load(root / state["best"][0], map_location="cpu", weights_only=True)
    )
    parts.eval()
    print(
        "Selected validation epoch", state["best_epoch"], "CIDEr", state["best_cider"]
    )
    test_label = "decompose-ft-test" if joint else "decompose-test"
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
    if extend:
        summary.update(
            source_run=FT_NAME,
            source_sha=SOURCE_SHA,
            reused_test=False,
            last_epoch=state["epoch"],
            validation_gain=round(state["best_cider"] - source["best_cider"], 4),
            delta_vs_epoch6={
                k: round(v - parent_report["test"][k], 4) for k, v in test.items()
            },
        )
        print("Test delta vs epoch 6", summary["delta_vs_epoch6"])
    print("Test scores", test, "delta vs saved runs", previous.get("delta"))
    print("Validation swaps", probe)
    finish(run, summary)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in (NAME, FT_NAME, EXT_NAME):
        raise SystemExit("Use bash tools/molab.sh all coco " + FT_NAME)
    name = sys.argv[1]
    run = Run(name)
    if run.completed:
        run.metadata()
        print(
            "Already completed", run.remote, (run.path / "comparison.json").read_text()
        )
    else:
        train(run, joint=name in (FT_NAME, EXT_NAME), extend=name == EXT_NAME)
