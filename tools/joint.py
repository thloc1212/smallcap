"""Single-stage COCO training of randomly initialized bridge and contrast parameters."""

import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from captions import batch, corpus
from contrast import Contrast
from contrast_data import LIMIT, K, neighbors
from contrast_train import (
    challenge,
    check_visual,
    compare_cider,
    digest_weights,
    fetch,
    generate,
    log_copy,
    score_once,
    snapshot,
)
from contrast_votes import consensus, vote_index
from model import Captioner
from patches import load_visual
from storage import DATA, REMOTE, SHA, Run, rc, write
from torch.nn import functional as F

NAME = "joint-7m-01"
BS, EPOCHS, SEED = 128, 10, 42
LR, HEAD_LR = 1e-4, 3e-4


def initialize(path, device):
    model = (
        Captioner.from_pretrained(
            path, local_files_only=True, attn_implementation="sdpa"
        )
        .attach()
        .to(device)
    )
    head = Contrast().to(device)
    if (
        sum(p.numel() for p in model.trainable().values()) != 7094016
        or sum(p.numel() for p in head.parameters()) != 368640
    ):
        raise ValueError("Unexpected joint architecture")
    return model, head


def params(model, head):
    return {**model.trainable(), **{"head." + k: p for k, p in head.named_parameters()}}


@torch.no_grad()
def restore(model, head, saved):
    live = params(model, head)
    if live.keys() != saved.keys():
        raise ValueError("Invalid joint checkpoint")
    for k, p in live.items():
        if p.shape != saved[k].shape:
            raise ValueError("Wrong shape " + k)
        p.copy_(saved[k])


def full_ce(logits, y, values, delta, target):
    # Equivalent to applying replace_top before CE. Outside top K the full CE still trains the bridge.
    original = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
    pos = target.clamp_min(0).unsqueeze(-1)
    correction = values.float().log_softmax(-1) - (values.float() + delta).log_softmax(
        -1
    )
    return original + (correction.gather(-1, pos).squeeze(-1) * (target >= 0)).sum() / (
        y != -100
    ).sum().clamp_min(1)


def joint_loss(model, head, tok, prompts, ids, tokens, visual, spans, votes, rows):
    im = torch.tensor([ids[r] for r in rows], device=visual.device)
    x, labels, feats = batch(rows, tok, prompts, ids, tokens, visual)
    start = torch.tensor([len(prompts[ids[r]]) - 1 for r in rows], device=x.device)
    n = max(min(len(tokens[r]), LIMIT - 1) + 1 for r in rows)
    at = start[:, None] + torch.arange(n, device=x.device)
    y = labels.gather(1, at.clamp_max(x.shape[1] - 1)).masked_fill(
        at >= x.shape[1], -100
    )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=visual.is_cuda):
        h = model.transformer(
            x, encoder_hidden_states=feats, use_cache=False
        ).last_hidden_state
        h = h.gather(
            1, at.clamp_max(x.shape[1] - 1)[:, :, None].expand(-1, -1, h.size(-1))
        )
        logits = model.lm_head(h)
        values, candidates = logits.topk(K, dim=-1)
        matches = candidates == y[:, :, None]
        target = matches.long().argmax(-1).masked_fill(~matches.any(-1), -100)
        strong = consensus(candidates, im, target, votes) & (im != im.roll(1))[:, None]
        emb = model.get_input_embeddings().weight
        delta = head(feats, spans[im], emb, h, candidates)
        other = head(feats.roll(1, 0), spans[im], emb, h, candidates)
        ce = full_ce(logits, y, values, delta, target)
    pos = target.clamp_min(0)

    def margin(d):
        return (
            d.gather(-1, pos.unsqueeze(-1))
            - d.gather(-1, (pos == 0).long().unsqueeze(-1))
        ).squeeze(-1)

    factual = margin(delta)
    pair = F.softplus(margin(other) - factual) + 0.5 * F.softplus(-factual)
    reg = (delta.square().mean(-1) * (target >= 0)).sum() / (
        target >= 0
    ).sum().clamp_min(1)
    loss = ce + 0.03 * reg + 0.2 * (pair * strong).sum() / strong.sum().clamp_min(1)
    return loss, torch.stack(
        [(y != -100).sum(), (target >= 0).sum(), strong.sum()]
    ).detach()


def optimizer(model, head, total):
    opt = torch.optim.AdamW(
        [
            dict(params=list(model.trainable().values()), lr=LR, weight_decay=0.0),
            dict(params=list(head.parameters()), lr=HEAD_LR, weight_decay=0.01),
        ],
        fused=next(head.parameters()).is_cuda,
    )
    warm = max(1, int(total * 0.05))

    def ratio(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, ratio)


def train(run):
    root = run.path
    inputs = fetch(joint=True)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a BF16-capable GPU")
    tok, index, prompts, ids, tokens, refs = corpus()
    if set(ids) & {index[k] for split in refs.values() for k in split}:
        raise ValueError("Split overlap")
    raw = json.loads((DATA / "retrieval.json").read_bytes())
    spans = neighbors(tok, [raw[str(k)][:4] for k in index], "cuda")
    del raw
    model, head = initialize(DATA / "gpt2", "cuda")
    live = params(model, head)
    steps = math.ceil(len(ids) / BS)
    config = dict(
        sha=SHA,
        initialization="GPT-2 Base + new bridge and contrast",
        trainable=sum(p.numel() for p in live.values()),
        epochs=EPOCHS,
        batch=BS,
        lr=LR,
        head_lr=HEAD_LR,
        steps=steps,
        seed=SEED,
        inputs=inputs,
        precision="BF16 train, FP16 beam",
        schedule="AdamW 5% warmup cosine",
        selection="val CIDEr",
        train_images=len(set(ids)),
        captions=len(ids),
        top_k=K,
        beams=3,
    )
    if (root / "config.json").exists() and json.loads(
        (root / "config.json").read_bytes()
    ) != config:
        raise ValueError("Resume settings changed")
    write(root / "config.json", config)
    (root / "dependencies.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    run.metadata()
    print(
        "Joint trainable:",
        config["trainable"],
        "steps",
        steps,
        "on",
        torch.cuda.get_device_name(),
    )
    visual = load_visual(index, "cuda")

    def decode(which, pairs):
        return generate(model, which, tok, visual, spans, prompts, pairs)

    def evaluate(which, label, split):
        def make():
            keys = sorted(refs[split])
            outputs = decode(which, [(index[k], index[k]) for k in keys])
            return [
                dict(image_name=str(k), prediction=t, captions=refs[split][k])
                for k, t in zip(keys, outputs, strict=True)
            ]

        return score_once(root, label, split == "test", make)

    state = run.state
    opt, sch = optimizer(model, head, steps * EPOCHS)
    if state:
        saved = torch.load(
            root / state["latest"][0], map_location="cpu", weights_only=True
        )
        restore(model, head, saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        sch.load_state_dict(saved["schedule"])
        torch.cuda.set_rng_state(saved["cuda"])
        torch.set_rng_state(saved["cpu"])
        del saved
    if state.get("epoch", 0) < EPOCHS:
        votes = vote_index(ids, tokens, tok.eos_token_id, "cuda")

        def forward(rows):
            return joint_loss(
                model, head, tok, prompts, ids, tokens, visual, spans, votes, rows
            )

        model.train()
        head.train()
        rng = torch.cuda.get_rng_state()
        check, meta = forward(list(range(0, BS * 5, 5)))
        check.backward()
        for key, group in [
            ("bridge", model.trainable().values()),
            ("contrast", head.parameters()),
        ]:
            norm = torch.nn.utils.clip_grad_norm_(
                list(group), 1.0, error_if_nonfinite=True
            )
            if norm.item() == 0 or not torch.isfinite(check):
                raise RuntimeError("Disconnected joint loss: " + key)
            print("Smoke gradient", key, norm.item())
        opt.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(rng)
        print("Joint smoke passed", check.item(), meta.tolist())
        future = None
        with ThreadPoolExecutor(1) as pool:
            for epoch in range(state.get("epoch", 0) + 1, EPOCHS + 1):
                model.train()
                head.train()
                order = torch.randperm(
                    len(ids), generator=torch.Generator().manual_seed(SEED + epoch)
                ).tolist()
                total = 0.0
                stats = torch.zeros(3, dtype=torch.long, device="cuda")
                start = time.monotonic()
                for step, pos in enumerate(range(0, len(ids), BS), 1):
                    if future and future.done():
                        future.result()
                        future = None
                    opt.zero_grad(set_to_none=True)
                    loss, counts = forward(order[pos : pos + BS])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(live.values()), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    sch.step()
                    stats += counts
                    total += loss.item()
                    if step == 1 or step % 100 == 0 or step == steps:
                        print(
                            f"Joint epoch {epoch}/{EPOCHS} step {step}/{steps} loss {total / step:.4f} "
                            f"coverage {float(stats[1] / stats[0]):.3f} pairs {int(stats[2])} "
                            f"lr {sch.get_last_lr()} elapsed {time.monotonic() - start:.0f}s"
                        )
                if future:
                    future.result()
                    future = None
                cpu = {k: p.detach().cpu() for k, p in live.items()}
                label = f"val-{epoch:02}-" + digest_weights(cpu)[:12]
                scores = evaluate(head, label, "val")
                previous = state
                state = dict(
                    previous,
                    sha=SHA,
                    epoch=epoch,
                    loss=total / steps,
                    validation=scores,
                    mining=dict(
                        zip(
                            ("positions", "covered", "pairs"),
                            stats.tolist(),
                            strict=True,
                        )
                    ),
                )
                if scores["CIDEr"] > previous.get("best_cider", -1):
                    state.update(
                        best=snapshot(root / f"best-{epoch:02}.pt", cpu),
                        best_cider=scores["CIDEr"],
                        best_epoch=epoch,
                        best_label=label,
                    )
                state["latest"] = snapshot(
                    root / f"resume-{epoch:02}.pt",
                    dict(
                        weights=cpu,
                        optimizer=opt.state_dict(),
                        schedule=sch.state_dict(),
                        cuda=torch.cuda.get_rng_state(),
                        cpu=torch.get_rng_state(),
                    ),
                )
                print(
                    "Best joint validation CIDEr",
                    state["best_cider"],
                    "epoch",
                    state["best_epoch"],
                )
                log_copy(run)
                future = pool.submit(run.backup, state, previous)
            if future:
                future.result()
    restore(
        model,
        head,
        torch.load(root / state["best"][0], map_location="cpu", weights_only=True),
    )
    model.eval()
    head.eval()
    test = evaluate(head, "joint-test", "test")
    log_copy(run)
    run.metadata()
    # Validation ablation compares this exact jointly trained bridge with the head switched off.
    off = evaluate(None, "baseline-val", "val")
    shutil.copyfile(
        root / (state["best_label"] + "-predictions.json"),
        root / "contrast-val-predictions.json",
    )
    swaps = challenge(root, index, decode, head)
    path = root / "val-token-control.json"
    control = (
        json.loads(path.read_bytes())
        if path.exists()
        else check_visual(
            root, model, head, tok, visual, spans, index, prompts, refs["val"]
        )
    )
    # Read only results of the earlier run after model selection and testing.
    prior_dir = REMOTE + "runs/coco/contrast-7m-01/"
    for fname in [
        "comparison.json",
        "baseline-test-cider.json",
        "contrast-test-cider.json",
    ]:
        rc("copyto", prior_dir + fname, root / ("prior-" + fname), "--checksum")
    prior = json.loads((root / "prior-comparison.json").read_bytes())
    summary = dict(
        sha=SHA,
        best_epoch=state["best_epoch"],
        best_validation=state["best_cider"],
        test=test,
        previous=prior,
        delta_vs_previous={
            name: {k: round(test[k] - v, 4) for k, v in scores.items()}
            for name, scores in prior["test"].items()
        },
        validation_head_off=off,
        paired_val_head_on_minus_off=compare_cider(
            root, "baseline-val", state["best_label"]
        ),
        paired_test={
            key: compare_cider(root, "prior-" + key + "-test", "joint-test")
            for key in ("baseline", "contrast")
        },
        validation_swaps=swaps,
        token_control=control,
    )
    print(json.dumps(summary, indent=2))
    write(root / "comparison.json", summary)
    log_copy(run)
    run.metadata()
    write(root / "COMPLETE.json", summary)
    run.metadata()
    print("Verified joint results", run.remote)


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
