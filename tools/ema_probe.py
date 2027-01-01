"""COCO validation token audit. No optimizer and no test examples.

Run from the repository root with positional paths for released model folder,
Karpathy JSON, retrieval JSON, GPT-2 folder, one verified CLIP NPZ and output.
"""

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from probe_model import weights
from storage import write
from transformers import GPT2TokenizerFast


def prompt_text(template, captions):
    return template.replace("||", "\n\n".join(captions) + ".")


def cases(images, allowed):
    rows = []
    for r in images:
        key = r["cocoid"]
        if r["split"] != "val" or key not in allowed:
            continue
        refs = [" ".join(s["tokens"]) for s in r["sentences"]]
        # Leave one entire caption out. Never pick the query for its overlap.
        rng = random.Random(42000 + key)
        rng.shuffle(refs)
        target = refs[0]
        others = list(dict.fromkeys(c for c in refs[1:] if c != target))[:4]
        if len(others) == 4 and target:
            rows.append((key, target, others))
    random.Random(42).shuffle(rows)
    if len(rows) < 2:
        raise ValueError("Need multiple eligible validation images")
    return rows


def encode_views(rows, retrieved, tok):
    template = Path("src/template.txt").read_text().strip() + " "

    def encode(texts):
        return tok(texts, add_special_tokens=False)["input_ids"]

    contexts = encode([prompt_text(template, refs) for _, _, refs in rows])
    base = encode([prompt_text(template, retrieved[str(i)][:4]) for i, _, _ in rows])
    target = [t[:25] for t in encode([c for _, c, _ in rows])]
    return target, base, contexts


def aligned(model, prompts, texts, patches, pad):
    """The last prompt position predicts token zero. Score words only, no EOS."""
    seq = [p + t[:-1] for p, t in zip(prompts, texts, strict=True)]
    n = max(map(len, seq))
    x = torch.tensor([s + [pad] * (n - len(s)) for s in seq], device=patches.device)
    lengths = torch.tensor([len(z) for z in texts], device=x.device)
    start = torch.tensor([len(p) - 1 for p in prompts], device=x.device)
    at = torch.arange(n, device=x.device)[None] - start[:, None]
    with torch.autocast("cuda", enabled=x.is_cuda, dtype=torch.bfloat16):
        hidden = model.transformer(
            x, encoder_hidden_states=patches, use_cache=False
        ).last_hidden_state
        logits = model.lm_head(hidden[(at >= 0) & (at < lengths[:, None])])
    return logits.float()


def compare(stats):
    x = np.array(stats, dtype=np.float64)
    n, correct, tcorrect, fixed, broken, loss, tloss = x.sum(0)
    if not n:
        return {}
    rng = np.random.default_rng(42)
    gains, nll = [], []
    for _ in range(30):
        draws = rng.integers(len(x), size=(100, len(x)))
        denom = x[draws, 0].sum(1).clip(1)
        gains.extend((x[:, 2] - x[:, 1])[draws].sum(1) * 100 / denom)
        nll.extend((x[:, 6] - x[:, 5])[draws].sum(1) / denom)
    return {
        "images": len(x),
        "tokens": int(n),
        "student_top1_pct": 100 * correct / n,
        "teacher_top1_pct": 100 * tcorrect / n,
        "fixes": int(fixed),
        "regressions": int(broken),
        "top1_delta_pp": 100 * (tcorrect - correct) / n,
        "top1_ci95_pp": np.percentile(gains, [2.5, 97.5]).tolist(),
        "student_nll": loss / n,
        "teacher_nll": tloss / n,
        "nll_delta": (tloss - loss) / n,
        "nll_ci95": np.percentile(nll, [2.5, 97.5]).tolist(),
    }


@torch.no_grad()
def audit(student, teacher, rows, encoded, visual, indices, pad, bs=8, placebo=True):
    """Matched model inputs. 'student' and 'teacher' may be identical at step 0."""
    queries, base, contexts = encoded
    student.eval()
    teacher.eval()
    stats = {"other_references": []}
    if teacher is not student:
        # Keep the teacher's input and the teacher's weights distinct in reporting.
        stats.update(
            ema_same_retrieval=[],
            student_other_references=[],
            ema_vs_student_same_references=[],
        )
    if placebo:
        stats["wrong_image_references"] = []
    for i in range(0, len(rows), bs):
        ids = indices[i : i + bs]
        f = visual[ids]
        texts = queries[i : i + bs]
        gold = torch.tensor([y for t in texts for y in t], device=f.device)

        def step(net, prompts, texts=texts, f=f, gold=gold):
            z = aligned(net, prompts, texts, f, pad)
            ok = z.argmax(-1) == gold
            nll = torch.nn.functional.cross_entropy(z, gold, reduction="none")
            return ok, nll

        ok, nll = step(student, base[i : i + bs])

        def add(name, result, ref=(ok, nll), texts=texts):
            win, loss = result
            hit, score = ref
            values = torch.stack(
                [
                    torch.ones_like(score),
                    hit,
                    win,
                    (~hit) & win,
                    hit & (~win),
                    score,
                    loss,
                ],
                1,
            ).cpu()
            stats[name].extend(
                v.sum(0).tolist() for v in values.split([len(t) for t in texts])
            )

        taught = step(teacher, contexts[i : i + bs])
        add("other_references", taught)
        if teacher is not student:
            add("ema_same_retrieval", step(teacher, base[i : i + bs]))
            hinted = step(student, contexts[i : i + bs])
            add("student_other_references", hinted)
            add("ema_vs_student_same_references", taught, hinted)
        if placebo:
            p = [contexts[(k + 1) % len(rows)] for k in range(i, i + len(ids))]
            add("wrong_image_references", step(teacher, p))
        if i == 0 or (i + len(ids)) % 128 == 0 or i + len(ids) == len(rows):
            print("Teacher audit", i + len(ids), "/", len(rows), flush=True)
    return {k: compare(v) for k, v in stats.items()}


def main(model_dir, annotations, retrieval, gpt, shard, out):
    def verify(path, h):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != h:
                raise ValueError(path.name)

    for file, items in [
        ("inputs.json", [annotations, retrieval, gpt / "tokenizer.json"]),
        (
            "probe_inputs.json",
            [model_dir / "config.json", model_dir / "pytorch_model.bin"],
        ),
    ]:
        keys = json.loads((Path(__file__).parent / file).read_bytes())
        for f in items:
            verify(f, keys[("gpt2/" if f.parent == gpt else "") + f.name])
    sha = json.loads((shard.parent / "verified.json").read_bytes())[shard.name]
    verify(shard, sha)
    with np.load(shard) as data:
        ids = {int(k): i for i, k in enumerate(data["ids"])}
        rows = cases(json.loads(annotations.read_bytes())["images"], ids)
        f = torch.from_numpy(data["features"][[ids[k] for k, _, _ in rows]]).float()
    tok = GPT2TokenizerFast.from_pretrained(gpt, local_files_only=True)
    tok.eos_token, tok.pad_token = ".", "!"
    encoded = encode_views(rows, json.loads(retrieval.read_bytes()), tok)
    model, vision = weights(model_dir, "cpu")
    del vision
    report = audit(
        model, model, rows, encoded, f, list(range(len(rows))), tok.pad_token_id
    )
    report.update(
        shard=shard.name,
        sha256=sha,
        torch=str(torch.__version__),
        split="val",
        same_weights=True,
    )
    write(out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
