"""Held-out ablation with fixed teacher prefixes. This does not select the checkpoint."""

import torch
from contrast_data import teacher
from storage import write


@torch.inference_mode()
def check_visual(root, model, head, tok, visual, spans, index, prompts, refs):
    head.eval()
    keys = sorted(refs)
    ids = [index[k] for k in keys]
    tokens = tok([refs[k][0].strip().lower() for k in keys], add_special_tokens=False)[
        "input_ids"
    ]
    emb = model.get_input_embeddings().weight
    total = {
        k: torch.zeros(6, dtype=torch.float64, device=visual.device)
        for k in ["original", "real", "shuffled"]
    }
    all_steps = 0
    sample = []
    for j in range(0, len(keys), 32):
        pos = list(range(j, min(j + 32, len(keys))))
        cache = teacher(model, tok, prompts, ids, tokens, visual, pos)
        im = ids[j : j + len(pos)]
        other = [ids[(n + len(ids) // 2) % len(ids)] for n in pos]

        # The same hidden state, retrieval and proposals reach all three arms.
        def run(features, details=False, im=im, cache=cache):
            with torch.autocast("cuda", enabled=visual.is_cuda, dtype=torch.bfloat16):
                return head(
                    visual[features], spans[im], emb, cache["h"], cache["ids"], details
                )

        delta, attn, hits = run(im, True)
        target = cache["target"].long()
        ok = target >= 0
        all_steps += int(cache["length"].long().sum())
        for k, adjust in [("original", 0), ("real", delta), ("shuffled", run(other))]:
            score = cache["values"].float() + adjust
            pred = score.argmax(-1)
            nll = (
                -score.log_softmax(-1)
                .gather(2, target.clamp_min(0).unsqueeze(2))
                .squeeze(2)
            )
            total[k] += torch.stack(
                [
                    ok.sum(),
                    (pred == target).sum(),
                    ((target > 0) & (pred == target)).sum(),
                    ((target == 0) & (pred != 0)).sum(),
                    (nll * ok).sum(),
                    ((pred != 0) & ok).sum(),
                ]
            )
        changes = (delta + cache["values"].float()).argmax(-1)
        if len(sample) < 200:
            for n, t in ((changes > 0) & ok).nonzero().tolist()[: 200 - len(sample)]:
                top = int(changes[n, t])
                cand = cache["ids"][n, t]
                sample.append(
                    dict(
                        image_id=keys[j + n],
                        prefix=tok.decode(tokens[j + n][:t]),
                        reference=tok.decode([int(cand[target[n, t]])]),
                        original=tok.decode([int(cand[0])]),
                        alternative=tok.decode([int(cand[top])]),
                        original_retrieved=bool(hits[n, t, 0]),
                        alternative_retrieved=bool(hits[n, t, top]),
                        delta=round(float(delta[n, t, top]), 5),
                        attention7x7=attn[n, t, top - 1]
                        .float()
                        .view(7, 7)
                        .cpu()
                        .tolist(),
                    )
                )
    report = {"images": len(keys), "positions": all_steps}
    for k, v in total.items():
        covered, hit, gain, lost, nll, changed = v.tolist()
        report[k] = dict(
            covered=int(covered),
            correct=int(hit),
            fixed=int(gain),
            broken=int(lost),
            changed=int(changed),
            conditional_nll=round(nll / max(1, covered), 6),
        )
    write(root / "val-changes.json", sample)
    write(root / "val-token-control.json", report)
    print("Validation token control", report)
    return report
