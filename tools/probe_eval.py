"""Generation for beam, matched pixel interventions and prompt exchange."""

import torch
from probe_model import decoded, pixels, prompts, replay, weights


class Study:
    def __init__(self, folder, tokenizer_path, template, device, rows, aliases, rgb):
        self.device = device
        self.model, self.vision = weights(folder, device)
        self.tok, self.prompts = prompts(rows, tokenizer_path, template)
        self.rows, self.aliases, self.rgb = rows, aliases, rgb

    def encode(self, indexes, cells=None):
        x = pixels(self.rgb[indexes], self.device)
        if cells is not None:
            # Occlude before the ViT so even the global CLS token is recomputed.
            grid = torch.zeros(len(x), 49, dtype=torch.bool, device=self.device)
            row, col = [], []
            for j, selection in enumerate(cells):
                for t in selection if isinstance(selection, list) else [selection]:
                    row.append(j)
                    col.append(t)
            grid[row, col] = True
            x = x.masked_fill(
                grid.view(-1, 1, 7, 7)
                .repeat_interleave(32, 2)
                .repeat_interleave(32, 3),
                0,
            )
        return self.vision(x).last_hidden_state

    def baseline(self, indexes):
        feats = self.encode(indexes)
        contexts = [self.prompts[i] for i in indexes]
        outputs = decoded(self.model, self.tok, feats, contexts, 3)
        answers = [out[0][1] for out in outputs]
        weights = replay(self.model, feats, contexts, answers)
        rows = []
        for i, output, a, w in zip(indexes, outputs, answers, weights):
            # One spatial map per token. Average heads and layers, keep CLS separate.
            maps = w[:, : len(a)].mean(0)
            rows.append(
                {
                    "i": i,
                    "id": self.rows[i]["id"],
                    "beams": [o[0] for o in output],
                    "tokens": [self.tok.decode([v]) for v in a],
                    "maps": maps.round(7).tolist(),
                }
            )
        return rows

    def intervention(self, cases):
        indexes = [i for i, _, _, _, _ in cases for _ in range(2)]
        feats = self.encode(indexes, [v for _, _, t, c, _ in cases for v in (t, c)])
        contexts = [self.prompts[i] for i in indexes]
        out = decoded(self.model, self.tok, feats, contexts)
        return [
            {
                "i": i,
                "id": self.rows[i]["id"],
                "target": obj,
                "tile": t,
                "control": c,
                "fraction": round(share, 5),
                "masked": out[2 * n][0][0],
                "placebo": out[2 * n + 1][0][0],
            }
            for n, (i, obj, t, c, share) in enumerate(cases)
        ]

    def swap(self, cases):
        order = [x for i, j, _, _ in cases for x in (i, j)]
        f = self.encode(order)
        # Decode all four cells at the same padding length for the matched pair.
        contexts = [self.prompts[x] for i, j, _, _ in cases for x in (i, j, i, j)]
        out = decoded(self.model, self.tok, f.repeat_interleave(2, 0), contexts)
        return [
            dict(
                i=i,
                j=j,
                id=self.rows[i]["id"],
                other=self.rows[j]["id"],
                target=obj,
                anchor=anchor,
                **{
                    k: out[4 * n + m][0][0]
                    for m, k in enumerate(("AA", "AB", "BA", "BB"))
                },
            )
            for n, (i, j, obj, anchor) in enumerate(cases)
        ]

    def sweep(self, i, batch):
        texts = []
        for start in range(0, 49, batch):
            cells = list(range(start, min(start + batch, 49)))
            f = self.encode([i] * len(cells), cells)
            texts.extend(
                o[0][0]
                for o in decoded(
                    self.model, self.tok, f, [self.prompts[i]] * len(cells)
                )
            )
        return {"i": i, "id": self.rows[i]["id"], "captions": texts}
