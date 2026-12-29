"""Synthetic checks. No Drive, checkpoint or train corpus required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from contrast import Contrast, objective, replace_top
from contrast_data import neighbors, statistics, teacher
from contrast_train import digest_weights, generate, snapshot
from contrast_votes import consensus, vote_index
from model import Captioner
from transformers import GPT2Config


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.head = Contrast()
        self.visual = torch.randn(2, 50, 768)
        self.spans = torch.tensor([[[3, 7, 6], [4, 8, -1]], [[4, 1, 2], [6, -1, -1]]])
        self.emb = torch.randn(32, 768)
        self.h = torch.randn(2, 1, 768)
        self.ids = torch.tensor([[[3, 4, 7, 8, 9, 5, 11, 6]]] * 2)
        self.args = [self.visual, self.spans, self.emb, self.h, self.ids]

    def test_symmetry_and_mass(self):
        before = self.head(*self.args)
        self.assertEqual(before.abs().sum().item(), 0.0)
        torch.nn.init.normal_(self.head.values.weight, std=0.02)
        delta, attn, hits = self.head(*self.args, details=True)
        self.assertTrue(hits[0, 0, 0] and not hits[1, 0, 0])
        self.assertTrue(torch.allclose(attn.sum(-1), torch.ones_like(attn[:, :, :, 0])))
        rev = self.ids.clone()
        rev[:, :, :2] = rev[:, :, :2].flip(-1)
        alt = self.head(*self.args[:-1], rev)
        torch.testing.assert_close(delta[:, :, 1], -alt[:, :, 1])
        shifted = self.visual.clone()
        shifted[:, 0, :] = 1e4
        torch.testing.assert_close(delta, self.head(shifted, *self.args[1:]))
        scores = torch.randn(2, 1, 32)
        values, ids = scores.topk(8)
        new = replace_top(scores, ids, values, delta)
        torch.testing.assert_close(new.logsumexp(-1), scores.logsumexp(-1))
        outside = torch.ones_like(new, dtype=torch.bool).scatter_(-1, ids, False)
        torch.testing.assert_close(new[outside], scores[outside])

    def test_training(self):
        values = torch.randn(2, 1, 8)
        y = torch.tensor([[0], [3]])
        opt = torch.optim.AdamW(self.head.parameters(), lr=0.001)
        for _ in range(2):
            opt.zero_grad()
            shuffled = self.head(self.visual.roll(1, 0), *self.args[1:])
            loss = objective(self.head(*self.args), values, y, shuffled, y >= 0)
            loss.backward()
            opt.step()
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in self.head.parameters()))
        self.assertEqual(
            objective(
                self.head(*self.args),
                values,
                torch.full_like(y, -100),
                shuffled,
                y >= 0,
            ).item(),
            0,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.pt"
            snapshot(path, self.head.state_dict())
            copy = Contrast()
            copy.load_state_dict(torch.load(path, weights_only=True))
            self.assertEqual(
                digest_weights(self.head.state_dict()),
                digest_weights(copy.state_dict()),
            )

    def test_teacher_and_live_beam(self):
        m = (
            Captioner(
                GPT2Config(
                    n_layer=1, n_embd=768, n_head=12, n_positions=80, vocab_size=32
                )
            )
            .attach()
            .requires_grad_(False)
            .eval()
        )
        tok = SimpleNamespace(
            pad_token_id=0,
            eos_token_id=1,
            pad_token="!",
            eos_token=".",
            batch_decode=lambda x: [str(y.tolist()) for y in x],
        )
        prompts = [[4, 6], [5, 3, 2]]
        args = [m, tok, prompts, [0, 1], [[6, 5], [3, 1, 5, 6]], self.visual, [0, 1]]
        z = teacher(*args)
        self.assertEqual(statistics(z)["positions"], 8)
        self.assertTrue((z["target"][0, 3:] == -100).all())
        x = teacher(m, tok, prompts, [0, 1], [[2, 7], [5, 4]], self.visual, [0, 1])
        torch.testing.assert_close(z["h"][:, 0], x["h"][:, 0])
        rest = [tok, self.visual, self.spans, prompts, [(0, 0), (1, 0), (0, 1)]]
        self.assertEqual(generate(m, None, *rest), generate(m, self.head, *rest))
        torch.nn.init.normal_(self.head.values.weight, std=0.02)
        self.assertEqual(len(generate(m, self.head, *rest)), 3)
        self.assertFalse(m.lm_head._forward_hooks)

    def test_train_votes(self):
        votes = vote_index([0, 0, 1, 1], [[4, 4, 4, 6], [4, 3], [4, 4], [6]], 1, "cpu")
        ids = torch.tensor([[[4, 7], [4, 3], [8, 4]], [[4, 7], [4, 3], [8, 4]]])
        out = consensus(
            ids, torch.tensor([0, 1]), torch.tensor([[0, 0, 1], [0, 0, 1]]), votes
        )
        self.assertEqual(out.tolist(), [[True, False, True], [False, False, False]])

    def test_retrieval_boundaries(self):
        def tok(texts, **kw):
            return dict(input_ids=[[1, 2], [3], [4, 5], [6, 7, 8]])

        spans = neighbors(tok, [["x", "y", "z", "w"]], "cpu")
        self.assertEqual(spans[0, :3].tolist(), [[1, 2, -1], [2, -1, -1], [3, -1, -1]])


if __name__ == "__main__":
    unittest.main()
