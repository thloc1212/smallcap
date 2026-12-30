"""Offline tests of the new module. No real Drive, GPU, prior run or data required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import decompose_train as train
import torch
from contrast_train import digest_weights
from decompose import Decomposer, collapse_cost, decode, losses, partition
from decompose_data import TokenTable, supervision, token_sets
from decompose_eval import classify, partition_control
from model import Captioner
from transformers import GPT2Config


class ToyTokenizer:
    eos_token_id, pad_token_id = 1, 0
    pad_token, eos_token = "!", "."

    def batch_decode(self, rows, **kwargs):
        return [" ".join(str(int(i)) for i in seq) for seq in rows]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[int(t) for t in s.split()] for s in texts]}


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.tok = ToyTokenizer()
        self.visual = torch.randn(3, 50, 768)
        self.emb = torch.randn(32, 768)
        self.keys = torch.tensor([[2, 3, 4], [5, 6, -1], [2, 7, 8]])
        self.table = TokenTable(self.keys, torch.rand(3, 3), (self.keys >= 0).float())
        self.head = Decomposer(width=32, slots=4)

    def test_input_labels(self):
        groups = [["2 2", "3", "4", "5", "6"]] * 3
        self.assertEqual(token_sets(self.tok, groups)[0], [2, 3, 4, 5])
        args = (
            self.tok,
            {7: 0, 8: 1, 9: 2},
            groups,
            [0, 0, 1],
            [[2, 2, 3], [2, 5], [3]],
        )
        data = supervision(*args, {"val": [9]}, "cpu")
        torch.testing.assert_close(data.rate[0], torch.tensor([1.0, 0.5, 0.0, 0.5]))
        self.assertEqual(data.weight[0, 1], 0.0)
        self.assertTrue(data.weight[0, 0] > 0)
        self.assertTrue(
            data.keys[2, 0] == 2 and not data.rate[2].any() and not data.weight[2].any()
        )
        with self.assertRaises(ValueError):
            supervision(*args, {"test": [7]}, "cpu")

    def test_decomposition(self):
        x = torch.randn(3, 49, 32)
        a, slots, residual = partition(x, torch.randn(3, 49, 8))
        torch.testing.assert_close(a.sum(-1), torch.ones(3, 49))
        torch.testing.assert_close(a @ slots + residual, x)
        self.assertLess(collapse_cost(a), collapse_cost(torch.full_like(a, 1 / 8)))

    def test_zero_init_permutation_and_padding(self):
        base, _, _ = self.head(self.visual, self.keys, self.emb)
        self.assertTrue(torch.equal(base, self.visual))
        torch.nn.init.normal_(self.head.feedback[-1].weight, std=0.04)
        original, logits, _ = self.head(self.visual, self.keys, self.emb)
        self.assertFalse(torch.equal(original, base))
        self.assertTrue(torch.equal(original[:, 0], base[:, 0]))
        k = torch.nn.functional.pad(self.keys.flip(1), (0, 2), value=-1)
        alt, new, _ = self.head(self.visual, k, self.emb)
        torch.testing.assert_close(alt, original)
        torch.testing.assert_close(new[:, :3].flip(1), logits)
        other, _, _ = self.head(self.visual.roll(1, 0), self.keys, self.emb)
        self.assertFalse(torch.allclose(original, other))
        none, _, _ = self.head(self.visual, torch.full_like(self.keys, -1), self.emb)
        self.assertTrue(torch.isfinite(none).all())

    def test_all_tokens_and_swapped_beams(self):
        m = (
            Captioner(
                GPT2Config(
                    n_layer=1, n_embd=768, n_head=12, n_positions=64, vocab_size=32
                )
            )
            .attach()
            .eval()
            .requires_grad_(False)
        )
        prompts = [[2, 3], [4], [2, 5, 7]]
        ids = [0, 1, 2]
        with torch.no_grad():
            h = m.transformer(
                torch.tensor([prompts[0]]), encoder_hidden_states=self.visual[:1]
            ).last_hidden_state
            worst = int(m.lm_head(h)[0, -1].argmin())
        loss, _ = losses(
            m,
            self.head,
            self.table,
            [0],
            self.tok,
            prompts,
            ids,
            [[worst], [], []],
            self.visual,
        )
        loss.backward()
        self.assertGreater(self.head.feedback[-1].weight.grad.norm(), 0.0)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in self.head.parameters()
            )
        )
        seen = []
        hook = self.head.register_forward_pre_hook(
            lambda _, args: seen.append((args[0], args[1]))
        )
        try:
            outputs = decode(
                m,
                self.head,
                self.tok,
                self.table,
                prompts,
                self.visual,
                [(1, 2), (2, 0)],
            )
        finally:
            hook.remove()
        self.assertEqual(len(outputs), 2)
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0][0], self.visual[[2, 1]])
        torch.testing.assert_close(seen[0][1], self.keys[[0, 2]])
        with tempfile.TemporaryDirectory() as tmp:
            out = partition_control(
                Path(tmp),
                m,
                self.head,
                self.tok,
                self.table,
                self.visual,
                {1: 0, 2: 1},
                prompts,
                {1: ["2 3"], 2: ["4"]},
            )
            self.assertEqual(out["positions"], 5)
            self.assertEqual(out["learned"], out["uniform"])

    def test_swaps(self):
        args = (
            [{"id": 1}, {"id": 2}],
            {"dog": "dog"},
            [(0, 1, "dog", "couch")],
            {1: "a dog", 2: "a cat"},
        )
        self.assertEqual(classify(*args, ["dog", "cat"])[0]["pattern"], "1100")
        self.assertEqual(classify(*args, ["cat", "dog"])[0]["pattern"], "1010")

    def test_resume_and_selection(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(train, "EPOCHS", 2),
            patch.object(train, "BS", 2),
        ):
            history = []

            def backup(state, previous):
                history.append(state)

            run = SimpleNamespace(path=Path(tmp), state={}, backup=backup)

            def forward(rows):
                y, b, a = self.head(self.visual[rows], self.keys[rows], self.emb)
                return y.square().mean() + b.square().mean() + collapse_cost(
                    a
                ), torch.ones(3)

            def evaluate(tag, split):
                self.assertEqual(split, "val")
                return {"CIDEr": 99 if tag.startswith("val-01") else 98}

            state = train.fit(run, self.head, 2, 3, forward, evaluate)
            self.assertEqual(state["best_epoch"], 1)
            self.assertEqual(state["epoch"], 2)
            original = digest_weights(self.head.state_dict())
            run.state = history[0]
            self.head = Decomposer(width=32, slots=4)
            train.fit(run, self.head, 2, 3, forward, evaluate)
            self.assertEqual(original, digest_weights(self.head.state_dict()))
            run.state = state
            self.assertIs(train.fit(run, self.head, 2, 3, None, None), state)


if __name__ == "__main__":
    unittest.main()
