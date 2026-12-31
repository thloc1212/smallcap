"""Offline tests with tiny local data. No network, checkpoint or accelerator."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import crossed_train as train
import torch
from contrast_train import digest_weights, generate
from crossed import bridge_only, contexts, losses, margins, objective, sample_pairs
from crossed_data import Pair, mine
from model import Captioner
from transformers import GPT2Config


class Tokenizer:
    pad_token_id, eos_token_id = 0, 1
    pad_token, eos_token = "!", "."

    def encode(self, text, **kwargs):
        return [ord(w[0]) - 96 for w in text.split()]

    def batch_decode(self, tokens):
        return [str(row.tolist()) for row in tokens]


class CrossedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(31)
        self.tok = Tokenizer()
        self.prompts = [[2, 3], [4, 5, 6], [2]]
        self.pair = Pair(0, 1, (7, 8), (9, 10), "common _")
        self.pool = [self.pair, Pair(1, 2, (5, 6), (3, 4), "different _")]
        self.visual = torch.randn(3, 50, 768)

    def model(self):
        return Captioner(
            GPT2Config(
                n_layer=2,
                n_head=4,
                n_embd=64,
                vocab_size=32,
                n_positions=64,
                attn_pdrop=0.25,
                resid_pdrop=0.25,
            )
        ).attach()

    def test_mining_constraints(self):
        refs = {i: [("an", "unrelated", "image")] for i in range(20)}
        refs[6] = [("a", "person", "with", "a", "dog"), ("small", "dog")]
        refs[1] = [("a", "person", "with", "a", "cat"), ("nice", "cat")]
        index = {i: 19 - i for i in refs}
        prompts = {"6": ["big dog"] * 4, "1": ["pretty cat"] * 4}

        def run():
            return mine(refs, prompts, index, self.tok)

        pool, report = run()
        self.assertEqual(report["pairs"], 1)
        self.assertEqual(
            pool, [Pair(18, 13, (1, 16, 23, 1), (3, 4), "a person with a _")]
        )
        prompts["6"][0] = "A person with a dog."
        with self.assertRaises(ValueError):
            run()
        prompts["6"][0] = "dog and cat"
        with self.assertRaises(ValueError):
            run()
        prompts["6"] = ["nothing"] * 4
        with self.assertRaises(ValueError):
            run()
        prompts["6"] = ["a dog"] * 4
        refs[1].append(("one", "dog"))
        with self.assertRaises(ValueError):
            run()

    def test_no_answer_in_prefix_and_balanced_sampling(self):
        x, last, image = contexts([self.pair], self.prompts, 0, "cpu")
        self.assertEqual(x.tolist(), [[2, 3, 7, 8, 0], [4, 5, 6, 7, 8]] * 2)
        self.assertEqual(last.tolist(), [3, 4, 3, 4])
        self.assertEqual(image, [0, 0, 1, 1])
        self.assertEqual(sample_pairs(self.pool, 2, 11), sample_pairs(self.pool, 2, 11))
        self.assertEqual(len(set(sample_pairs(self.pool, 2, 11))), 2)
        with self.assertRaises(ValueError):
            sample_pairs(self.pool, 3, 11)

    def test_exact_two_logits_and_image_swap(self):
        m = self.model()
        bridge_only(m)
        out = margins(m, self.tok, self.prompts, self.visual, self.pool)
        for j, p in enumerate(self.pool):
            for k, (a, b) in enumerate(
                [(p.a, p.a), (p.a, p.b), (p.b, p.a), (p.b, p.b)]
            ):
                seq = torch.tensor([self.prompts[b] + list(p.prefix)])
                logits = m(
                    seq, encoder_hidden_states=self.visual[[a]], use_cache=False
                ).logits[0, -1]
                torch.testing.assert_close(
                    out[j, k], logits[p.targets[0]] - logits[p.targets[1]]
                )
        dup = margins(m, self.tok, self.prompts, self.visual[[0, 0]], [self.pair])
        torch.testing.assert_close(dup[0, :2], dup[0, 2:])

    def test_loss_direction_and_swap_symmetry(self):
        image = torch.tensor([[4.0, 4.0, -4.0, -4.0]])
        prompt = torch.tensor([[4.0, -4.0, 4.0, -4.0]], requires_grad=True)
        good, gi = objective(image)
        bad, bi = objective(prompt)
        self.assertLess(good.item(), bad.item())
        self.assertEqual(gi.tolist(), [1, 1, 1, 0])
        self.assertEqual(bi.tolist(), [1, 0, 0, 1])
        bad.backward()
        self.assertEqual(prompt.grad.sign().tolist(), [[-1, -1, 1, 1]])
        self.assertGreater(prompt.grad[0, 1].abs(), prompt.grad[0, 0].abs())
        random = torch.randn(17, 4)
        torch.testing.assert_close(objective(random)[0], objective(-random.flip(-1))[0])

    def test_real_losses_best_resume_and_beam(self):
        m = self.model()
        bridge = bridge_only(m)
        frozen = digest_weights(
            {k: p.detach() for k, p in m.named_parameters() if not p.requires_grad}
        )
        before = digest_weights(bridge.state_dict())
        history = []

        def forward(rows, pairs):
            self.assertFalse(m.training)
            self.assertTrue(bridge[0].training)
            return losses(
                m,
                bridge,
                self.tok,
                self.prompts,
                [0, 1, 2],
                [[7, 8, 9], [7, 8, 10], [5, 6, 4]],
                self.visual,
                rows,
                pairs,
            )

        def evaluate(label, split):
            self.assertEqual(split, "val")
            self.assertFalse(bridge[0].training)
            return {"CIDEr": 90 if label.startswith("val-01") else 80}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(train, "BS", 2),
            patch.object(train, "PAIRS", 1),
            patch.object(train, "EPOCHS", 2),
        ):
            run = SimpleNamespace(
                path=Path(tmp), state={}, backup=lambda s, old: history.append(s)
            )
            state = train.fit(run, bridge, 3, self.pool, forward, evaluate)
            self.assertEqual((state["best_epoch"], state["epoch"]), (1, 2))
            expected = digest_weights(bridge.state_dict())
            self.assertNotEqual(before, expected)
            self.assertEqual(
                frozen,
                digest_weights(
                    {
                        k: p.detach()
                        for k, p in m.named_parameters()
                        if not p.requires_grad
                    }
                ),
            )
            run.state = history[0]
            with torch.no_grad():
                bridge[0].q.weight.zero_()
            train.fit(run, bridge, 3, self.pool, forward, evaluate)
            self.assertEqual(expected, digest_weights(bridge.state_dict()))
            run.state = state
            self.assertIs(train.fit(run, bridge, 3, None, None, None), state)
            bridge.load_state_dict(
                torch.load(run.path / state["best"][0], weights_only=True)
            )
            self.assertNotEqual(expected, digest_weights(bridge.state_dict()))
            self.assertEqual(
                len(
                    generate(
                        m,
                        None,
                        self.tok,
                        self.visual,
                        None,
                        self.prompts,
                        [(1, 0), (0, 1)],
                    )
                ),
                2,
            )

    def test_silence_is_not_a_repair(self):
        now = {"follows_image": 4, "follows_prompt": 1}
        old = {
            "patterns": {
                "baseline": {
                    "previous": {"1100": 3, "1010": 3},
                    "transitions": {
                        "1010 -> 1100": 1,
                        "1010 -> 0000": 1,
                        "1010 -> 1010": 1,
                    },
                }
            }
        }
        report = train.compare_swaps(now, old)["baseline"]
        self.assertEqual(report["prompt_delta"], -2)
        self.assertEqual(report["prompt_to_image"], 1)
        self.assertEqual(report["prompt_to_no_mention"], 1)


if __name__ == "__main__":
    unittest.main()
