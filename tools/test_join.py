"""Offline tests exercise actual GPT-2 beam search and intervention gradients."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import join_train as train
import torch
from contrast import Contrast
from join_data import Sources, Trial, intervention_batch, source_table, utilities
from left_join import Parts, aligned, caption_loss, generate, score, transfer_loss
from model import Captioner
from transformers import GPT2Config


class Tok:
    pad_token_id = 0
    eos_token_id = 1
    pad_token = "!"
    eos_token = "."

    def batch_decode(self, batch):
        return [" ".join(map(str, seq)) for seq in batch]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[ord(w) - 96 for w in t.strip()] for t in texts]}


class TestJoin(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(2)
        self.tok = Tok()
        self.model = (
            Captioner(
                GPT2Config(
                    n_layer=1, n_head=12, n_embd=768, vocab_size=32, n_positions=72
                )
            )
            .attach()
            .eval()
            .requires_grad_(False)
        )
        self.images = torch.randn(6, 50, 768)
        self.cues = [Trial(0, 1, (8, 7), 4, 6), Trial(1, 0, (6, 4), 5, 8)]
        self.prompts = [[8, 4, 6, 7], [7, 5, 2]]
        self.clean = [2, 3]
        self.ids = [0, 1]
        self.tokens = [[5, 4, 9], [2, 7]]
        self.sources = Sources(
            torch.tensor([[2, 3, 4, -1], [5, 2, 3, 4]]),
            torch.tensor(
                [
                    [
                        [4, 6, -1, 0, 25],
                        [6, -1, -1, 0, 0],
                        [7, 8, 6, 1, 80],
                        [4, -1, -1, 3, -1],
                    ],
                    [
                        [5, 6, -1, 0, 10],
                        [4, 5, 9, 1, 60],
                        [7, 5, -1, 2, 75],
                        [2, -1, -1, 3, 100],
                    ],
                ],
                dtype=torch.int32,
            ),
        )

    def student(self):
        c = Contrast()
        torch.nn.init.normal_(c.values.weight, std=0.015)
        self.parts = Parts(self.model, c)
        self.u = torch.tensor([[1.2, -0.7], [0.6, -0.1]])

    def forward(self, rows, sub):
        ce, v, s = caption_loss(
            self.model,
            self.parts,
            self.tok,
            self.prompts,
            self.clean,
            self.ids,
            self.tokens,
            rows,
            self.images,
            self.sources,
        )
        u = transfer_loss(
            self.model,
            self.parts,
            self.clean,
            self.sources,
            self.images,
            self.cues,
            self.u,
            sub,
            0,
        )
        return ce, v, u, s

    def test_teacher(self):
        x, m, im, _last, y = intervention_batch(self.cues, self.prompts, 0, "cpu")
        self.assertEqual(im[:4], [0, 0, 1, 1])
        self.assertEqual(y[:4].tolist(), [4, 4, 6, 6])
        self.assertEqual(m[1].tolist(), [1, 0, 1, 1, 1, 1])
        torch.testing.assert_close(x[0], x[1])
        u = utilities(self.model, self.cues, self.prompts, self.tok, self.images)
        self.assertFalse(u.requires_grad)
        self.assertGreater(u.abs().sum().item(), 0)
        self.student()
        kd = transfer_loss(
            self.model,
            self.parts,
            self.clean,
            self.sources,
            self.images,
            self.cues,
            u,
            [0, 1],
            0,
        )
        kd.backward()
        for p in (
            self.parts.transfer.null,
            self.parts.transfer.key.weight,
            self.parts.bridge[0].kv.weight,
        ):
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_lookup(self):
        refs = {
            10: [("ab",), ("aa",), ("ax",)],
            11: [("cd",), ("ab",)],
            12: [("ef",)],
            13: [("gh",)],
        }
        index = {10: 0, 11: 1, 12: 2, 13: 3, 14: 4}
        raw = {str(k): ["ab"] * 7 for k in index}
        raw["14"] = ["ab", "aa", "ef", "gh", "cd", "ab", "ab"]
        table, _stats = source_table(refs, raw, index, self.tok, "cpu")
        self.assertEqual(table.donors[-1].tolist(), [-1, 0, 2, 3])
        self.assertEqual(table.spans[-1, 2].tolist(), [1, 1, -1, 1, 100])
        self.assertEqual(table.spans[-1, 1].tolist(), [2, -1, -1, 0, -1])
        raw["11"][0] = "cd"
        with self.assertRaises(ValueError):
            source_table(refs, raw, index, self.tok, "cpu")

    def test_donor_rotation(self):
        self.student()
        src = self.sources.read([0, 1], self.images)
        alt = self.sources.read([0, 1], self.images, shuffle=True)
        torch.testing.assert_close(src[0], alt[0])
        torch.testing.assert_close(src[2], alt[2])
        torch.testing.assert_close(alt[1][0, :3], self.images[[3, 4, 2]])
        emb = self.model.lm_head.weight
        g = self.parts.transfer.ground(self.images[:2], src, emb)
        r = self.parts.transfer.ground(self.images[:2], alt, emb)
        self.assertFalse(g[1][0, -1])
        self.assertFalse(torch.equal(g[2], r[2]))
        h = torch.randn(2, 1, 768)
        z = torch.randn(2, 1, 32)
        a = score(self.parts, self.images[:2], src[0], g, emb, h, h, z)
        b = score(self.parts, self.images[:2], src[0], g, emb, h, h, z + 53)
        torch.testing.assert_close(
            a[0].log_softmax(-1), b[0].log_softmax(-1), atol=1e-5, rtol=1e-5
        )
        self.assertTrue(torch.isfinite(a[0]).all())

    def test_joint_step(self):
        self.student()
        opt, schedule = train.optimizer(self.parts, 5)
        self.parts.train()
        train.smoke(self.parts, self.forward, 2)
        frozen = self.model.lm_head.weight.detach().clone()
        old = {k: v.detach().clone() for k, v in self.parts.named_parameters()}
        with torch.autocast("cpu", dtype=torch.bfloat16):
            c, v, k, s = self.forward([0, 1], [0, 1])
        self.assertEqual(s[0].item(), 5)
        (c + v * 0.15 + 0.08 * k).backward()
        opt.step()
        schedule.step()
        for name in train.RATES:
            self.assertTrue(
                any(
                    not torch.equal(old[n], p)
                    for n, p in self.parts.named_parameters()
                    if n.startswith(name + ".")
                )
            )
        torch.testing.assert_close(self.model.lm_head.weight, frozen)

    def test_beam_and_causality(self):
        self.student()
        self.parts.eval()
        h = aligned(
            self.model, [self.clean] * 2, [[3, 4, 5], [7, 8, 9]], self.images[[0, 0]], 0
        )
        torch.testing.assert_close(h[0, 0], h[1, 0])

        def decode(batch):
            return generate(
                self.model,
                self.parts,
                self.tok,
                self.images,
                self.sources,
                self.prompts,
                self.clean,
                [(0, 1), (1, 0)],
                bs=batch,
            )

        self.assertEqual(decode(2), decode(1))
        self.assertFalse(self.model.lm_head._forward_pre_hooks)

    def test_one_stage_resume(self):
        self.student()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(train, "EPOCHS", 2),
            patch.object(train, "BS", 2),
        ):
            run = SimpleNamespace(state={}, path=Path(tmp))
            records = []

            def backup(state, old):
                records.append(state)

            run.backup = backup

            def evaluate(label, split):
                self.assertEqual(split, "val")
                return {"CIDEr": 100 if label.startswith("val-01") else 99}

            result = train.fit(run, self.parts, 2, 2, self.forward, evaluate)
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["epoch"], 2)
            run.state = records[0]
            resumed = train.fit(run, self.parts, 2, 2, self.forward, evaluate)
            a = torch.load(run.path / records[0]["latest"][0], weights_only=True)
            self.assertEqual(a["schedule"]["last_epoch"], 1)
            self.assertEqual(resumed["loss"], result["loss"])
            run.state = resumed
            self.assertEqual(train.fit(run, self.parts, 2, 0, None, None), resumed)
