"""Offline tests for reference-held-out SmallCap distillation."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ema_train as train
import torch
from captions import batch
from ema_distill import MOMENTUM, StudentTeacher, losses, objective
from ema_probe import aligned, audit, cases, compare
from ema_views import build_views, leave_out
from model import Captioner
from transformers import GPT2Config


def tiny():
    cfg = GPT2Config(
        n_layer=2,
        n_head=4,
        n_embd=32,
        vocab_size=26,
        n_positions=64,
        resid_pdrop=0.2,
        attn_pdrop=0.1,
    )
    return Captioner(cfg).attach()


class FakeTok:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[ord(t) for t in s] for s in texts]}


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)
        self.tok = FakeTok()
        self.model = tiny().eval()
        self.visual = torch.randn(3, 50, 768)
        self.prompts = [[2, 3], [4, 5, 6], [7, 8]]
        self.refs = [[2, 9, 8], [4, 3], [14, 11, 5, 4]]
        self.texts = [[6, 5], [8, 11, 12], [9]]

    def test_duplicate_and_split(self):
        captions = ["alpha", "beta", "gamma", "delta", "epsilon", "alpha"]
        views = list(leave_out(71, captions))
        for target, v in zip(captions, views, strict=True):
            self.assertNotIn(target, v)
            self.assertEqual(len(set(v)), 4)
        self.assertEqual(views[0], views[-1])
        self.assertEqual(list(leave_out(3, captions[:4])), [None] * 4)

        def image(key, split):
            return {
                "split": split,
                "cocoid": key,
                "sentences": [{"tokens": [s]} for s in captions],
            }

        images = [
            image(i, s)
            for i, s in enumerate(("train", "val", "test", "val", "restval"))
        ]
        rows = cases(images, set(range(5)))
        self.assertEqual({r[0] for r in rows}, {1, 3})
        self.assertTrue(all(r[1] not in r[2] for r in rows))
        prompts, stats = build_views(
            images, {0: 1, 4: 3}, [1] * 6 + [3] * 6, self.tok, chunk=3
        )
        self.assertEqual(stats["with_teacher"], 12)
        for t, p in zip(captions * 2, prompts, strict=True):
            self.assertNotIn(t, "".join(map(chr, p)))

    def test_only_prefix_visible(self):
        z = aligned(self.model, self.prompts, self.texts, self.visual, 0)
        self.assertEqual(tuple(z.shape), (6, 26))
        k = 0
        for i, t in enumerate(self.texts):
            for j in range(len(t)):
                x = torch.tensor([self.prompts[i] + t[:j]])
                hidden = self.model.transformer(
                    x, encoder_hidden_states=self.visual[i : i + 1], use_cache=False
                ).last_hidden_state
                y = self.model.lm_head(hidden[0, -1])
                torch.testing.assert_close(z[k], y, rtol=1e-4, atol=1e-5)
                k += 1

    def test_probe_controls(self):
        rows = [(i, "", []) for i in range(3)]
        result = audit(
            self.model,
            self.model,
            rows,
            (self.texts, self.prompts, self.prompts),
            self.visual,
            [0, 1, 2],
            0,
            bs=2,
        )
        z = result["other_references"]
        self.assertEqual((z["tokens"], z["fixes"], z["regressions"]), (6, 0, 0))
        self.assertEqual(z["nll_ci95"], [0.0, 0.0])
        z = compare([[10, 3, 5, 3, 1, 48, 36], [10, 2, 3, 2, 1, 21, 19]])
        self.assertEqual(z["top1_delta_pp"], 15)
        self.assertAlmostEqual(z["nll_delta"], -0.7)

    def test_no_gradient_to_teacher_or_to_rejected_labels(self):
        # 1 repair, 1 regression despite higher truth probability, 1 worse, 1 CE only.
        student = (
            torch.tensor(
                [[0.2, 0.6, 0.2], [0.36, 0.32, 0.32], [0.5, 0.3, 0.2], [0.1, 0.7, 0.2]]
            )
            .log()
            .requires_grad_()
        )
        teacher = (
            torch.tensor(
                [[0.7, 0.2, 0.1], [0.40, 0.55, 0.05], [0.4, 0.3, 0.3], [0.8, 0.1, 0.1]]
            )
            .log()
            .requires_grad_()
        )
        ce, kd, stats = objective(
            student,
            teacher,
            torch.zeros(4, dtype=torch.long),
            torch.tensor([True, True, True, False]),
        )
        self.assertEqual(stats.tolist(), [3, 1, 1, 1])
        kd.backward(retain_graph=True)
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad[0].abs().sum().item(), 0)
        self.assertEqual(student.grad[1:].abs().sum().item(), 0.0)
        ce.backward()
        self.assertGreater(student.grad[3].abs().sum().item(), 0)

    def test_ordinary_ce_and_ema_direction(self):
        pair = StudentTeacher(self.model)
        ids = [0, 1, 2]
        x, y, f = batch(ids, self.tok, self.prompts, ids, self.texts, self.visual)
        expected = pair.student.loss(x, y, f)
        ce, kd, stats = losses(
            pair, self.tok, self.prompts, [None] * 3, ids, self.texts, self.visual, ids
        )
        torch.testing.assert_close(ce, expected)
        self.assertEqual(stats.tolist(), [0] * 4)
        self.assertEqual(kd.item(), 0.0)
        before = pair.shadow[0].clone()
        with torch.no_grad():
            pair.params[0].add_(1)
        pair.update()
        torch.testing.assert_close(pair.shadow[0], before + (1 - MOMENTUM))
        torch.testing.assert_close(pair.params[0], before + 1)
        self.assertFalse(pair.teacher.training)

    def test_training_and_resume(self):
        pair = StudentTeacher(self.model)
        history = []

        def forward(rows):
            return losses(
                pair,
                self.tok,
                self.prompts,
                self.refs,
                [0, 1, 2],
                self.texts,
                self.visual,
                rows,
            )

        def evaluate(*args):
            pair.student.eval()
            return {"CIDEr": 2 - len(history)}

        def probe():
            return audit(
                pair.student,
                pair.teacher,
                [(i, "", []) for i in range(3)],
                (self.texts, self.prompts, self.refs),
                self.visual,
                [0, 1, 2],
                0,
                placebo=False,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(train, "EPOCHS", 2),
            patch.object(train, "BS", 3),
        ):
            run = SimpleNamespace(
                path=Path(tmp), state={}, backup=lambda s, prev: history.append(s)
            )
            state = train.fit(run, pair, 3, forward, evaluate, probe)
            self.assertEqual((state["best_epoch"], state["epoch"]), (1, 2))

            def snapshot():
                return [p.detach().clone() for p in pair.params + pair.shadow]

            expected = snapshot()
            with torch.no_grad():
                pair.params[0].zero_()
                pair.shadow[1].fill_(1)
            run.state = history[0]
            train.fit(run, pair, 3, forward, evaluate, probe)
            torch.testing.assert_close(snapshot(), expected, rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in pair.teacher.parameters()))
            run.state = state
            self.assertIs(train.fit(run, pair, 3, None, None, None), state)
            pair.bridge.load_state_dict(
                torch.load(run.path / state["best"][0], weights_only=True)
            )
            self.assertIn("ema_vs_student_same_references", probe())
