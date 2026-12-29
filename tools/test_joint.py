import unittest
from types import SimpleNamespace

import torch
from contrast import Contrast, replace_top
from contrast_votes import vote_index
from joint import full_ce, joint_loss, optimizer, params, restore
from model import Captioner
from transformers import GPT2Config


class JointChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_full_vocab(self):
        logits = torch.randn(2, 3, 32, requires_grad=True)
        values, ids = logits.topk(8)
        delta = torch.randn_like(values, requires_grad=True)
        y = ids[:, :, 1].clone()
        y[0, 1] = logits[0, 1].argmin()
        y[1, 2] = -100
        match = ids == y[:, :, None]
        target = match.long().argmax(-1).masked_fill(~match.any(-1), -100)
        actual = full_ce(logits, y, values, delta, target)
        expected = torch.nn.functional.cross_entropy(
            replace_top(logits, ids, values, delta).flatten(0, 1), y.flatten()
        )
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertLess(logits.grad[0, 1, y[0, 1]].item(), 0)
        self.assertTrue(delta.grad.abs().sum() > 0)

    def test_joint_update(self):
        model = Captioner(
            GPT2Config(n_layer=1, n_embd=768, n_head=12, n_positions=80, vocab_size=8)
        ).attach()
        head = Contrast()
        tok = SimpleNamespace(eos_token_id=1, pad_token_id=0)
        labels = [[4, 6], [7]]
        votes = vote_index([0, 1], labels, 1, "cpu")
        opt, sch = optimizer(model, head, 100)
        original = {k: v.detach().clone() for k, v in params(model, head).items()}
        loss, stats = joint_loss(
            model,
            head,
            tok,
            [[3, 4], [5]],
            [0, 1],
            labels,
            torch.randn(2, 50, 768),
            torch.tensor([[[4, 6, -1]], [[7, 3, -1]]]),
            votes,
            [0, 1],
        )
        self.assertEqual(int(stats[0]), 5)
        loss.backward()
        opt.step()
        sch.step()
        for prefix in ["head.", "transformer."]:
            self.assertTrue(
                any(
                    not torch.equal(v, original[k])
                    for k, v in params(model, head).items()
                    if k.startswith(prefix)
                )
            )
        self.assertIsNone(model.get_input_embeddings().weight.grad)
        restore(model, head, original)
        self.assertTrue(
            all(torch.equal(v, original[k]) for k, v in params(model, head).items())
        )


if __name__ == "__main__":
    unittest.main()
