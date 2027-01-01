"""Single-step SmallCap student update with privileged, leave-one-out EMA targets."""

import copy

import torch
from crossed import bridge_only
from ema_probe import aligned
from torch import nn
from torch.nn import functional as F

MOMENTUM = 0.999
KD = 0.25


class StudentTeacher:
    def __init__(self, model):
        self.student = model
        self.bridge = bridge_only(model)
        self.teacher = copy.deepcopy(model).eval().requires_grad_(False)
        self.ema = nn.ModuleList(b.crossattention for b in self.teacher.transformer.h)
        self.ema.eval()
        self.params = list(self.bridge.parameters())
        self.shadow = list(self.ema.parameters())
        assert all(
            a.shape == b.shape
            and a.data_ptr() != b.data_ptr()
            and a.requires_grad
            and not b.requires_grad
            for a, b in zip(self.params, self.shadow, strict=True)
        )
        if {id(p) for p in model.parameters() if p.requires_grad} != {
            id(p) for p in self.params
        }:
            raise ValueError("Only the student bridges should have gradients")

    @torch.no_grad()
    def update(self):
        # Teacher moves toward the post-AdamW student. Frozen parameters never change.
        torch._foreach_lerp_(self.shadow, self.params, 1 - MOMENTUM)


def objective(student, teacher, labels, eligible):
    """Always keep CE. Select soft labels using detached training evidence only."""
    log_s = student.float().log_softmax(-1)
    s = log_s.gather(1, labels[:, None]).flatten()
    with torch.no_grad():
        log_t = teacher.float().log_softmax(-1)
        t = log_t.gather(1, labels[:, None]).flatten()
        sc = student.argmax(-1) == labels
        tc = teacher.argmax(-1) == labels
        gate = eligible & (t > s.detach()) & ~(sc & ~tc)
        stats = torch.stack(
            [
                eligible.sum(),
                gate.sum(),
                (eligible & tc & ~sc).sum(),
                (eligible & sc & ~tc).sum(),
            ]
        )
    ce = -s.mean()
    per_token = F.kl_div(log_s, log_t, reduction="none", log_target=True).sum(-1)
    # Fixed denominator keeps sparse batches from receiving a large KD coefficient.
    kd = (per_token * gate).sum() / eligible.sum().clamp_min(1)
    return ce, kd, stats


def losses(pair, tok, prompts, privileged, ids, tokens, visual, rows):
    images = [ids[r] for r in rows]
    ordinary = [prompts[i] for i in images]
    extra = [
        list(privileged[r]) if privileged[r] is not None else p
        for r, p in zip(rows, ordinary, strict=True)
    ]
    texts = [tokens[r][:25] + [tok.eos_token_id] for r in rows]
    # The teacher and student read identical causal prefixes. Neither sees the
    # current answer through the attention mask. EOS is supervised only by CE.
    device = visual.device
    labels = torch.tensor([y for t in texts for y in t], device=device)
    eligible = torch.tensor(
        [
            flag
            for r, t in zip(rows, texts, strict=True)
            for flag in ([privileged[r] is not None] * (len(t) - 1) + [False])
        ],
        device=device,
        dtype=torch.bool,
    )
    f = visual[images]
    with torch.no_grad():
        teacher = aligned(pair.teacher, extra, texts, f, tok.pad_token_id)
    student = aligned(pair.student, ordinary, texts, f, tok.pad_token_id)
    return objective(student, teacher, labels, eligible)
