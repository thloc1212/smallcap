"""One-stage SmallCap visual proposals and source-conditioned word transfer."""

import math

import torch
from contrast import replace_top
from contrast_data import K
from crossed import bridge_only
from probe_model import pad
from torch import nn
from torch.nn import functional as F

NEW = 4
VISUAL_WEIGHT = 0.15
UTILITY_WEIGHT = 0.08


def norm(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


class VisualProposal(nn.Module):
    """Query-only prefix attention. No retrieval text or donor tokens here."""

    def __init__(self, width=96):
        super().__init__()
        self.q = nn.Linear(768, width, bias=False)
        self.kv = nn.Linear(768, width * 2, bias=False)
        self.out = nn.Linear(width, 768, bias=False)

    def forward(self, hidden, image, embedding):
        q = self.q(norm(hidden))
        k, v = self.kv(norm(image[:, 1:])).chunk(2, -1)
        evidence = F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)
        ).squeeze(1)
        h = hidden.float() + self.out(evidence).float()
        return F.linear(h, embedding)


class Transfer(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.key = nn.Linear(768, width, bias=False)
        self.word = nn.Linear(768, width, bias=False)
        self.tail = nn.Linear(768, width, bias=False)
        self.prefix = nn.Linear(768, width, bias=False)
        self.null = nn.Parameter(torch.tensor(3.0))
        self.align = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 1))
        self.fallback = nn.Linear(width, 1)
        nn.init.constant_(self.fallback.bias, 2.5)

    def ground(self, image, source, embedding):
        """Compute a score for every retrieved span once, shared across all beams."""
        spans, donors, known = source
        b, n = spans.shape[:2]
        target = F.normalize(self.key(norm(image[:, 1:])).float(), dim=-1)
        keys = F.normalize(self.key(norm(donors[:, :, 1:])).float(), dim=-1)
        rank = spans[:, :, 3].clamp_min(0).long()
        rows = torch.arange(b, device=image.device)[:, None]
        ids = spans[:, :, :3].long()
        active = (ids[:, :, 0] >= 0) & known[rows, rank]
        text = norm(F.embedding(ids.clamp_min(0), embedding)) * (ids >= 0).unsqueeze(-1)
        phrase = self.word(text[:, :, 0]) + self.tail(
            (text[:, :, 1] + 0.5 * text[:, :, 2]) / 1.5
        )
        phrase = F.normalize(phrase.float(), dim=-1)
        # Soft partial matching in both directions, including a learned dustbin.
        with torch.autocast(image.device.type, enabled=False):
            sim = (keys @ target[:, None].transpose(-1, -2)) * 12
            dust = self.null.expand(*sim.shape[:-1], 1)
            fwd = torch.cat([sim, dust], -1).softmax(-1)
            rev = torch.cat([sim.transpose(-1, -2), dust], -1).softmax(-1)
            joint = fwd[..., :-1] * rev[..., :-1].transpose(-1, -2)
            back = joint.sum(-1)
            # Gather scalar per-patch affinities rather than copying 96-D keys per word.
            aff = (phrase[:, None] @ keys.transpose(-1, -2)).transpose(1, 2)[
                rows, torch.arange(n, device=image.device), rank
            ]
            attn = (aff * 12).softmax(-1)
            mapped = (attn[:, None] @ fwd).transpose(1, 2)[
                rows, torch.arange(n, device=image.device), rank
            ]
            qaff = phrase @ target.transpose(-1, -2)
            aux = spans[:, :, 4].float()
            inputs = torch.stack(
                [
                    (attn * aff).sum(-1),
                    (mapped[:, :, :-1] * qaff).sum(-1),
                    qaff.amax(-1),
                    (attn * back[rows, rank]).sum(-1),
                    mapped[:, :, -1],
                    aux.clamp_min(0) / 100,
                    (aux >= 0).float(),
                ],
                -1,
            )
        evidence = self.align(inputs).squeeze(-1).float()
        return ids[:, :, 0], active, evidence

    def forward(self, hidden, candidates, grounded, embedding):
        words, active, evidence = grounded
        flat = candidates.flatten(1)
        hit = (flat[:, :, None] == words[:, None, :]) & active[:, None, :]
        counts = hit.sum(-1)
        scores = (hit.to(evidence.dtype) @ evidence.unsqueeze(-1)).squeeze(-1)
        score = (scores.float() / counts.clamp_min(1)).reshape_as(candidates)
        # Shared query-only compatibility for both proposed and retrieved words.
        context = self.prefix(norm(hidden)).tanh()
        q = self.word(norm(F.embedding(candidates, embedding)))
        compatibility = (q * context.unsqueeze(2)).sum(-1) / math.sqrt(q.size(-1))
        utility = score + compatibility.float()
        fallback = self.fallback(context).float()
        gate = fallback + torch.where(
            counts.reshape_as(candidates) > 0, utility, compatibility.float()
        )
        return gate, utility, score


class Parts(nn.Module):
    """References only trainable modules. The image and retrieval passes share bridges."""

    def __init__(self, model, contrast):
        super().__init__()
        self.bridge = bridge_only(model)
        self.contrast = contrast.requires_grad_(True)
        self.proposal = VisualProposal()
        self.transfer = Transfer()


def hidden(model, x, image, mask=None):
    return model.transformer(
        x, attention_mask=mask, encoder_hidden_states=image, use_cache=False
    )[0]


def score(parts, image, spans, grounded, emb, h, hv, logits):
    """Form the deduplicated union without looking at the label. Keep the full tail."""
    values, ids = logits.topk(K, dim=-1)
    delta = parts.contrast(image, spans[:, :, :3], emb, h, ids)
    retrieved = replace_top(logits.float(), ids, values, delta)
    proposal = parts.proposal(hv, image, emb)
    visual_ids = proposal.topk(NEW, dim=-1).indices
    duplicate = (visual_ids.unsqueeze(-1) == ids.unsqueeze(-2)).any(-1)
    candidates = torch.cat((ids, visual_ids), dim=-1)
    gate, _, _ = parts.transfer(hv, candidates, grounded, emb)
    r = retrieved.gather(-1, candidates)
    # Calibrate two distributions before token-wise mixing, then renormalize via CE/beam.
    v = proposal.gather(-1, candidates).float() - proposal.float().logsumexp(
        -1, keepdim=True
    )
    v = v + retrieved.logsumexp(-1, keepdim=True)
    mix = torch.logaddexp(r + F.logsigmoid(gate), v + F.logsigmoid(-gate))
    change = (mix - r).masked_fill(F.pad(duplicate, (K, 0)), 0)
    final = retrieved.scatter_add(-1, candidates, change)
    return final, proposal, ids, visual_ids


def aligned(model, prompts, labels, images, pad_id):
    """Return the states immediately BEFORE every target, including EOS."""
    seqs = [p + t[:-1] for p, t in zip(prompts, labels, strict=True)]
    size = max(map(len, seqs))
    x = torch.tensor(
        [s + [pad_id] * (size - len(s)) for s in seqs], device=images.device
    )
    ht = hidden(model, x, images)
    positions = torch.tensor([len(p) - 1 for p in prompts], device=x.device)[:, None]
    positions = positions + torch.arange(max(map(len, labels)), device=x.device)
    return ht.gather(
        1, positions.clamp_max(size - 1).unsqueeze(-1).expand(-1, -1, ht.shape[-1])
    )


def caption_loss(
    model, parts, tok, prompts, clean, ids, tokens, rows, visual, table, shuffle=False
):
    im = [ids[i] for i in rows]
    labels = [tokens[i][:25] + [tok.eos_token_id] for i in rows]
    t = max(map(len, labels))
    y = torch.tensor([s + [-100] * (t - len(s)) for s in labels], device=visual.device)
    image = visual[im]
    emb = model.get_input_embeddings().weight
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=image.is_cuda):
        h = aligned(model, [prompts[i] for i in im], labels, image, tok.pad_token_id)
        hv = aligned(model, [clean] * len(rows), labels, image, tok.pad_token_id)
        src = table.read(im, visual, shuffle=shuffle)
        evidence = parts.transfer.ground(image, src, emb)
        z, v, base, added = score(
            parts, image, src[0], evidence, emb, h, hv, model.lm_head(h)
        )
        ce = F.cross_entropy(z.flatten(0, 1), y.flatten())
        aux = F.cross_entropy(v.flatten(0, 1), y.flatten())
    with torch.no_grad():
        valid = (y >= 0) & (y != tok.eos_token_id)
        covered = (base == y.unsqueeze(-1)).any(-1)
        gain = ~covered & (added == y.unsqueeze(-1)).any(-1)
        stats = torch.stack(
            [
                valid.sum(),
                (valid & covered).sum(),
                (valid & gain).sum(),
                ((z.argmax(-1) == y) & valid).sum(),
            ]
        )
    return ce, aux, stats


def transfer_loss(
    model, parts, clean, table, visual, trials, utilities, selection, pad_id
):
    """Same cue, same prefix, same source, two images. Teacher is detached."""
    subset = [trials[j] for j in selection]
    im = [i for t in subset for i in (t.owner, t.other)]
    donors = [t.owner for t in subset for _ in range(2)]
    prefixes = [clean + list(t.prefix) for t in subset for _ in range(2)]
    cues = torch.tensor([t.cue for t in subset for _ in range(2)], device=visual.device)
    emb = model.get_input_embeddings().weight
    image = visual[im]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=image.is_cuda):
        hv = aligned(model, prefixes, [[0]] * len(im), image, pad_id)
        ground = parts.transfer.ground(image, table.read(donors, visual), emb)
        _, pred, matched = parts.transfer(hv, cues[:, None, None], ground, emb)
    u = utilities[selection].detach().float()
    pred = pred.float().reshape(-1, 2)
    diff = u[:, 0] - u[:, 1]
    # Rank the evidence itself so a query-only prefix cannot solve this term.
    matched = matched.reshape(-1, 2)
    rank = F.softplus(
        -diff.sign() * (matched[:, 0] - matched[:, 1])
    ) * diff.abs().clamp_max(1)
    point = F.binary_cross_entropy_with_logits(pred, torch.sigmoid(u), reduction="none")
    return rank.mean() + (point * u.abs().clamp_max(1)).mean()


@torch.inference_mode()
def generate(model, parts, tok, visual, table, prompts, clean, pairs, bs=32):
    """Decode real beam prefixes. A swap changes retrieval AND its provenance only."""
    model.eval()
    parts.eval()
    emb = model.get_input_embeddings().weight
    order = sorted(range(len(pairs)), key=lambda j: len(prompts[pairs[j][1]]))
    texts = [None] * len(order)
    for start in range(0, len(order), bs):
        subset = order[start : start + bs]
        images, owners = zip(*(pairs[j] for j in subset))
        image = visual[list(images)]
        x, mask = pad([prompts[j] for j in owners], image.device)
        src = table.read(list(owners), visual)
        out = beam_batch(model, parts, tok, clean, image, x, mask, src, emb)
        generated = []
        for tokens in out[:, x.size(1) :].cpu().tolist():
            if tok.eos_token_id in tokens:
                tokens = tokens[: tokens.index(tok.eos_token_id)]
            generated.append([v for v in tokens if v != tok.pad_token_id])
        for j, text in zip(subset, tok.batch_decode(generated), strict=True):
            texts[j] = text.strip()
        if start % 800 == 0:
            print("Left Join decoded", start + len(subset), "/", len(order))
    return texts


def beam_batch(model, parts, tok, clean, image, x, mask, src, emb):
    last = []

    def remember(layer, args):
        last[:] = [args[0][:, -1:]]

    handle = model.lm_head.register_forward_pre_hook(remember)
    try:
        with torch.autocast("cuda", dtype=torch.float16, enabled=image.is_cuda):
            evidence = parts.transfer.ground(image, src, emb)

            def expand(x):
                return x.repeat_interleave(3, 0)

            beams, spans = expand(image), expand(src[0])
            grounded = tuple(map(expand, evidence))
            prompt = x.new_tensor(clean)[None, :].expand(len(beams), -1)

            def adjust(input_ids, scores):
                # Recompute the short clean stream, respecting every reorder in beam search.
                ids = torch.cat([prompt, input_ids[:, x.size(1) :]], 1)
                hv = hidden(model, ids, beams)[:, -1:]
                z = score(
                    parts,
                    beams,
                    spans,
                    grounded,
                    emb,
                    last[0],
                    hv,
                    scores[:, None, :],
                )[0]
                return z[:, 0].log_softmax(-1)

            out = model.generate(
                input_ids=x,
                attention_mask=mask,
                encoder_hidden_states=image,
                num_beams=3,
                max_new_tokens=25,
                early_stopping=True,
                length_penalty=0.0,
                do_sample=False,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                logits_processor=[adjust],
            )
    finally:
        handle.remove()
    return out
