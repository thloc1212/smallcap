"""SmallCap d=16. Base uses 12 heads and 768-dimensional image and GPT features."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2LMHeadModel


class Bridge(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.n_head
        width, reduced = config.n_embd, 16 * self.heads
        self.q = nn.Linear(width, reduced)
        self.kv = nn.Linear(768, 2 * reduced)
        self.out = nn.Linear(reduced, width)
        self.dropout = nn.Dropout(config.resid_pdrop)
        self.attn_dropout = config.attn_pdrop
        for proj in (self.q, self.kv, self.out):
            nn.init.normal_(proj.weight, std=config.initializer_range)
            nn.init.zeros_(proj.bias)

    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        def heads(x):
            return x.view(x.size(0), x.size(1), self.heads, 16).transpose(1, 2)
        k, v = self.kv(encoder_hidden_states).chunk(2, dim=-1)
        context = F.scaled_dot_product_attention(
            heads(self.q(hidden_states)), heads(k), heads(v),
            dropout_p=self.attn_dropout if self.training else 0.)
        return self.dropout(self.out(context.transpose(1, 2).flatten(2))), None


class Captioner(GPT2LMHeadModel):
    def attach(self):
        self.requires_grad_(False)
        self.config.add_cross_attention = True
        for block in self.transformer.h:
            block.ln_cross_attn = nn.LayerNorm(
                self.config.n_embd, eps=self.config.layer_norm_epsilon).requires_grad_(False)
            block.crossattention = Bridge(self.config)
        return self

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        inputs['encoder_hidden_states'] = kwargs['encoder_hidden_states']
        return inputs

    def trainable(self):
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    def loss(self, ids, targets, visual):
        x = self.transformer(ids, encoder_hidden_states=visual, use_cache=False)[0]
        # Same aligned labels as src/utils.py. Avoid projecting ignored prompt tokens.
        active = targets.ne(-100)
        return F.cross_entropy(self.lm_head(x[active]), targets[active])

    def caption(self, ids, mask, visual, eos, pad):
        return self.generate(input_ids=ids, attention_mask=mask, encoder_hidden_states=visual,
                             num_beams=3, max_new_tokens=25, early_stopping=True,
                             length_penalty=0., eos_token_id=eos, pad_token_id=pad,
                             do_sample=False)[:, ids.shape[1]:]
