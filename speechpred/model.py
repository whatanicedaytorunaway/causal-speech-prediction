"""Decoder-only Transformer over frames of parallel discrete codebook IDs."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, expansion, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * expansion), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(width * expansion, width))
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(
            batch, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(dim=0)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.residual_dropout(self.attn_out(y.transpose(1, 2).reshape(batch, length, width)))
        return x + self.residual_dropout(self.ffn(self.ffn_norm(x)))


class CodecLM(nn.Module):
    def __init__(self, codebooks, vocab_size, width, heads, blocks, expansion, dropout,
                 max_context, output_rank):
        super().__init__()
        if width % heads or width % 2 or max_context < 1:
            raise ValueError("width must be even and divisible by heads")
        self.max_context = max_context
        self.codebooks = codebooks
        self.vocab_size = vocab_size
        self.tokens = nn.Embedding(codebooks * vocab_size, width)
        self.register_buffer("offsets", torch.arange(codebooks) * vocab_size, persistent=False)
        rate = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
        angles = torch.arange(max_context).unsqueeze(1) * rate
        position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        self.register_buffer("position", position, persistent=False)
        self.blocks = nn.Sequential(*(DecoderBlock(width, heads, expansion, dropout)
                                      for _ in range(blocks)))
        self.heads = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output_rank),
                                   nn.Linear(output_rank, codebooks * vocab_size))
        nn.init.normal_(self.tokens.weight, std=0.12)

    def forward(self, ids, last_only=False):
        if ids.ndim != 3 or ids.shape[-1] != self.codebooks:
            raise ValueError("expected codebook IDs in [batch, time, codebook] order")
        if ids.shape[1] > self.max_context:
            raise ValueError("context length exceeds model capacity")
        x = self.tokens(ids + self.offsets).sum(dim=-2) / math.sqrt(self.codebooks)
        x = x + self.position[:ids.shape[1]].to(x.dtype)
        x = self.blocks(x)
        if last_only:
            x = x[:, -1:]
        return self.heads(x).unflatten(-1, (self.codebooks, self.vocab_size))

    @torch.inference_mode()
    def generate(self, context, steps, *, temperature=0.0, top_k=None):
        if steps < 1 or temperature < 0 or context.shape[1] == 0:
            raise ValueError("generation requires past frames, positive steps, and valid temperature")
        window = context[:, -self.max_context:]
        predictions = []
        for _ in range(steps):
            logits = self(window, last_only=True)[:, 0]
            if temperature == 0:
                next_ids = logits.argmax(dim=-1)
            else:
                values, indices = logits.topk(top_k or self.vocab_size, dim=-1)
                probs = (values / temperature).softmax(dim=-1)
                draws = torch.multinomial(probs.flatten(0, 1), 1).reshape(*probs.shape[:-1], 1)
                next_ids = indices.gather(-1, draws).squeeze(-1)
            predictions.append(next_ids)
            window = torch.cat((window, next_ids[:, None]), dim=1)[:, -self.max_context:]
        return torch.stack(predictions, dim=1)
