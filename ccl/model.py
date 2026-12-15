"""Minimal decoder-only transformer (pre-LN, learned positions)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x, causal_mask, pad_mask):
        a = self.ln1(x)
        a, _ = self.attn(a, a, a, attn_mask=causal_mask, key_padding_mask=pad_mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d=128, layers=4, heads=4, max_len=128, dropout=0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad) - self.pos.weight.numel()

    def forward(self, idx, pad_mask=None, return_hidden=False):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        causal = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), 1)
        hidden = []
        for blk in self.blocks:
            x = blk(x, causal, pad_mask)
            hidden.append(x)
        logits = self.head(self.ln(x))
        return (logits, hidden) if return_hidden else logits


class LSTMLM(nn.Module):
    """Baseline: multi-layer LSTM language model with the same interface as GPT."""

    def __init__(self, vocab, d=256, layers=2, max_len=128, **_):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.rnn = nn.LSTM(d, d, num_layers=layers, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx, pad_mask=None, return_hidden=False):
        h, _ = self.rnn(self.tok(idx))
        logits = self.head(self.ln(h))
        return (logits, [h]) if return_hidden else logits
