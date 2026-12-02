"""Tiny looped transformer: k stored layers run L times (written k x L).

k x 1   = ordinary transformer with k layers
k x L   = same weights as k x 1, but the k layers run L times
(kL) x 1 = ordinary transformer with the same compute as k x L, L times more layer weights
"""
import math, torch, torch.nn as nn, torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(s, d):
        super().__init__(); s.w = nn.Parameter(torch.ones(d))
    def forward(s, x):
        return s.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h; s.n1 = RMSNorm(d); s.n2 = RMSNorm(d)
        s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.up = nn.Linear(d, 4 * d, bias=False); s.down = nn.Linear(4 * d, d, bias=False)
    def forward(s, x, cos, sin):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v, is_causal=True)
        x = x + s.o(y.transpose(1, 2).reshape(B, T, D))
        return x + s.down(F.gelu(s.up(s.n2(x))))


class LoopLM(nn.Module):
    def __init__(s, vocab, d=128, h=4, k=1, loops=1, max_len=512):
        super().__init__()
        s.emb = nn.Embedding(vocab, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(k)])
        s.norm = RMSNorm(d); s.loops = loops; s.k = k
        for n, p in s.named_parameters():
            if p.dim() == 2: nn.init.normal_(p, std=0.02)
            # residual outputs are scaled by the number of times they are ADDED (k*L), not stored
            if n.endswith('o.weight') or n.endswith('down.weight'):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * k * loops))
        hd = d // h
        f = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        t = torch.outer(torch.arange(max_len).float(), f)
        s.register_buffer('cos', t.cos(), persistent=False); s.register_buffer('sin', t.sin(), persistent=False)
    def forward(s, x, loops=None):
        T = x.shape[1]; h = s.emb(x); cos, sin = s.cos[:T], s.sin[:T]
        for _ in range(loops or s.loops):          # <-- the whole idea is this one line
            for b in s.blocks: h = b(h, cos, sin)
        return F.linear(s.norm(h), s.emb.weight)
    def counts(s):
        tot = sum(p.numel() for p in s.parameters()); e = s.emb.weight.numel()
        return tot, tot - e
