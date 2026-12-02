"""Data for the three tasks. Every batch of the reasoning task is generated fresh, so it cannot be memorised."""
import torch

class Chase:
    """Follow the arrows. A random map of N nodes is listed as shuffled arrows (one token per 'from -> to'),
    then questions 'start at node s, take h steps: where are you?' (one token each). The map is new in every
    example, so there is nothing to memorise: the model must chain h look-ups inside one forward pass."""
    def __init__(s, N=16, K=8, Q=16):
        s.N, s.K, s.Q = N, K, Q; s.qoff = N * N; s.aoff = N * N + N * K; s.vocab = s.aoff + N
    def batch(s, B, dev, gen, kmax=None):
        N, K, Q = s.N, s.K, s.Q; kmax = kmax or K
        # one random cycle through all N nodes, so h steps never shortcut for h < N
        perm = torch.rand(B, N, device=dev, generator=gen).argsort(1)
        nxt = torch.empty_like(perm).scatter_(1, perm, perm.roll(-1, 1))
        order = torch.rand(B, N, device=dev, generator=gen).argsort(1)
        pairs = order * N + nxt.gather(1, order)
        st = torch.randint(0, N, (B, Q), device=dev, generator=gen)
        hop = torch.randint(1, kmax + 1, (B, Q), device=dev, generator=gen)
        cur = st.clone(); ans = torch.zeros_like(st)
        for i in range(1, K + 1):
            cur = nxt.gather(1, cur); ans = torch.where(hop == i, cur, ans)
        x = torch.cat([pairs, s.qoff + st * K + hop - 1], 1)
        return x, torch.arange(N, N + Q, device=dev), s.aoff + ans, hop

class Facts:
    """Memory test. P invented people, each a unique (first, last) name with 5 random attributes out of 64.
    30 bits of pure noise per person: the only way to answer is to have stored it."""
    def __init__(s, P=30000, dev='cpu', seed=123):
        g = torch.Generator().manual_seed(seed)
        ids = torch.randperm(256 * 256, generator=g)[:P]
        a = torch.randint(0, 64, (P, 5), generator=g)
        s.x = torch.cat([(ids // 256)[:, None], 256 + (ids % 256)[:, None], 512 + a + 64 * torch.arange(5)], 1).to(dev)
        s.P, s.vocab = P, 512 + 320
    def batch(s, B, dev, gen):
        return s.x[torch.randint(0, s.P, (B,), device=dev, generator=gen)]
