"""Real text: tiny GPT on TinyStories, k x L versus k x 1 and (kL) x 1. Same data order for every model."""
import argparse, json, math, time, os, numpy as np, torch, torch.nn.functional as F
from looplm import LoopLM
p = argparse.ArgumentParser()
p.add_argument('--k', type=int); p.add_argument('--L', type=int, default=1); p.add_argument('--d', type=int, default=192)
p.add_argument('--h', type=int, default=6); p.add_argument('--steps', type=int, default=3000); p.add_argument('--bs', type=int, default=64)
p.add_argument('--T', type=int, default=256); p.add_argument('--lr', type=float, default=2e-3); p.add_argument('--seed', type=int, default=0)
p.add_argument('--tag', default='')
a = p.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'; torch.set_num_threads(1); torch.manual_seed(a.seed)
D = '../work/data/'; tr = np.load(D + 'train.npy', mmap_mode='r'); va = np.load(D + 'val.npy')

if dev == 'cuda' and os.environ.get('GPU_MEM_FRACTION'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_MEM_FRACTION']))   # we used 0.19 on a shared H100
m = LoopLM(4096, a.d, a.h, a.k, a.L).to(dev); tot, layer = m.counts()
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
warm = 200; sched = lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
rng = np.random.default_rng(7)                       # identical batches for every model
name = f'lm_{a.k}x{a.L}_d{a.d}_s{a.seed}{a.tag}'
def get(arr, idx): return torch.from_numpy(np.stack([arr[i:i + a.T + 1] for i in idx]).astype(np.int64)).to(dev)
vi = np.random.default_rng(1).integers(0, len(va) - a.T - 1, 1024)
@torch.no_grad()
def ev(loops):
    t = 0.0
    for i in range(0, len(vi), 64):
        x = get(va, vi[i:i + 64])
        with torch.autocast(dev, dtype=torch.bfloat16): lo = m(x[:, :-1], loops)
        t += F.cross_entropy(lo.float().flatten(0, 1), x[:, 1:].flatten(), reduction='sum').item()
    return t / (len(vi) * a.T)
t0 = time.time(); curve = []
for s in range(a.steps):
    for g in opt.param_groups: g['lr'] = a.lr * sched(s)
    x = get(tr, rng.integers(0, len(tr) - a.T - 1, a.bs))
    with torch.autocast(dev, dtype=torch.bfloat16): lo = m(x[:, :-1])
    loss = F.cross_entropy(lo.float().flatten(0, 1), x[:, 1:].flatten())
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if s % (a.steps // 10) == 0 or s == a.steps - 1:
        v = ev(a.L); curve.append((s, round(v, 4))); print(name, s, f'train {loss.item():.3f} val {v:.4f} {time.time()-t0:.0f}s', flush=True)
train_s = time.time() - t0
at = {t: round(ev(t), 4) for t in (sorted({1, 2, 3, 4, 6, 8, a.L}) if a.L > 1 else [1])}
json.dump(dict(name=name, args=vars(a), params_total=tot, params_layers=layer, eff_depth=a.k * a.L, val=at[a.L],
  ppl=math.exp(at[a.L]), at_loops=at, curve=curve, train_s=round(train_s, 1)), open(f'results/{name}.json', 'w'), indent=1)
torch.save(m.state_dict(), f'../work/{name}.pt'); print('DONE', name, tot, layer, at, f'{train_s:.0f}s', flush=True)
