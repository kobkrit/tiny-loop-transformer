import argparse, json, math, time, os, torch, torch.nn.functional as F
from looplm import LoopLM
from tasks import Chase, Facts
p = argparse.ArgumentParser()
p.add_argument('--task'); p.add_argument('--k', type=int); p.add_argument('--L', type=int, default=1)
p.add_argument('--d', type=int, default=128); p.add_argument('--h', type=int, default=4)
p.add_argument('--steps', type=int, default=6000); p.add_argument('--bs', type=int, default=256)
p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--seed', type=int, default=0)
p.add_argument('--randL', action='store_true', help='train with a random loop count 1..L each step')
p.add_argument('--P', type=int, default=60000); p.add_argument('--K', type=int, default=8)
p.add_argument('--wd', type=float, default=0.01); p.add_argument('--fp32', action='store_true', help='no bf16 autocast (Mac vs server check)'); p.add_argument('--tag', default=''); p.add_argument('--save', action='store_true')
a = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'; torch.set_num_threads(1); torch.manual_seed(a.seed); gen = torch.Generator(device=dev).manual_seed(1000 + a.seed)

if dev == 'cuda' and os.environ.get('GPU_MEM_FRACTION'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_MEM_FRACTION']))   # we used 0.19 on a shared H100
task = Chase(K=a.K) if a.task == 'chase' else Facts(a.P, dev)
m = LoopLM(task.vocab, a.d, a.h, a.k, a.L).to(dev); tot, layer = m.counts()
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd)
warm = min(500, a.steps // 10)
sched = lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
name = f'{a.task}_{a.k}x{a.L}{"r" if a.randL else ""}_d{a.d}_s{a.seed}{a.tag}'
rng = __import__('random').Random(a.seed)

def step_loss(loops, s):
    if a.task == 'chase':
        # same easy-to-hard schedule for every model: 1 step first, all K lengths from 50% of training on
        kmax = min(a.K, 1 + int(a.K * s / (0.5 * a.steps)))
        x, pos, y, _ = task.batch(a.bs, dev, gen, kmax)
        return F.cross_entropy(m(x, loops)[:, pos].float().flatten(0, 1), y.flatten())
    x = task.batch(a.bs, dev, gen); lo = m(x[:, :-1], loops)[:, 1:].float()
    return F.cross_entropy(lo.flatten(0, 1), x[:, 2:].flatten())

@torch.no_grad()
def evaluate(loops, n=16):
    if a.task == 'chase':
        g = torch.Generator(device=dev).manual_seed(99); ok = torch.zeros(a.K + 1); ct = torch.zeros(a.K + 1)
        for _ in range(n):
            x, pos, y, hop = task.batch(256, dev, g)
            c = (m(x, loops)[:, pos].argmax(-1) == y).cpu(); hop = hop.cpu()
            for i in range(1, a.K + 1): ok[i] += c[hop == i].sum(); ct[i] += (hop == i).sum()
        ph = (ok[1:] / ct[1:]).tolist()
        return dict(acc=float(ok.sum() / ct.sum()), per_hop=[round(v, 4) for v in ph])
    ok = 0; bits = 0.0
    for i in range(0, task.P, 4096):
        x = task.x[i:i + 4096]; lo = m(x[:, :-1], loops)[:, 1:].float(); y = x[:, 2:]
        ok += (lo.argmax(-1) == y).sum().item()
        ce = F.cross_entropy(lo.flatten(0, 1), y.flatten(), reduction='sum').item()
        bits += y.numel() * 6 - ce / math.log(2)
    return dict(acc=ok / (task.P * 5), bits=bits, bits_per_layer_param=bits / layer, bits_per_param=bits / tot)

t0 = time.time(); curve = []
for s in range(a.steps):
    for g in opt.param_groups: g['lr'] = a.lr * sched(s)
    L = rng.randint(1, a.L) if a.randL else a.L
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=not a.fp32): loss = step_loss(L, s)
    opt.zero_grad(set_to_none=True); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if s % max(1, a.steps // 10) == 0 or s == a.steps - 1:
        e = evaluate(a.L, 4); curve.append((s, round(loss.item(), 4), round(e['acc'], 4)))
        print(name, s, f'loss {loss.item():.3f} acc {e["acc"]:.3f} {time.time()-t0:.0f}s', flush=True)
        if not math.isfinite(loss.item()): print('DIVERGED'); break
train_s = time.time() - t0
at = {t: evaluate(t) for t in (sorted({1, 2, 3, 4, 6, 8, 12, 16, a.L}) if a.L > 1 else [1])}
res = dict(name=name, args=vars(a), params_total=tot, params_layers=layer, eff_depth=a.k * a.L,
           final=at[a.L], at_loops=at, curve=curve, train_s=round(train_s, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
json.dump(res, open(f'{out}/{name}.json', 'w'), indent=1)
if a.save: torch.save(m.state_dict(), f'{out}/{name}.pt')
print('DONE', name, tot, layer, res['final'], f'{train_s:.0f}s', flush=True)
