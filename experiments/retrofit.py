"""Put a loop into an existing small model: SmolLM2-135M (30 layers). Layers [a,b) run `passes` times.
Extra passes are written back through a per-token gate that starts at 0, so before training the looped model
gives exactly the same answers as the original. Then both are fine-tuned on the same data."""
import argparse, json, math, time, os, random, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
p = argparse.ArgumentParser()
p.add_argument('--passes', type=int, default=1); p.add_argument('--a', type=int, default=8); p.add_argument('--b', type=int, default=24)
p.add_argument('--steps', type=int, default=600); p.add_argument('--bs', type=int, default=24); p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--seed', type=int, default=0); p.add_argument('--hops', type=int, default=6); p.add_argument('--tag', default='')
a = p.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'; torch.set_num_threads(1); torch.manual_seed(a.seed)
NAMES = "Anna Ben Carl Dan Emma Frank Grace Henry Ivan Jack Kate Leo Mary Nick Paul Rose Sam Tom Adam Lucy Peter Alice David Susan Maria Linda Mark John Jane Bob".split()
tok = AutoTokenizer.from_pretrained('../work/smol'); M = 10; Q = 4
nid = {n: tok.encode(' ' + n)[0] for n in NAMES}; NID = torch.tensor([nid[n] for n in NAMES], device=dev)
BOSS = tok.encode("'s boss is"); DOT = tok.encode('.')[0]; WHO = tok.encode("\nWho is"); THE = tok.encode(" the boss of"); QA = tok.encode("? Answer:")
def example(r, kmax, fixed=None):
    ppl = r.sample(NAMES, M); nxt = {ppl[i]: ppl[(i + 1) % M] for i in range(M)}; order = r.sample(ppl, M)
    ids = []; ans = []
    for n in order: ids += [nid[n]] + BOSS + [nid[nxt[n]], DOT]
    for _ in range(Q):
        s = r.choice(ppl); h = fixed or r.randint(1, kmax); c = s
        for _ in range(h): c = nxt[c]
        ids += WHO + THE * h + [nid[s]] + QA; ans.append((len(ids) - 1, NAMES.index(c), h)); ids += [nid[c], DOT]
    return ids, ans
def batch(r, B, kmax, fixed=None):
    ex = [example(r, kmax, fixed) for _ in range(B)]; T = max(len(e[0]) for e in ex)
    x = torch.zeros(B, T, dtype=torch.long)
    for i, (ids, _) in enumerate(ex): x[i, :len(ids)] = torch.tensor(ids)
    rows = torch.tensor([i for i, e in enumerate(ex) for _ in e[1]]); pos = torch.tensor([q[0] for e in ex for q in e[1]])
    y = torch.tensor([q[1] for e in ex for q in e[1]]); hop = torch.tensor([q[2] for e in ex for q in e[1]])
    return x.to(dev), rows.to(dev), pos.to(dev), y.to(dev), hop
base = AutoModelForCausalLM.from_pretrained('../work/smol', dtype=torch.float32, attn_implementation='sdpa').to(dev)
core = base.model
class Looped(nn.Module):
    def __init__(s):
        super().__init__(); s.core = core; d = base.config.hidden_size
        s.gates = nn.ModuleList([nn.Linear(d, 1) for _ in range(a.passes - 1)])
        for g in s.gates: nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)
        s.norms = nn.ModuleList([nn.RMSNorm(d, elementwise_affine=False) for _ in range(a.passes - 1)])
    def forward(s, x, passes=None):
        passes = passes or a.passes; h = core.embed_tokens(x); pid = torch.arange(x.shape[1], device=dev)[None]
        pe = core.rotary_emb(h, position_ids=pid)
        run = lambda h, i: (lambda o: o[0] if isinstance(o, tuple) else o)(core.layers[i](h, attention_mask=None, position_embeddings=pe, position_ids=pid))
        for i in range(0, a.a): h = run(h, i)
        for t in range(passes):
            f = h
            for i in range(a.a, a.b): f = run(f, i)
            h = f if t == 0 else h + torch.tanh(s.gates[t - 1](s.norms[t - 1](h))) * (f - h)
        for i in range(a.b, len(core.layers)): h = run(h, i)
        return core.norm(h)
m = Looped(); W = core.embed_tokens.weight
m.gates.to(dev)
if dev == 'cuda' and os.environ.get('GPU_MEM_FRACTION'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_MEM_FRACTION']))   # we used 0.19 on a shared H100
# sanity: equals the untouched HF model before training
with torch.no_grad():
    x = batch(random.Random(5), 2, 3)[0]; d0 = (F.linear(m(x), W) - base(x).logits).abs().max().item(); print('max logit difference vs original before training:', d0)
params = [q for q in base.parameters()] + list(m.gates.parameters()); seen = set(); params = [q for q in params if not (id(q) in seen or seen.add(id(q)))]
opt = torch.optim.AdamW([{'params': list(base.parameters()), 'lr': a.lr, 'm': 1.0}, {'params': list(m.gates.parameters()), 'lr': 1e-3, 'm': 5.0}] if a.passes > 1 else [{'params': list(base.parameters()), 'lr': a.lr, 'm': 1.0}], betas=(0.9, 0.98), weight_decay=0.01)
warm = 50; sched = lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
def logits(x, rows, pos, passes=None):
    with torch.autocast(dev, dtype=torch.bfloat16): h = m(x, passes)
    return F.linear(h[rows, pos].float(), W[NID].float())     # choose among the 30 names
@torch.no_grad()
def ev(n=6, passes=None):
    out = []
    for h in range(1, a.hops + 1):
        r = random.Random(777 + h); ok = ct = 0
        for _ in range(n):
            x, rows, pos, y, _ = batch(r, 32, a.hops, h); ok += (logits(x, rows, pos, passes).argmax(-1) == y).sum().item(); ct += len(y)
        out.append(round(ok / ct, 4))
    return out
name = f'retro_p{a.passes}_s{a.seed}{a.tag}'; before = ev(); print(name, 'before training', before, flush=True)
r = random.Random(a.seed); t0 = time.time(); curve = []
for s in range(a.steps):
    for g in opt.param_groups: g['lr'] = a.lr * g['m'] * sched(s)
    kmax = min(a.hops, 1 + int(a.hops * s / (0.5 * a.steps)))
    x, rows, pos, y, _ = batch(r, a.bs, kmax)
    loss = F.cross_entropy(logits(x, rows, pos), y)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    if s % (a.steps // 10) == 0 or s == a.steps - 1:
        e = ev(2); curve.append((s, round(loss.item(), 4), e)); print(name, s, f'loss {loss.item():.3f}', e, f'{time.time()-t0:.0f}s', flush=True)
train_s = time.time() - t0; final = ev(12)
g = [[round(torch.tanh(q.bias).item(), 4)] for q in m.gates]
json.dump(dict(name=name, args=vars(a), params_total=sum(q.numel() for q in base.parameters()), gate_params=sum(q.numel() for q in m.gates.parameters()),
    layer_runs=30 + (a.passes - 1) * (a.b - a.a), before=before, final=final, curve=curve, train_s=round(train_s, 1),
    by_passes={k: ev(4, k) for k in range(1, a.passes + 1)}), open(f'results/{name}.json', 'w'), indent=1)
print('DONE', name, final, f'{train_s:.0f}s', flush=True)
