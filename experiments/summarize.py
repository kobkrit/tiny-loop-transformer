import json,glob,re,collections,statistics as st,math,sys
R={}
for f in sorted(glob.glob('results/*.json')):
    R[f.split('/')[-1][:-5]]=json.load(open(f))
def ms(v): 
    return f"{st.mean(v)*100:5.1f} sd {st.stdev(v)*100 if len(v)>1 else float('nan'):4.1f} ["+", ".join(f"{x*100:.1f}" for x in v)+"]"
print("== CHASE")
C=collections.defaultdict(dict)
for n,r in R.items():
    m=re.match(r'chase_(\d+x\d+)_d128_s(\d)$',n)
    if m: C[m[1]][int(m[2])]=r
order=['1x1','2x1','4x1','8x1','16x1','2x2','2x4','4x2','1x8','2x8']
for c in order:
    rs=[C[c][s] for s in sorted(C[c])]
    print(f"{c:5s} layers_params {rs[0]['params_layers']:>9,} eff {rs[0]['eff_depth']:>2} n={len(rs)} acc {ms([r['final']['acc'] for r in rs])} train_s {st.mean([r['train_s'] for r in rs]):.0f}")
print("-- per hop mean")
for c in order:
    ph=[r['final']['per_hop'] for r in C[c].values()]
    k=sorted(ph[0],key=lambda x:int(x)) if isinstance(ph[0],dict) else range(len(ph[0]))
    print(f"{c:5s}"," ".join(f"{st.mean([p[i] for p in ph])*100:5.1f}" for i in k))
print("-- at_loops")
for c in ['2x1','2x2','2x4','4x2','1x8','2x8']:
    al=[r.get('at_loops') for r in C[c].values()]
    print(c, [ {k:(round(v['acc'],3) if isinstance(v,dict) else v) for k,v in (a or {}).items()} for a in al])
print("== FACTS")
for c in ['2x1','2x4','4x1','8x1']:
    rs=[R[k] for k in sorted(R) if k.startswith(f'facts_{c}_')]
    print(c,rs[0]['params_total'],rs[0]['params_layers'],[r['final'] for r in rs])
print("== LM")
for c in ['2x1','2x4','4x1','4x2','8x1']:
    r=R[f'lm_{c}_d192_s0']; print(c,{k:v for k,v in r.items() if k not in('args','curve')})
print("== RETRO")
for n in sorted(R):
    if n.startswith('retro'):
        r=R[n]; print(n,'runs',r.get('layer_runs'),'final',[round(x,3) for x in r['final']],'mean',round(st.mean(r['final']),4),'by_passes',{k:round(st.mean(v),3) if isinstance(v,list) else v for k,v in (r.get('by_passes') or {}).items()})
for n in ('retro_p1_s0','chase_2x4_d128_s0','facts_2x4_d128_s0','lm_2x4_d192_s0'):
    print(n, list(R[n].keys()), R[n]['args'])
