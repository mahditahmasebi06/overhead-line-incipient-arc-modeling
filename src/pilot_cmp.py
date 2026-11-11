import json, sys, numpy as np
def load(t):
    try: return {json.loads(l)['file']: json.loads(l) for l in open(f'results/fits_{t}.jsonl')}
    except FileNotFoundError: return {}
ref = {}
for t in ['final', 'seed1', 'seed2', 'seed3', 'seed4']:
    for f, r in load(t).items():
        if 'J' in r and (f not in ref or r['J'] < ref[f]['J']): ref[f] = r
f0 = load('final')
for tag in sys.argv[1:]:
    a = load(tag); rows = []
    for f, r in a.items():
        if 'J' not in r: continue
        b = ref[f]; z = f0[f]
        rows.append((f, 'G' if r['ground'] else 'P', z['J'], b['J'], r['J'], b['EI_i'], r['EI_i'], b['EI_q'], r['EI_q'], b['EI_dv'], r['EI_dv'], b.get('EI_u0', np.nan), r.get('EI_u0', np.nan)))
    if not rows: continue
    R = np.array([x[2:] for x in rows], float)
    print(f'== {tag}: n={len(rows)}')
    for x in rows: print('  %4d %s J seed0 %.3f best5 %.3f new %.3f | EIi %.2f->%.2f EIq %.2f->%.2f EIdv %.2f->%.2f EIu0 %.2f->%.2f' % x)
    for L in ('P', 'G'):
        m = np.array([x[1] == L for x in rows])
        if m.any():
            r = R[m]; print(f'  {L}: median J best5 {np.median(r[:,1]):.3f} new {np.median(r[:,2]):.3f} | EI_i {np.median(r[:,3]):.2f}->{np.median(r[:,4]):.2f} EI_q {np.median(r[:,5]):.2f}->{np.median(r[:,6]):.2f} EI_dv {np.median(r[:,7]):.2f}->{np.median(r[:,8]):.2f} EI_u0 {np.nanmedian(r[:,9]):.2f}->{np.nanmedian(r[:,10]):.2f}; new<best5-0.02: {(r[:,2] < r[:,1]-0.02).sum()}/{m.sum()}')
