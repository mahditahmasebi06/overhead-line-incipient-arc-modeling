"""Fig. 4: measured vs identified outputs, one record per subtype (record closest to the subtype-median EI_q)."""
import sys, json; sys.path.insert(0, __file__.rsplit('/', 1)[0]); import numpy as np, pandas as pd, fit as F
import figstyle as S
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
S.setup()
df = pd.read_csv('results/fit_summary.csv'); X = np.load('data/raw.npz')['X']
recs = {json.loads(l)['file']: json.loads(l) for l in open('results/fits_final.jsonl')}
pick = []
for s in range(4):
    g = df[df['sub'] == s]; pick.append(int(g.iloc[(g.EI_q - g.EI_q.median()).abs().argmin()].file))
names = {0: 'SIF, subtype 0', 1: 'SIF, subtype 1', 2: 'MIF, subtype 2', 3: 'MIF, subtype 3'}
fig = plt.figure(figsize=(S.COL2, 4.55))
gs = GridSpec(4, 6, figure=fig, hspace=.8, wspace=.62, left=.065, right=.995, top=.94, bottom=.13)
for r, f in enumerate(pick):
    rec = recs[f]; ev = F.prepare(X[f - 1]); m, (io, vo, u0) = F.evaluate(ev, np.array(rec['theta']))
    n0 = ev['n0']; t = (np.arange(len(ev['i_m'])) - n0) / 4.096
    o = ev['org']; lo = ev['n_start']; hi = min(len(t), o + (max(ev['cycles']) + 2) * 82); w = slice(lo, hi)
    if ev['ground']:
        axs = [fig.add_subplot(gs[r, 0:2]), fig.add_subplot(gs[r, 2:4]), fig.add_subplot(gs[r, 4:6])]
    else:
        axs = [fig.add_subplot(gs[r, 0:3]), fig.add_subplot(gs[r, 3:6])]
    sig = [(ev['i_m'], io, r'$i$ (A)', f"EI$_i$ = {m['EI_i']:.2f}   EI$_q$ = {m['EI_q']:.2f}"),
           (ev['dv_m'], vo, r'$\Delta v$ (p.u.)', f"EI$_{{dv}}$ = {m['EI_dv']:.2f}   EI$_v$ = {m['EI_v']:.2f}")]
    if ev['ground']:
        sig.append((ev['u0'], u0, r'$u_0$ (p.u.)', f"EI$_{{u0}}$ = {m['EI_u0']:.2f}"))
    for k, (a, (meas, mod, lab, eis)) in enumerate(zip(axs, sig)):
        for c in ev['cycles']:
            a.axvspan((o + c * 82 - n0) / 4.096, (o + c * 82 + 82 - n0) / 4.096, color=S.SHADE, lw=0, zorder=0)
        for tr in ev['triggers']:
            a.axvline((tr - n0) / 4.096, color=S.MARK, ls=(0, (1.5, 1.5)), lw=.8)
        a.plot(t[w], meas[w], color=S.INK, lw=.75)
        a.plot(t[w], mod[w], color=S.MODEL, lw=.95)
        a.set_xlim(t[lo], t[hi - 1])
        a.set_ylabel(lab, labelpad=1)
        a.text(1, 1.02, eis, transform=a.transAxes, ha='right', va='bottom', fontsize=7)
        if r == 3: a.set_xlabel('time from onset (ms)')
    loop = 'ground loop' if ev['ground'] else 'phase-to-phase loop'
    axs[0].text(-.09 if ev['ground'] else -.06, 1.2, f"({'abcd'[r]}) {names[rec['sub']]} – record {f}, {loop}", transform=axs[0].transAxes,
                fontsize=8, ha='left', va='bottom', weight='bold')
h = [Line2D([], [], color=S.INK, lw=1.2), Line2D([], [], color=S.MODEL, lw=1.4), Patch(color=S.SHADE),
     Line2D([], [], color=S.MARK, ls=(0, (1.5, 1.5)), lw=1)]
fig.legend(h, ['measured', 'NE-HDA (identified)', 'evaluated (active) cycles', 'exogenous re-breakdown'],
           loc='lower center', ncol=4, bbox_to_anchor=(.5, 0), columnspacing=1.6)
S.save(fig, 'fig_fits')
print(pick)
