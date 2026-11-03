"""Fig. 1: four field scenarios (one per subtype) - phase/neutral currents and normalised voltages with u0."""
import sys; sys.path.insert(0, __file__.rsplit('/', 1)[0]); import numpy as np, events as E
import figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S.setup()
d = np.load('data/raw.npz'); X = d['X']
cases = [(27, 'a', 'SIF, subtype 0', 'phase-to-phase strike, ringing', (-15, 55)),
         (94, 'b', 'SIF, subtype 1', 'ground strike, compensated', (-15, 95)),
         (74, 'c', 'MIF, subtype 2', 'phase-to-phase arc, 2.5 cycles', (-15, 70)),
         (3, 'd', 'MIF, subtype 3', 'intermittent arcing ground', (-60, 255))]
fig, ax = plt.subplots(2, 4, figsize=(S.COL2, 3.15), sharex='col')
for c, (f, let, title, sub, xl) in enumerate(cases):
    x = X[f - 1].astype(float); ev = E.extract(X[f - 1])
    t = (np.arange(len(x)) - ev['n0']) / E.FS * 1000
    for k, nm in enumerate('abc'):
        ax[0, c].plot(t, x[:, k], color=S.PHASE[nm], lw=.7)
        ax[1, c].plot(t, ev['Vn'][:, k], color=S.PHASE[nm], lw=.6)
    ax[0, c].plot(t, x[:, 3], color=S.INK, lw=.9)
    ax[1, c].plot(t, ev['Vn'].mean(1), color=S.INK, lw=1.0)
    ax[0, c].set_title(f'({let}) {title}\n{sub}', loc='left', fontsize=7.5, linespacing=1.15)
    ax[1, c].set_xlabel('time from onset (ms)'); ax[1, c].set_xlim(*xl)
    for a in ax[:, c]:
        a.axvline(0, color=S.MUTED, ls=(0, (2, 2)), lw=.5)
        a.axhline(0, color=S.GRID, lw=.4, zorder=0)
ax[0, 0].set_ylabel('current (A)'); ax[1, 0].set_ylabel('voltage (p.u.)')
h = [Line2D([], [], color=S.PHASE[p], lw=1.2) for p in 'abc'] + [Line2D([], [], color=S.INK, lw=1.4),
                                                                   Line2D([], [], color=S.MUTED, ls=(0, (2, 2)), lw=.8)]
fig.legend(h, ['phase a', 'phase b', 'phase c', r'neutral $i_n$ (top), $u_0$ (bottom)', 'detected onset'],
           loc='lower center', ncol=5, bbox_to_anchor=(.5, -.005), columnspacing=1.4)
fig.align_ylabels(ax[:, 0])
plt.tight_layout(pad=.3, w_pad=.6, h_pad=.4, rect=(0, .06, 1, 1))
S.save(fig, 'fig_data')
