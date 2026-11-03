"""Fig. 2: modelling, identification and validation workflow."""
import sys; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import figstyle as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
S.setup()
fig, ax = plt.subplots(figsize=(S.COL2, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 41); ax.axis('off')


def box(x, y, w, h, n, title, lines, hot=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2,rounding_size=1.0',
                                lw=1.1 if hot else .6, ec=S.MODEL if hot else '#8a8a8a', fc='#e9f1f9' if hot else 'white'))
    ax.text(x + 1.4, y + h - 2.0, n, ha='left', va='top', fontsize=8, weight='bold', color=S.MODEL if hot else S.MUTED)
    ax.text(x + 4.6, y + h - 2.0, title, ha='left', va='top', fontsize=8, weight='bold')
    for k, l in enumerate(lines):
        ax.text(x + 1.6, y + h - 6.4 - 3.05 * k, l, ha='left', va='top', fontsize=6.8)


def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=.8, color=S.MUTED, shrinkA=0, shrinkB=0, mutation_scale=8))


W, H = 22.6, 17.6
top, bot = 22.2, 1.2
xs = [.6, 25.7, 50.8, 75.9]
box(xs[0], top, W, H, '1', 'Field records', ['82 SIF/MIF events, 69 clusters', '4096 Hz, 320-ms records', r'$i_a,i_b,i_c,i_n$; $v_a,v_b,v_c$', 'per-phase p.u. normalization'])
box(xs[1], top, W, H, '2', 'Pre-processing', ['onset: superimposed currents', 'pre-fault LS fit over 2 cycles', r'$\rightarrow e(t)$, $i$, $\Delta v$, $u_0$, triggers', 'ground / phase-phase loop'])
box(xs[2], top, W, H, '3', 'NE-HDA simulation', ['breakdown, Mayr arc,', 'extinction, dielectric recovery', r'$R,L,C_p$; $C_0\parallel\kappa\parallel G$; CT', r'backward Euler, $h=15.3\,\mu$s'], hot=True)
box(xs[3], top, W, H, '4', 'Identification', ['differential evolution', r'seeds from data: $LC_p$, $C_0$, $\kappa$', r'$J$: EI$_i$, EI$_q$, EI$_{dv}$ (+EI$_{u0}$)', 'best of 3 runs per record'], hot=True)
box(xs[3], bot, W, H, '5', 'Identified model', ['16 (ground) / 12 (ph-ph)', 'constant over the event', r'$\kappa$: isolated / compensated', 'free run between breakdowns'])
box(xs[2], bot, W, H, '6', 'Evaluation', [r'literature: EI$_i$, EI$_v$, EI$_{h1}$, $R^2$', r'proposed: EI$_q$, EI$_{dv}$, EI$_{u0}$', 'per active 82-sample cycle', 'cluster-bootstrap CIs'])
box(xs[1], bot, W, H, '7', 'Identifiability', ['mechanism ablation', 'classical arc models', r'blind recovery, $J$ slices', '5 optimizer seeds'])
box(xs[0], bot, W, H, '8', 'Stochastic generator', ['AIC-selected marginals', 'Gaussian copula on ranks', 'bootstrapped breakdown times', 'held-out two-sample KS'])
for k in range(3):
    arrow(xs[k] + W + .5, top + H / 2, xs[k + 1] - .5, top + H / 2)
    arrow(xs[k + 1] - .5, bot + H / 2, xs[k] + W + .5, bot + H / 2)
arrow(xs[3] + W / 2, top - .5, xs[3] + W / 2, bot + H + .5)
S.save(fig, 'fig_flow', bbox_inches='tight', pad_inches=.02)
