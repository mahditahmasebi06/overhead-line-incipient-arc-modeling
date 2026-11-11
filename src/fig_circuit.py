"""Superimposed equivalent circuit of the network-embedded arc model drawn with standard element symbols."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
S.setup()
fig, ax = plt.subplots(figsize=(S.COL1, 4.6))
ax.set_xlim(-.15, 8.15); ax.set_ylim(-4.0, 4.55); ax.set_aspect('equal'); ax.axis('off')
LW = .9; C = S.INK


def line(xs, ys, **k):
    ax.plot(xs, ys, color=k.pop('color', C), lw=k.pop('lw', LW), solid_capstyle='round', **k)


def frame(p1, p2):
    p1, p2 = np.array(p1, float), np.array(p2, float); d = p2 - p1; L = np.hypot(*d); u = d / L; n = np.array([-u[1], u[0]])
    return lambda s, w: p1 + s * d + w * n, L


def resistor(p1, p2, amp=.13, **k):
    f, L = frame(p1, p2); s = [0, .2] + list(np.linspace(.25, .75, 7)) + [.8, 1]
    w = [0, 0] + [amp * (-1) ** j for j in range(7)] + [0, 0]; w[2] = amp; w[-3] = -amp
    s = [0, .2, .233] + list(np.linspace(.283, .717, 6)) + [.767, .8, 1]
    w = [0, 0] + [amp * (-1) ** j for j in range(8)] + [0, 0]
    pts = np.array([f(a, b) for a, b in zip(s, w)]); line(pts[:, 0], pts[:, 1], **k)


def inductor(p1, p2, n=4, r=.11, **k):
    f, L = frame(p1, p2); a0, a1 = .2, .8; seg = (a1 - a0) / n
    line(*np.array([f(0, 0), f(a0, 0)]).T, **k); line(*np.array([f(a1, 0), f(1, 0)]).T, **k)
    for j in range(n):
        th = np.linspace(np.pi, 0, 20); s = a0 + seg * (j + .5) + seg / 2 * np.cos(th); w = r * np.sin(th) * 1.6
        pts = np.array([f(a, b) for a, b in zip(s, w)]); line(pts[:, 0], pts[:, 1], **k)


def capacitor(p1, p2, wp=.24, gap=.07, **k):
    f, L = frame(p1, p2); g = gap / L
    line(*np.array([f(0, 0), f(.5 - g, 0)]).T, **k); line(*np.array([f(.5 + g, 0), f(1, 0)]).T, **k)
    for s in (.5 - g, .5 + g):
        line(*np.array([f(s, -wp), f(s, wp)]).T, lw=1.3)


def ground(x, y):
    for j, w in enumerate((.22, .14, .06)):
        line([x - w, x + w], [y - .09 * j, y - .09 * j], lw=.9)


def dot(x, y):
    ax.add_patch(Circle((x, y), .055, color=C, zorder=5))


def T(x, y, s, **k):
    ax.text(x, y, s, fontsize=k.pop('fontsize', 7.5), ha=k.pop('ha', 'center'), va=k.pop('va', 'center'), **k)


yT, yN, yG = 3.3, 1.55, 0.0
# source side: bus and the share beta of the series impedance behind the recorder
line([.4, .4], [yG, yT]); dot(.4, yT); T(.12, 1.6, 'source side', fontsize=7, rotation=90)
line([.4, .55], [yT, yT]); ax.add_patch(Rectangle((.55, yT - .14), .6, .28, fill=False, lw=.9)); T(.85, yT + .38, r'$\beta Z$', fontsize=7)
line([1.15, 1.45], [yT, yT]); ax.add_patch(Circle((1.6, yT), .17, fill=False, lw=.9, ec=S.MODEL)); line([1.77, 2.25], [yT, yT])
# recorder: Rogowski coil (current) and capacitive divider (voltage)
ax.add_patch(Rectangle((1.3, yT - .5), .62, 1.02, fill=False, lw=.6, ls=(0, (2, 1.5)), ec=S.MODEL))
T(1.61, yT + .7, 'recorder', color=S.MODEL, fontsize=6.5)
# path between recorder and fault: (1-beta) Z
resistor((2.25, yT), (3.1, yT)); inductor((3.1, yT), (3.95, yT))
T(3.1, yT + .62, r'$(1-\beta)Z$', fontsize=7)
ax.add_patch(Rectangle((2.2, yT - .38), 1.8, .78, fill=False, lw=.6, ls=(0, (2, 1.5)), ec=S.MUTED))
T(3.1, yT - .55, 'recorder-to-fault path', fontsize=6, color=S.MUTED)
line([3.95, 5.6], [yT, yT]); dot(5.6, yT); T(5.6, yT + .3, r'$F$', fontsize=7)
FancyArrowPatch
ax.annotate('', xy=(4.95, yT + .02), xytext=(4.35, yT + .02), arrowprops=dict(arrowstyle='-|>', lw=.7, color=C, mutation_scale=7))
T(4.65, yT + .3, r'$i_s$')
# two parallel branches between F and N: local capacitance and the arc (closed during the arc intervals)
line([4.7, 7.0], [yT - .35, yT - .35]); line([5.6, 5.6], [yT, yT - .35])
capacitor((4.7, yT - .35), (4.7, yN + .25)); T(5.08, (yT + yN) / 2 - .02, r'$C_p$')
# gap branch at x = 7.0: switch, variable conductance, source e(t)
x = 7.0; ytop = yT - .35
line([x, x], [ytop, ytop - .18]); line([x, x + .25], [ytop - .18, ytop - .45], lw=1.0)   # switch blade
dot(x, ytop - .18); line([x, x], [ytop - .55, ytop - .7]); dot(x, ytop - .55)
T(x - .62, ytop - .36, r'$t\in\mathcal{A}$', fontsize=7, color=S.MODEL)
ax.add_patch(Rectangle((x - .14, ytop - 1.12), .28, .42, fill=False, lw=.9))
ax.annotate('', xy=(x + .26, ytop - .64), xytext=(x - .26, ytop - 1.18), arrowprops=dict(arrowstyle='-|>', lw=.7, color=S.MODEL, mutation_scale=6))
T(x - .52, ytop - .92, r'$g(t)$', fontsize=7, color=S.MODEL)
line([x, x], [ytop - 1.12, yN + .25])
line([4.7, x], [yN + .25, yN + .25]); line([5.85, 5.85], [yN + .25, yN]); dot(5.85, yN)
T(7.62, ytop - .78, 'arc', fontsize=7, rotation=90, color=S.MODEL)
T(6.1, yN - .02, r'$N$', fontsize=7)
ax.add_patch(Rectangle((4.4, yN + .12), 3.68, yT - yN - .3, fill=False, lw=.6, ls=(0, (2, 1.5)), ec=S.MODEL))
T(6.15, yT + .72, 'fault: arc during its intervals', fontsize=6.5, color=S.MODEL)
# zero-sequence return path: C0 || coil (tuned to resonance) || G between N and ground
line([5.85, 5.85], [yN, yN - .2]); line([3.75, 7.0], [yN - .2, yN - .2]); line([3.75, 7.0], [yG + .2, yG + .2])
capacitor((3.75, yN - .2), (3.75, yG + .2)); T(3.12, .62, r'$C_0$')
ax.annotate('', xy=(3.55, .98), xytext=(3.55, 1.28), arrowprops=dict(arrowstyle='-|>', lw=.6, color=C, mutation_scale=6))
T(3.18, 1.15, r'$i_{C0}$', fontsize=7)
inductor((5.0, yN - .2), (5.0, yG + .2)); T(4.42, .78, 'coil', fontsize=7)
resistor((6.4, yN - .2), (6.4, yG + .2)); T(6.75, .78, r'$G$')
line([5.0, 5.0], [yG + .2, yG]); line([.4, 5.0], [yG, yG]); ground(5.0, yG)
ax.add_patch(Rectangle((2.75, yG + .02), 5.15, yN - .3, fill=False, lw=.6, ls=(0, (2, 1.5)), ec=S.MUTED))
T(6.7, yG - .22, 'zero-sequence return path', fontsize=6, color=S.MUTED)
ax.annotate('', xy=(7.45, yN - .2), xytext=(7.45, yG + .2), arrowprops=dict(arrowstyle='-|>', lw=.6, color=S.MUTED, mutation_scale=6))
T(7.75, .78, r'$v_c$', color=S.MUTED)
# measured quantities
T(1.55, 2.42, r'$i_{\rm obs}=\mathcal{H}_{ct}\{i_s-\alpha\,i_{C0}\}$', ha='left', fontsize=6.5)
T(1.55, 2.07, r'$\Delta v=\mathcal{H}_{vd}\{v_r\}$', ha='left', fontsize=6.5)
T(1.55, 1.72, r'$u_0=\mathcal{H}_{vd}\{-v_c\}$', ha='left', fontsize=6.5)
T(4.1, -.55, r'P-F: $N$ tied to ground ($v_c\equiv0$)', fontsize=6.3, color=S.MUTED)
T(-.1, 4.42, '(a) arc on the monitored feeder: classes P-F and G', fontsize=7, ha='left', weight='bold')
# ---------------------------------------------------------------- (b) arc behind the recorder (class P-B)
T(-.1, -1.0, '(b) arc behind the recorder: class P-B', fontsize=7, ha='left', weight='bold')
yt, yb, yg = -1.8, -2.55, -3.4
line([.35, .35], [yg, yt]); line([.35, .5], [yt, yt]); ax.add_patch(Rectangle((.5, yt - .14), .6, .28, fill=False, lw=.9))
T(.8, yt + .36, r'$\beta Z$', fontsize=7); line([1.1, 1.5], [yt, yt])
line([1.5, 1.5], [yt + .08, yb - .08], lw=2.6); T(1.5, yt + .32, 'busbar', fontsize=6.3, color=S.MUTED)
capacitor((1.5, yb), (1.5, yg)); T(1.12, (yb + yg) / 2, r'$C_s$', fontsize=7); T(1.5, yb - .2, r'$w$', fontsize=6.5, ha='left')
# faulted feeder: (1-beta)Z, local capacitance and the arc
line([1.5, 2.35], [yt, yt]); resistor((2.35, yt), (3.15, yt)); inductor((3.15, yt), (3.95, yt)); T(3.15, yt + .5, r'$(1-\beta)Z$', fontsize=7)
line([3.95, 6.6], [yt, yt]); dot(5.0, yt); T(5.0, yt + .28, r'$F$', fontsize=7)
capacitor((5.0, yt), (5.0, yg)); T(4.65, (yt + yg) / 2 + .15, r'$C_p$', fontsize=7)
x = 6.6; line([x, x], [yt, yt - .15]); dot(x, yt - .15); line([x, x + .25], [yt - .15, yt - .42], lw=1.0); dot(x, yt - .52)
T(x + .78, yt - .3, r'$t\geq a_1$', fontsize=6.5, color=S.MODEL)
ax.add_patch(Rectangle((x - .14, yt - 1.1), .28, .42, fill=False, lw=.9)); line([x, x], [yt - .52, yt - .68])
ax.annotate('', xy=(x + .26, yt - .62), xytext=(x - .26, yt - 1.16), arrowprops=dict(arrowstyle='-|>', lw=.7, color=S.MODEL, mutation_scale=6))
T(x + .55, yt - .9, r'$g(t)$', fontsize=7, color=S.MODEL); line([x, x], [yt - 1.1, yg])
ax.add_patch(Rectangle((4.45, yg + .08), 3.6, yt - yg + .22, fill=False, lw=.6, ls=(0, (2, 1.5)), ec=S.MODEL))
T(7.5, yg + .3, 'faulted feeder', fontsize=6, color=S.MODEL)
# monitored feeder with the recorder: series R_l-L_l and capacitance C_l
line([1.5, 1.95], [yb, yb]); ax.add_patch(Circle((2.12, yb), .17, fill=False, lw=.9, ec=S.MODEL)); line([2.29, 2.7], [yb, yb])
T(2.12, yb + .36, 'recorder', fontsize=6.3, color=S.MODEL); dot(2.7, yb)
capacitor((2.7, yb), (2.7, yg)); T(2.38, (yb + yg) / 2 - .05, r'$C_l$', fontsize=7)
resistor((2.7, yb), (3.4, yb)); inductor((3.4, yb), (4.1, yb)); line([4.1, 4.1], [yb, yg]); T(3.4, yb + .32, r'$R_l,\ L_l$', fontsize=6.5)
T(3.5, yb - .5, 'monitored feeder', fontsize=6, color=S.MUTED)
line([.35, x], [yg, yg]); ground(2.0, yg)
T(-.05, yg - .45, r'$\Delta v=\mathcal{H}_{vd}\{w\}$, $i_{\rm obs}=$ current of the monitored feeder', fontsize=6.2, ha='left')
S.save(fig, 'fig_circuit', bbox_inches='tight', pad_inches=.02)
