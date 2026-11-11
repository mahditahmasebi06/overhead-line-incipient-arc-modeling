"""Fig. 1: field records and their arc intervals (one phase-to-phase and one ground loop of each kind)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fit as F, events as E, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
S.setup()
X = np.load(F.DATA)["X"]
PICK = [(75, "phase-to-phase, long arc"), (91, "phase-to-phase, short arcs"),
        (107, "ground, two arcs"), (4, "ground, repeated arcs")]
fig, axs = plt.subplots(2, 4, figsize=(S.COL2, 3.0), sharex="col",
                        gridspec_kw=dict(hspace=.14, wspace=.36, left=.062, right=.995, top=.92, bottom=.2))
for c, (f, name) in enumerate(PICK):
    ev = F.prepare(X[f - 1]); n0 = ev["arcs"][0][0]; t = (np.arange(len(ev["i_m"])) - n0) / 4.096
    lo = n0 - 25; hi = min(len(t), ev["arcs"][-1][1] + 60) if f != 4 else n0 + 190; w = slice(lo, hi)
    for r, ax in enumerate(axs[:, c]):
        for a, b in ev["arcs"]:
            ax.axvspan(t[a] - .12, t[b] + .12, color=S.SHADE, lw=0, zorder=0)
        if r == 0:
            if ev["ground"]:
                ax.plot(t[w], ev["i_raw"][w], color=S.MUTED, lw=.6, ls=(0, (2, 1.2)))
            ax.plot(t[w], ev["i_m"][w], color=S.INK, lw=.75)
            ax.axhline(ev["thr"], color=S.MARK, lw=.5, ls=(0, (1, 1.5))); ax.axhline(-ev["thr"], color=S.MARK, lw=.5, ls=(0, (1, 1.5)))
            ax.set_title(f"({'abcd'[c]}) record {f}: {name}", fontsize=6.8, pad=3, loc="left", x=-.12)
            if c == 0: ax.set_ylabel("fault current (A)")
        else:
            ax.plot(t[w], ev["v_m"][w], color=S.INK, lw=.75)
            ax.plot(t[w], ev["e"][w], color=S.MUTED, lw=.6, ls=(0, (2, 1.2)))
            if ev["ground"]: ax.plot(t[w], ev["u0"][w], color=S.MODEL, lw=.75)
            ax.set_xlabel("time (ms)")
            if c == 0: ax.set_ylabel("loop voltage (p.u.)")
        ax.set_xlim(t[lo], t[hi - 1])
h = [Line2D([], [], color=S.INK, lw=1.1), Line2D([], [], color=S.MUTED, lw=.9, ls=(0, (2, 1.2))),
     Line2D([], [], color=S.MODEL, lw=1.1), Line2D([], [], color=S.MARK, lw=.8, ls=(0, (1, 1.5))), Patch(color=S.SHADE)]
fig.legend(h, ["measured (ground loops: slow component removed)", "residual current before removal; pre-fault loop voltage $e$",
               "neutral displacement $u_0$", "detection threshold", "arc intervals"],
           loc="lower center", ncol=3, bbox_to_anchor=(.5, -.005), columnspacing=1.4, handletextpad=.5)
AR = dict(arrowstyle="-|>", lw=.55, color="#333333", mutation_scale=5)
# annotations: record 75 (sustained arc), 107 and 4 (ground loops)
ev = F.prepare(X[75 - 1]); a0 = ev["arcs"][0][0]; b0 = ev["arcs"][0][1]
ev = F.prepare(X[107 - 1]); a0 = ev["arcs"][0][0]; k = ev["arcs"][-1][1] + 30
axs[0, 2].annotate("free zero-sequence\noscillation (removed)", xy=((k - a0) / 4.096, ev["i_raw"][k]), xytext=((k - a0) / 4.096 - 2, -60), fontsize=6, ha="left", arrowprops=AR)
axs[0, 2].annotate("strike", xy=(0.3, ev["i_m"][a0 + 1]), xytext=(-5.5, ev["i_m"][a0 + 1] * .75), fontsize=6, ha="left", arrowprops=AR)
axs[1, 2].annotate("$u_0$ after the arc:\nnot used", xy=((k - a0) / 4.096, ev["u0"][k]), xytext=((k - a0) / 4.096 - 4, -.9), fontsize=6, ha="left", arrowprops=AR)
ev = F.prepare(X[4 - 1]); a0 = ev["arcs"][0][0]
axs[0, 3].text(.97, .05, f"{len(ev['arcs'])} arc intervals\nin {(ev['arcs'][-1][1] - a0) / 4.096:.0f} ms\n(first three shown)", transform=axs[0, 3].transAxes, fontsize=6, ha="right", va="bottom")
S.save(fig, "fig_data")
