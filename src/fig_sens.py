"""Influence of single parameters on the recorder signals around the estimate (one at a time, +-0.3 decades)."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fit as F, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S.setup()
C = json.load(open("results/case.json")); Wv = np.load("results/case_waves.npz"); X = np.load(F.DATA)["X"]
LAB = {"L": r"$L$", "rho": r"$\rho$", "tau": r"$\tau$", "P0": r"$P_0$", "C0": r"$C_0$", "beta": r"$\beta$"}
ROWS = [("215", ["L", "rho", "tau", "P0"], 0, "current $i$ (A)"), ("107", ["C0", "L", "tau", "P0"], 2, "$u_0$ (p.u.)")]
CM, CP = "#d55e00", "#009e73"
fig, axs = plt.subplots(2, 4, figsize=(S.COL2, 3.3), sharey="row", gridspec_kw=dict(wspace=.12, hspace=.75, left=.07, right=.995, top=.9, bottom=.2))
for r, (f, pars, k, ylab) in enumerate(ROWS):
    ev = F.prepare(X[int(f) - 1]); a0, b1 = ev["arcs"][0][0], ev["arcs"][-1][1]; t = (np.arange(len(ev["i_m"])) - a0) / 4.096
    ws = slice(a0 - 3, b1 + 1); w = slice(a0 - 8, b1 + 6); meas = [ev["i_m"], None, ev["u0"]][k]
    for j, p in enumerate(pars):
        ax = axs[r, j]
        for aa, bb in ev["arcs"]: ax.axvspan(t[aa] - .12, t[bb] + .12, color=S.SHADE, lw=0, zorder=0)
        ax.plot(t[w], meas[w], color=S.INK, lw=.6)
        ax.plot(t[ws], Wv[f"{f}_{p}_m"][k][ws], color=CM, lw=.8, ls=(0, (3, 1.2)))
        ax.plot(t[ws], Wv[f"{f}_{p}_p"][k][ws], color=CP, lw=.8, ls=(0, (1, 1)))
        ax.plot(t[ws], Wv[f"{f}_best"][k][ws], color=S.MODEL, lw=.9)
        s = C[f]["sens"][p]
        ax.set_title(f"{LAB[p]}:  $\\Delta J$ = {s['minus']:+.2f} / {s['plus']:+.2f}", fontsize=7.5)
        ax.set_xlim(t[a0 - 8], t[b1 + 5]); ax.set_xlabel("time from arc start (ms)")
        if j == 0: ax.set_ylabel(ylab)
    axs[r, 0].text(-.3, 1.3, ["(a) record 215, phase-to-phase loop: recorder current", "(b) record 107, ground loop: neutral displacement"][r],
                   transform=axs[r, 0].transAxes, fontsize=8, weight="bold", ha="left")
h = [Line2D([], [], color=S.INK, lw=1), Line2D([], [], color=S.MODEL, lw=1.3), Line2D([], [], color=CM, lw=1.1, ls=(0, (3, 1.2))),
     Line2D([], [], color=CP, lw=1.1, ls=(0, (1, 1)))]
fig.legend(h, ["measured", "estimate", "parameter reduced by 0.3 decades", "parameter increased by 0.3 decades"], loc="lower center", ncol=4,
           bbox_to_anchor=(.5, 0), columnspacing=1.6)
S.save(fig, "fig_sens")
