"""Worked examples: convergence over the generations (five restarts), recorder signals and fault-point quantities."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fit as F, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
S.setup()
C = json.load(open("results/case.json")); Wv = np.load("results/case_waves.npz"); X = np.load(F.DATA)["X"]
fig, axs = plt.subplots(2, 4, figsize=(S.COL2, 3.55), gridspec_kw=dict(wspace=.55, hspace=.62, left=.06, right=.945, top=.93, bottom=.2,
                                                                  width_ratios=[.8, 1, 1, 1]))
ROW = {"215": "(a) record 215: phase-to-phase loop, one arc of 37.6 ms", "107": "(b) record 107: ground loop, two arcs of 3.7 ms"}
for r, f in enumerate(["215", "107"]):
    c = C[f]; ev = F.prepare(X[int(f) - 1]); a0, b1 = ev["arcs"][0][0], ev["arcs"][-1][1]
    t = (np.arange(len(ev["i_m"])) - a0) / 4.096
    lo, hi = a0 - 30, b1 + (40 if f == "215" else 60); w = slice(lo, hi); ws = slice(a0 - 3, b1 + 1)
    io, vo, u0 = Wv[f"{f}_best"]
    ax = axs[r, 0]
    for sd, h in c["hist"].items():
        best = sd == str(c["best_seed"])
        ax.plot(np.arange(1, len(h) + 1), h, color=S.MODEL if best else S.MUTED, lw=1.1 if best else .6, zorder=3 if best else 2)
    ax.set_xlabel("generation"); ax.set_ylabel("best $J$ in population"); ax.set_xlim(0, 81)
    sig = [(ev["i_m"], io, "current $i$ (A)"), (ev["u0"], u0, "$u_0$ (p.u.)") if ev["ground"] else (ev["dv_m"], vo, r"$\Delta v$ (p.u.)")]
    for k, (meas, mod, lab) in enumerate(sig):
        ax = axs[r, k + 1]
        for aa, bb in ev["arcs"]: ax.axvspan(t[aa] - .12, t[bb] + .12, color=S.SHADE, lw=0, zorder=0)
        ax.plot(t[w], meas[w], color=S.INK, lw=.7); ax.plot(t[ws], mod[ws], color=S.MODEL, lw=.9)
        ax.set_xlim(t[lo], t[hi - 1]); ax.set_ylabel(lab); ax.set_xlabel("time from arc start (ms)")
    ax = axs[r, 3]; ug = Wv[f"{f}_ug"] * F.PU_KV; ia = Wv[f"{f}_ia"]
    for aa, bb in ev["arcs"]: ax.axvspan(t[aa] - .12, t[bb] + .12, color=S.SHADE, lw=0, zorder=0)
    ax.plot(t[ws], ug[ws], color=S.MODEL, lw=.8); ax.set_ylabel("gap voltage $u_g$ (kV)", color=S.MODEL)
    ax.set_ylim(-1.6, 1.6) if f == "215" else ax.set_ylim(-9, 9)
    ax2 = ax.twinx(); ax2.plot(t[ws], ia[ws], color=S.INK, lw=.7, ls=(0, (2, 1))); ax2.set_ylabel("arc current $i_a$ (A)", fontsize=7, labelpad=1)
    lim = 1.15 * np.abs(ia[ws]).max(); ax2.set_ylim(-lim, lim)
    ax2.spines["right"].set_visible(True); ax2.yaxis.set_ticks_position("right"); ax2.yaxis.set_label_position("right")
    ax2.tick_params(axis="y", right=True, labelright=True, labelsize=6.5)
    ax.set_xlim(t[a0 - 3], t[b1] + .5); ax.set_xlabel("time from arc start (ms)")
    axs[r, 0].text(-.3, 1.13, ROW[f], transform=axs[r, 0].transAxes, fontsize=8, weight="bold", ha="left")
h = [Line2D([], [], color=S.MUTED, lw=.9), Line2D([], [], color=S.MODEL, lw=1.3), Line2D([], [], color=S.INK, lw=1.1), Patch(color=S.SHADE),
     Line2D([], [], color=S.INK, lw=.9, ls=(0, (2, 1)))]
fig.legend(h, ["other restarts", "best restart / model", "measured at the recorder", "arc intervals (samples used in $J$)", "arc current at the fault (model)"],
           loc="lower center", ncol=5, bbox_to_anchor=(.5, 0), columnspacing=1.2, handletextpad=.5)
S.save(fig, "fig_case")
