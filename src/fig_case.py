"""Worked examples: convergence (five restarts), measured and simulated recorder signals, influence of parameters."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fit as F, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
S.setup()
C = json.load(open("results/case.json")); Wv = np.load("results/case_waves.npz"); X = np.load(F.DATA)["X"]
CM, CP = "#d55e00", "#009e73"
A = dict(arrowstyle="-|>", lw=.6, color="#333333", mutation_scale=6)
fig, axs = plt.subplots(2, 4, figsize=(S.COL2, 3.6), gridspec_kw=dict(wspace=.42, hspace=.75, left=.06, right=.995, top=.92, bottom=.16,
                                                                width_ratios=[.75, 1, 1, 1]))
keys = list(C)
for r, f in enumerate(keys):
    c = C[f]; ev = F.prepare(X[int(f) - 1]); a0, b1 = ev["arcs"][0][0], ev["arcs"][-1][1]; m = c["metrics"]
    t = (np.arange(len(ev["i_m"])) - a0) / 4.096
    lo, hi = (a0 - 30, b1 + 40) if not ev["ground"] else (a0 - 12, b1 + 45); w = slice(lo, hi); ws = slice(a0 - 3, b1 + 1)
    io, vo, u0 = Wv[f"{f}_best"]
    ax = axs[r, 0]
    for sd, h in c["hist"].items():
        best = sd == str(c["best_seed"])
        ax.plot(np.arange(1, len(h) + 1), h, color=S.MODEL if best else S.MUTED, lw=1.1 if best else .6, zorder=3 if best else 2)
    ax.set_xlabel("generation"); ax.set_ylabel("best $J$"); ax.set_xlim(0, 81)
    fin = sorted(h[-1] for h in c["hist"].values())
    ax.text(.95, .92, f"5 restarts\nfinal $J$: {fin[0]:.3f}–{fin[-1]:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.3)
    sig = [(ev["i_m"], io, "current $i$ (A)", f"EI$_i$ = {m['EI_i']:.3f}\nEI$_q$ = {m['EI_q']:.3f}")]
    sig.append((ev["u0"], u0, "$u_0$ (p.u.)", f"EI$_{{u0}}$ = {m['EI_u0']:.2f}\nEI$_{{dv}}$ = {m['EI_dv']:.2f}") if ev["ground"]
               else (ev["dv_m"], vo, r"$\Delta v$ (p.u.)", f"EI$_{{dv}}$ = {m['EI_dv']:.2f} (noise-dominated)"))
    for k, (meas, mod, lab, txt) in enumerate(sig):
        ax = axs[r, k + 1]
        for aa, bb in ev["arcs"]: ax.axvspan(t[aa] - .12, t[bb] + .12, color=S.SHADE, lw=0, zorder=0)
        ax.plot(t[w], meas[w], color=S.INK, lw=.7); ax.plot(t[ws], mod[ws], color=S.MODEL, lw=.95)
        ax.set_xlim(t[lo], t[hi - 1]); ax.set_ylabel(lab); ax.set_xlabel("time from arc start (ms)")
        ax.set_title(txt.replace("\n", ", "), fontsize=6.8)
    # annotations on the recorder signals
    if not ev["ground"]:
        ax = axs[r, 1]; y = ax.get_ylim()
        ax.annotate("", xy=(t[b1], y[0] * .88), xytext=(t[a0], y[0] * .88), arrowprops=dict(arrowstyle="<->", lw=.6, color="#333333"))
        ax.text((t[a0] + t[b1]) / 2, y[0] * .8, f"arc interval {(b1 - a0 + 1) / 4.096:.1f} ms", ha="center", va="bottom", fontsize=6.3)
        ax.annotate("end taken\nfrom record", xy=(t[b1] + .3, 0), xytext=(t[b1] - 1, y[0] * .45), fontsize=6.0, ha="left", arrowprops=A)
    else:
        ax = axs[r, 2]; k = b1 + 25
        ax.annotate("free oscillation\nafter the arc:\nnot used", xy=(t[k], u0[k] if False else ev["u0"][k]), xytext=(t[b1] + 4, ax.get_ylim()[1] * .2 + ax.get_ylim()[0] * .8),
                    fontsize=6.0, ha="left", arrowprops=A)
        ax = axs[r, 1]
        ax.annotate("strike", xy=(t[a0 + 1], ev["i_m"][a0 + 1]), xytext=(t[a0] - 2.5, ev["i_m"][a0 + 1] * .7), fontsize=6.0, ha="right", arrowprops=A)
    # influence of the dominating parameters
    ax = axs[r, 3]
    if not ev["ground"]:
        p1, p2, kk, meas = "tau", "P0", 0, ev["i_m"]
        ax.plot(t[w], meas[w], color=S.INK, lw=.6); ax.plot(t[ws], io[ws], color=S.MODEL, lw=.9)
        ax.plot(t[ws], Wv[f"{f}_tau_m"][0][ws], color=CM, lw=.8, ls=(0, (3, 1.2)))
        ax.plot(t[ws], Wv[f"{f}_P0_p"][0][ws], color=CP, lw=.8, ls=(0, (1, 1)))
        s1, s2 = c["sens"]["tau"]["minus"], c["sens"]["P0"]["plus"]
        ax.text(.03, .03, f"$\\tau$ / 2: $\\Delta J$ = {s1:+.2f}\n$P_0\\times$2: $\\Delta J$ = {s2:+.2f}", transform=ax.transAxes, fontsize=6.0, va="bottom", bbox=dict(fc="white", ec="none", alpha=.85, pad=.4))
        ax.annotate("arc goes out at\nfirst current zero", xy=(t[a0] + 12, 0), xytext=(t[a0] + 16, ax.get_ylim()[1] * .55 if ax.get_ylim()[1] > 0 else 400),
                    fontsize=6.0, ha="left", arrowprops=A)
        ax.set_ylabel("current $i$ (A)")
    else:
        meas = ev["u0"]
        ax.plot(t[w], meas[w], color=S.INK, lw=.6); ax.plot(t[ws], u0[ws], color=S.MODEL, lw=.9)
        ax.plot(t[ws], Wv[f"{f}_C0_m"][2][ws], color=CM, lw=.8, ls=(0, (3, 1.2)))
        ax.plot(t[ws], Wv[f"{f}_C0_p"][2][ws], color=CP, lw=.8, ls=(0, (1, 1)))
        s = c["sens"]["C0"]
        ax.text(.97, .03, f"$C_0$ / 2: $\\Delta J$ = {s['minus']:+.2f}\n$C_0\\times$2: $\\Delta J$ = {s['plus']:+.2f}", transform=ax.transAxes, fontsize=6.0,
                va="bottom", ha="right", bbox=dict(fc="white", ec="none", alpha=.85, pad=.4))
        ax.set_ylabel("$u_0$ (p.u.)")
    for aa, bb in ev["arcs"]: ax.axvspan(t[aa] - .12, t[bb] + .12, color=S.SHADE, lw=0, zorder=0)
    ax.set_xlim(t[lo], t[hi - 1]); ax.set_xlabel("time from arc start (ms)")
    loop = "ground loop" if ev["ground"] else "phase-to-phase loop"
    title = f"({'ab'[r]}) record {f}: {loop}, {len(ev['arcs'])} arc interval{'s' if len(ev['arcs']) > 1 else ''}" + \
            (" (best-fitted ground loop)" if ev["ground"] else " (long arc)")
    axs[r, 0].text(-.42, 1.15, title, transform=axs[r, 0].transAxes, fontsize=8, weight="bold", ha="left")
    axs[r, 3].set_title("influence of " + ("arc parameters" if not ev["ground"] else "$C_0$"), fontsize=7)
h = [Line2D([], [], color=S.INK, lw=1.1), Line2D([], [], color=S.MODEL, lw=1.3), Line2D([], [], color=S.MUTED, lw=.9), Patch(color=S.SHADE),
     Line2D([], [], color=CM, lw=1.1, ls=(0, (3, 1.2))), Line2D([], [], color=CP, lw=1.1, ls=(0, (1, 1)))]
fig.legend(h, ["measured", "model (best restart)", "other restarts", "arc intervals (used in $J$)", "parameter halved", "parameter doubled"],
           loc="lower center", ncol=6, bbox_to_anchor=(.5, 0), columnspacing=1.0, handletextpad=.4)
S.save(fig, "fig_case")
