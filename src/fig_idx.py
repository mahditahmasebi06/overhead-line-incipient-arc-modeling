"""Current and voltage indices of every modelled record against the duration of its longest arc interval (one column)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S.setup()
df = pd.read_csv("results/fit_summary.csv"); df["dur"] = df.max_len / 4.096
fig, axs = plt.subplots(1, 2, figsize=(S.COL1, 1.9), gridspec_kw=dict(wspace=.42, left=.12, right=.99, top=.9, bottom=.36))
ST = {"phase_long": dict(marker="o", mfc=S.INK, mec=S.INK), "phase_short": dict(marker="^", mfc="none", mec=S.INK),
      "ground": dict(marker="s", mfc="none", mec=S.MODEL)}
for ax, (col, lab) in zip(axs, [("EI_i", r"EI$_i$"), ("EI_dv", r"EI$_{dv}$")]):
    for k, g in df.groupby("klass"):
        ax.plot(g.dur, g[col], ls="", ms=2.6, mew=.6, alpha=.85, **ST[k])
    ax.axhline(1, color=S.MUTED, lw=.5, ls=(0, (1, 1.5)))
    ax.set_xscale("log"); ax.set_xlabel("arc interval (ms, longest)"); ax.set_ylabel(lab, labelpad=1)
    ax.set_ylim(0, 1.25); ax.set_xticks([1, 3, 10, 30]); ax.set_xticklabels(["1", "3", "10", "30"])
axs[0].set_title("(a)", fontsize=7.5); axs[1].set_title("(b)", fontsize=7.5)
h = [Line2D([], [], ls="", ms=3, mew=.6, **ST[k]) for k in ("phase_long", "phase_short", "ground")] + [Line2D([], [], color=S.MUTED, lw=.8, ls=(0, (1, 1.5)))]
fig.legend(h, ["P-F", "P-B", "G", "zero output"], loc="lower center", ncol=4, bbox_to_anchor=(.5, 0), columnspacing=1.0, handletextpad=.3, fontsize=6.5)
S.save(fig, "fig_idx")
