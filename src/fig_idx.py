"""Current and charge indices of every modelled record against the duration of its longest arc interval."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S.setup()
df = pd.read_csv("results/fit_summary.csv"); df["dur"] = df.max_len / 4.096
fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.0), gridspec_kw=dict(wspace=.3, left=.06, right=.995, top=.9, bottom=.3))
ST = {"phase": dict(marker="o", mfc=S.INK, mec=S.INK), "ground": dict(marker="s", mfc="none", mec=S.MODEL)}
for ax, (col, lab) in zip(axs, [("EI_i", r"EI$_i$"), ("EI_q", r"EI$_q$"), ("EI_dv", r"EI$_{dv}$")]):
    for loop, g in df.groupby("loop"):
        ax.plot(g.dur, g[col], ls="", ms=3, mew=.7, alpha=.85, **ST[loop])
    ax.axhline(1, color=S.MUTED, lw=.5, ls=(0, (1, 1.5)))
    ax.set_xscale("log"); ax.set_xlabel("longest arc interval of the record (ms)"); ax.set_ylabel(lab)
    ax.set_ylim(0, max(1.15, df[col].max() * 1.05)); ax.set_xticks([1, 3, 10, 30]); ax.set_xticklabels(["1", "3", "10", "30"])
for k, ax in enumerate(axs): ax.set_title(f"({'abc'[k]})", fontsize=8)
h = [Line2D([], [], ls="", ms=3.5, mew=.7, **ST["phase"]), Line2D([], [], ls="", ms=3.5, mew=.7, **ST["ground"]),
     Line2D([], [], color=S.MUTED, lw=.8, ls=(0, (1, 1.5)))]
fig.legend(h, ["phase-to-phase loop", "ground loop", "index of a zero output"], loc="lower center", ncol=3, bbox_to_anchor=(.5, 0), columnspacing=1.6)
S.save(fig, "fig_idx")
