"""Arc descriptions and element removals against the five restarts of the reference model (paired change of J)."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, figstyle as S
import matplotlib.pyplot as plt
S.setup(); rng = np.random.default_rng(0)
ROWS = [("arc_resistor", "constant resistance (1)"), ("arc_cassie", "Cassie (2)"), ("arc_mayr_g", "Mayr, growing cooling (3)"),
        ("arc_schavemaker", "Schavemaker (3)"), ("arc_kizilcay", "Kizilcay (3)"), ("arc_schwarz", "Schwarz (4)"),
        ("arc_habedank", "Habedank (4)"), None, ("abl_nolocalcap", r"without $C_p$"), ("abl_nosrc", r"without $C_s$"), ("abl_novsensor", "ideal divider"),
        ("abl_noct", "ideal current sensor"), ("abl_aa1600", "with anti-aliasing filter")]
CL = [("phase_long", "phase-to-phase loops, long arcs"), ("phase_short", "phase-to-phase loops, short arcs"),
      ("ground", "ground loops")]
fs = pd.read_csv("results/v2_noCs/fit_summary.csv")


def boot(x):
    x = np.asarray(x, float)
    if len(x) < 2: return np.nan, np.nan
    b = [np.median(rng.choice(x, len(x))) for _ in range(2000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.95), sharey=True, gridspec_kw=dict(wspace=.08, left=.215, right=.99, top=.86, bottom=.15))
for ax, (k, title) in zip(axs, CL):
    band = fs[fs.klass == k].groupby("grp").J_range.median().median()
    ax.axvspan(-band / 2, band / 2, color=S.SHADE, lw=0, zorder=0); ax.axvline(0, color=S.MUTED, lw=.5)
    y = 0; yt = []; yl = []
    for row in ROWS:
        y -= 1
        if row is None: ax.axhline(y, color=S.GRID, lw=.5); continue
        tag, lab = row; yt.append(y); yl.append(lab); p = f"results/vs_{tag}.csv" if tag == "abl_nosrc" else f"results/v2_noCs/vs_{tag}.csv"
        if not os.path.exists(p): continue
        d = pd.read_csv(p); d = d[d.klass == k]
        if not len(d): continue
        e = d.groupby("grp").dJ.median().values; lo, hi = boot(e); m = np.median(e)
        ax.plot(e, y + rng.uniform(-.22, .22, len(e)), ls="", marker="o", ms=1.7, mew=0, color=S.MUTED, alpha=.55)
        ax.plot([lo, hi], [y, y], color=S.MODEL, lw=1.4); ax.plot(m, y, marker="o", ms=3.4, color=S.MODEL, mew=0)
    ax.set_title(title, fontsize=7.5, loc="center"); ax.set_xlabel(r"$\Delta J$ against the median of five restarts")
    ax.set_xlim(-.45, .65); ax.set_yticks(yt); ax.set_yticklabels(yl)
    ax.tick_params(axis="y", length=0)
S.save(fig, "fig_alt")
