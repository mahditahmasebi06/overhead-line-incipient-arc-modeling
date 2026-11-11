"""Measured and estimated outputs on the arc samples (intervals concatenated), one record per class."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, fit as F, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
S.setup()
df = pd.read_csv("results/fit_summary.csv"); X = np.load(F.DATA)["X"]
recs = {json.loads(l)["file"]: json.loads(l) for l in open("results/best.jsonl")}


def closest(g):
    """Record closest to the event-level median of the objective J of its class."""
    m = g.groupby("grp").J.median().median()
    return int(g.iloc[(g.J - m).abs().argmin()].file)


G = df[df.klass == "ground"]
rows = [("P-B, arc behind the recorder (median record of the class)", closest(df[df.klass == "phase_short"])),
        ("G, ground loop (median record of the class)", closest(G))]
fig = plt.figure(figsize=(S.COL2, 2.75))
gs = GridSpec(2, 6, figure=fig, hspace=1.0, wspace=.75, left=.065, right=.995, top=.88, bottom=.2)
for r, (name, f) in enumerate(rows):
    rec = recs[f]; ev = F.prepare(X[f - 1]); m, (io, vo, u0) = F.evaluate(ev, np.array(rec["theta"]))
    idx = np.where(ev["mask"])[0]; x = np.arange(len(idx)); edges = np.cumsum([b - a + 1 for a, b in ev["arcs"]])[:-1]
    sig = [(ev["i_m"], io, r"$i$ (A)", f"EI$_i$ = {m['EI_i']:.2f}" + ("" if ev["behind"] else f", EI$_q$ = {m['EI_q']:.2f}")),
           (ev["dv_m"], vo, r"$\Delta v$ (p.u.)", f"EI$_{{dv}}$ = {m['EI_dv']:.2f}")]
    if ev["ground"]:
        sig.append((ev["u0"], u0, r"$u_0$ (p.u.)", f"EI$_{{u0}}$ = {m['EI_u0']:.2f}"))
        axs = [fig.add_subplot(gs[r, 0:2]), fig.add_subplot(gs[r, 2:4]), fig.add_subplot(gs[r, 4:6])]
    else:
        axs = [fig.add_subplot(gs[r, 0:3]), fig.add_subplot(gs[r, 3:6])]
    for a, (meas, mod, lab, eis) in zip(axs, sig):
        for e in edges: a.axvline(e - .5, color=S.GRID, lw=.6)
        ms = 1.6 if len(idx) < 80 else 0
        a.plot(x, meas[idx], color=S.INK, lw=.75, marker="o", ms=ms, mew=0)
        a.plot(x, mod[idx], color=S.MODEL, lw=.95, marker="o", ms=ms, mew=0)
        a.set_xlim(-.5, len(idx) - .5); a.set_ylabel(lab, labelpad=1)
        a.text(1, 1.03, eis, transform=a.transAxes, ha="right", va="bottom", fontsize=7)
        if r == 1 or ev["behind"]: a.set_xlabel("arc sample (intervals concatenated)" if r == 1 else "sample from the ignition")
    axs[0].text(-.09 if ev["ground"] else -.06, 1.27, f"({'ab'[r]}) {name}: record {f}, {len(ev['arcs'])} interval{'s' if len(ev['arcs']) > 1 else ''}",
                transform=axs[0].transAxes, fontsize=8, ha="left", va="bottom", weight="bold")
h = [Line2D([], [], color=S.INK, lw=1.2), Line2D([], [], color=S.MODEL, lw=1.4), Line2D([], [], color=S.GRID, lw=1)]
fig.legend(h, ["measured", "model (estimated parameters)", "boundary between arc intervals"], loc="lower center", ncol=3,
           bbox_to_anchor=(.5, 0), columnspacing=1.6)
S.save(fig, "fig_fits"); print([f for _, f in rows])
