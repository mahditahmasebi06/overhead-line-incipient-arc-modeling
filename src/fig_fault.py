"""Fault-point quantities of the longest arcs: gap voltage and arc current obtained with the restarts of the reference
model and with the other arc descriptions (same record, same network equivalent)."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, fit as F, model as M, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S.setup()
df = pd.read_csv("results/fit_summary.csv"); X = np.load(F.DATA)["X"]
g = df[df.klass == "phase_long"]; f = int(sys.argv[1]) if len(sys.argv) > 1 else int(g.iloc[(g.EI_q - g.groupby("grp").EI_q.median().median()).abs().argmin()].file)
ev = F.prepare(X[f - 1]); a, b = ev["arcs"][0]; w = slice(a - 2, b + 2); t = (np.arange(len(ev["i_m"])) - a) / 4.096
EQ = [("resistor", "constant resistance", "#8a8a8a", (0, (1, 1))), ("cassie", "Cassie", "#009e73", "-"), ("mayr", "Mayr", "#56b4e9", "-"),
      ("schavemaker", "Schavemaker", "#cc79a7", "-"), ("kizilcay", "Kizilcay", "#e69f00", "-"), ("schwarz", "Schwarz", "#d55e00", "-"),
      ("habedank", "Habedank", "#000000", (0, (3, 1.2)))]


def run(tag, arc):
    p = f"results/fits_{tag}.jsonl"
    if not os.path.exists(p): return None
    r = {json.loads(l)["file"]: json.loads(l) for l in open(p)}.get(f)
    if r is None or "theta" not in r: return None
    m, _ = F.evaluate(ev, np.array(r["theta"]), arc)
    return dict(J=r["J"], u=M.INTERNAL["u_gap"][0].copy() * F.PU_KV, i=M.INTERNAL["i_arc"][0].copy(), m=m)


fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.15), gridspec_kw=dict(wspace=.32, left=.065, right=.995, top=.9, bottom=.3))
w = slice(a, b + 1); z0, z1 = a + 33, a + 50          # zoom: the first current zero of the arc
out = {}


def draw(r, col, ls, lw):
    axs[0].plot(t[w], r["u"][w], color=col, lw=lw, ls=ls); axs[1].plot(t[w], r["i"][w], color=col, lw=lw, ls=ls)
    axs[2].plot(t[z0:z1], r["u"][z0:z1], color=col, lw=lw + .1, ls=ls)


for arc, lab, col, ls in EQ:
    r = run(f"arc_{arc}", arc)
    if r is None: continue
    out[arc] = dict(J=r["J"], u_arc=r["m"]["u_arc_kv"]); draw(r, col, ls, .75)
for tag in ["final", "seed1", "seed2", "seed3", "seed4"]:
    r = run(tag, None)
    if r is None: continue
    out[tag] = dict(J=r["J"], u_arc=r["m"]["u_arc_kv"]); draw(r, S.MODEL, "-", .7)
axs[0].set_ylabel("gap voltage $u_g$ (kV)"); axs[1].set_ylabel("arc current $i_a$ (A)"); axs[2].set_ylabel("$u_g$ (kV)")
for ax in axs: ax.set_xlabel("time from arc start (ms)")
lo_ = min(-1.6, min(np.nanmin(l.get_ydata()) for l in axs[0].lines)); hi_ = max(1.6, max(np.nanmax(l.get_ydata()) for l in axs[0].lines)); axs[0].set_ylim(lo_ * 1.05, hi_ * 1.05); axs[2].set_ylim(-2.5, 1.5)
axs[0].axvspan(t[z0], t[z1], color=S.SHADE, lw=0, zorder=0)
axs[0].set_title("(a)", fontsize=8); axs[1].set_title("(b)", fontsize=8); axs[2].set_title("(c) first current zero (shaded in (a))", fontsize=8)
h = [Line2D([], [], color=S.MODEL, lw=1.2)] + [Line2D([], [], color=c, lw=1.2, ls=l) for _, _, c, l in EQ]
fig.legend(h, ["Mayr, growing cooling (reference), five restarts"] + [e[1] for e in EQ], loc="lower center", ncol=4, bbox_to_anchor=(.5, 0), columnspacing=1.4)
S.save(fig, "fig_fault"); json.dump(dict(file=f, runs=out), open("results/fault_fig.json", "w"), indent=1); print(f, out)
