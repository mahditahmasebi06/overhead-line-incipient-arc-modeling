"""Arc-interval statistics of every record with a fault current; writes results/arc_data.csv and the file lists."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, fit as F

d = np.load(F.DATA); X, ys = d["X"], d["ys"]
grp = np.load(os.environ.get("GROUPS", "data/groups.npy"))
rows = []
for f in range(1, len(X) + 1):
    if ys[f - 1] not in (0, 1, 2, 3): continue
    ev = F.prepare(X[f - 1])
    ln = [b - a + 1 for a, b in ev["arcs"]] or [0]
    pk = float(np.abs(ev["i_m"][ev["mask"]]).max()) if ev["n_arc"] else 0.0
    rows.append(dict(file=f, sub=int(ys[f - 1]), grp=int(grp[f - 1]), loop="ground" if ev["ground"] else "phase", behind=bool(ev["behind"]), dirn=ev["dirn"],
                     n_arc=ev["n_arc"], n_iv=len(ev["arcs"]), max_len=max(ln), med_len=float(np.median(ln)),
                     thr=ev["thr"], sigma=ev["sigma"], peak=pk, usable=ev["n_arc"] >= F.MIN_ARC))
df = pd.DataFrame(rows); tag = os.environ.get("TAG", "")
df.to_csv(f"results/arc_data{tag}.csv", index=False)
if not tag:
    open("results/files_all.txt", "w").write(",".join(str(f) for f in df.file))
    open("results/files_ground.txt", "w").write(",".join(str(f) for f in df[df.loop == "ground"].file))
    open("results/files_phase.txt", "w").write(",".join(str(f) for f in df[df.loop == "phase"].file))
    open("results/files_feeder.txt", "w").write(",".join(str(f) for f in df[(df.loop == "phase") & ~df.behind & df.usable].file))
    open("results/files_behind.txt", "w").write(",".join(str(f) for f in df[(df.loop == "phase") & df.behind & df.usable].file))
u = df[df.usable]
print(f"records with fault current: {len(df)}; usable (>= {F.MIN_ARC} arc samples): {len(u)} records, {u.grp.nunique()} events")
print(u.groupby(["loop", "behind"]).agg(records=("file", "size"), events=("grp", "nunique"), n_arc_med=("n_arc", "median"),
                            n_iv_med=("n_iv", "median"), len_med=("med_len", "median"), peak_med=("peak", "median")))
print(df[~df.usable].groupby("loop").size())
