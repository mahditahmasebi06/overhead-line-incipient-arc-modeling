"""Discretization check of the identifiability tests (reviewer concern: the slices and the blind recovery use the
same discrete solver as the identification). (a) Objective slices recomputed with 64 instead of 16 substeps per
sample for both the synthetic data and the model; (b) discretization floor: J of the 16-substep model at the true
parameters against data generated with 64 substeps."""
import os, sys, json, copy, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

X = np.load("data/raw.npz" if os.path.exists("data/raw.npz") else "data/raw.npz")["X"]
fin = {json.loads(l)["file"]: json.loads(l) for l in open("results/fits_final.jsonl")}
files = [int(a) for a in open("results/abl_files.txt").read().strip().split(",")]
steps = np.array([-.1, .1]); rows = []; floor = []
for f in files:
    ev = F.prepare(X[f - 1]); th = np.array(fin[f]["theta"]); gnd = ev["ground"]
    M.SUB = 64
    io, dv, u0, _ = M.simulate(th[None], gnd, ev["e"], ev["n_start"], ev["n0"], ev["triggers"])
    syn = copy.copy(ev); syn["i_m"] = io[0]; syn["dv_m"] = dv[0]; syn["v_m"] = ev["e"] + dv[0]
    if gnd: syn["u0"] = u0[0]
    syn["q_m"] = M.charge(syn["i_m"], syn["cycles"], org=syn["org"])
    sp = M.spec(gnd); P = []
    for j, (nm, lo, hi, _) in enumerate(sp):
        for s in steps:
            t2 = th.copy(); t2[j] = np.clip(th[j] + s * (hi - lo), lo, hi); P.append(t2)
    J = F.objective_factory(syn)(np.array(P).T).reshape(len(sp), len(steps))
    for j, (nm, *_) in enumerate(sp):
        rows.append(dict(file=f, p=nm, dJ10_sub64=float(J[j].mean())))
    M.SUB = 16
    floor.append(dict(file=f, sub=fin[f]["sub"], J_disc=float(F.objective_factory(syn)(th[:, None])[0])))
    print(f, flush=True)
d = pd.DataFrame(rows); fl = pd.DataFrame(floor)
s16 = pd.read_csv("results/sens.csv")[["file", "p", "dJ10"]]
d = d.merge(s16, on=["file", "p"]); d.to_csv("results/sens_sub64.csv", index=False); fl.to_csv("results/disc_floor.csv", index=False)
g = d.groupby("p")[["dJ10", "dJ10_sub64"]].median().sort_values("dJ10", ascending=False)
from scipy.stats import spearmanr
print(g.round(3).to_string())
print("Spearman of per-parameter medians:", round(spearmanr(g.dJ10, g.dJ10_sub64).correlation, 3))
print("flat (<1e-3) fraction sub64:", d.assign(z=d.dJ10_sub64 < 1e-3).groupby("p").z.mean().round(2).sort_values().to_dict())
print("discretization floor J (16 vs 64 substeps): median", round(fl.J_disc.median(), 3), "range", round(fl.J_disc.min(), 3), round(fl.J_disc.max(), 3))
