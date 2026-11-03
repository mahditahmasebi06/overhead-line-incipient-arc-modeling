"""Optimizer-free local identifiability: one-at-a-time objective slices around known parameters.
For each record, noise-free synthetic outputs are generated with the identified parameters (same e(t), triggers
and evaluation cycles); each parameter is then moved by a fraction of its search range with all others held at
the truth, and the objective J (same definition as in identification) is evaluated. A parameter whose 10% move
changes J by less than the noise floor cannot be pinned down by these recordings, whatever the optimizer."""
import sys, json, copy, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

d = np.load("data/raw.npz"); X = d["X"]
fin = {json.loads(l)["file"]: json.loads(l) for l in open("results/fits_final.jsonl")}
files = [int(a) for a in open("results/abl_files.txt").read().strip().split(",")]
steps = np.array([-.2, -.1, -.05, .05, .1, .2])
rows = []
for f in files:
    ev = F.prepare(X[f - 1]); th = np.array(fin[f]["theta"]); gnd = ev["ground"]
    io, dv, u0, _ = M.simulate(th[None], gnd, ev["e"], ev["n_start"], ev["n0"], ev["triggers"])
    syn = copy.copy(ev); syn["i_m"] = io[0]; syn["dv_m"] = dv[0]; syn["v_m"] = ev["e"] + dv[0]
    if gnd: syn["u0"] = u0[0]
    syn["q_m"] = M.charge(syn["i_m"], syn["cycles"], org=syn["org"])
    sp = M.spec(gnd); P = []
    for j, (nm, lo, hi, _) in enumerate(sp):
        for s in steps:
            t2 = th.copy(); t2[j] = np.clip(th[j] + s * (hi - lo), lo, hi); P.append(t2)
    J = F.objective_factory(syn)(np.array(P).T).reshape(len(sp), len(steps))
    for j, (nm, *_ ) in enumerate(sp):
        rows.append(dict(file=f, sub=fin[f]["sub"], ground=gnd, p=nm,
                         dJ05=float(J[j, [2, 3]].mean()), dJ10=float(J[j, [1, 4]].mean()), dJ20=float(J[j, [0, 5]].mean())))
    print(f, flush=True)
df = pd.DataFrame(rows); df.to_csv("results/sens.csv", index=False)
pd.set_option("display.width", 200)
print(df.groupby("p")[["dJ05", "dJ10", "dJ20"]].median().sort_values("dJ10").round(3))
print("fraction of records with dJ10 < 0.05:\n", df.assign(flat=df.dJ10 < .05).groupby("p").flat.mean().sort_values().round(2))
