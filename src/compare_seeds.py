"""Common indices of NE-HDA for all five optimizer seeds (40 generations, 15 records). The NE-HDA row of the
classical-model comparison is reported as the median of the five per-seed medians, with their range."""
import os, sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

X = np.load("data/raw.npz" if os.path.exists("data/raw.npz") else "data/raw.npz")["X"]


def r2(x, xh, cycles, org):
    idx = np.concatenate([np.arange(org + c * 82, org + (c + 1) * 82) for c in cycles]); idx = idx[idx < len(x)]
    ss = ((x[idx] - xh[idx]) ** 2).sum(); st = ((x[idx] - x[idx].mean()) ** 2).sum() + 1e-12
    return 1 - ss / st


def load(pat):
    out = {}
    for p in glob.glob(pat):
        for l in open(p):
            r = json.loads(l)
            if "theta" in r: out[r["file"]] = np.array(r["theta"])
    return out


runs = {0: load("results/fits_abl_full_p*.jsonl")}
for s in (1, 2, 3, 4):
    runs[s] = load(f"results/fits_seed{s}.jsonl")
rows = []
for s, fits in runs.items():
    for f, th in fits.items():
        ev = F.prepare(X[f - 1]); c, o = ev["cycles"], ev["org"]
        io, dv, u0, _ = M.simulate(th[None], ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"])
        rows.append(dict(seed=s, file=f, ground=ev["ground"], J=float(F.objective_factory(ev)(th[:, None])[0]),
                         EI_i=float(M.ei(ev["i_m"], io, c, org=o)[0]), EI_v=float(M.ei(ev["v_m"], dv + ev["e"], c, org=o)[0]),
                         EI_h1=float(M.ei_harm(ev["i_m"], io, c, orders=(1,), org=o)[1][0]),
                         R2_i=r2(ev["i_m"], io[0], c, o), R2_v=r2(ev["dv_m"], dv[0], c, o),
                         EI_q=float(M.ei(ev["q_m"], M.charge(io, c, org=o), c, org=o)[0]),
                         EI_u0=float(M.ei(ev["u0"], u0, c, org=o)[0]) if ev["ground"] else np.nan))
df = pd.DataFrame(rows); df.to_csv("results/compare_seeds.csv", index=False)
cols = ["J", "EI_i", "EI_v", "EI_h1", "R2_i", "R2_v", "EI_q", "EI_u0"]
per_seed = df.groupby("seed")[cols].median()
print(per_seed.round(3).to_string())
summ = pd.DataFrame({"median": per_seed.median(), "min": per_seed.min(), "max": per_seed.max()})
summ.to_csv("results/compare_seeds_summary.csv")
print(summ.round(3).to_string())
