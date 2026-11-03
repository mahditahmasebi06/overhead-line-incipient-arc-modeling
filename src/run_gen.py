"""Distributional validation of the stochastic generator on held-out clusters."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scipy import stats
import fit as F, model as M, gen as Gm

d = np.load("data/raw.npz"); X = d["X"]; groups = np.load("data/groups.npy")
recs = [json.loads(l) for l in open("results/fits_final.jsonl")]
best = {}
for r in recs:                                          # one representative per duplicate cluster
    g = int(groups[r["file"] - 1])
    if g not in best or r["J"] < best[g]["J"]:
        best[g] = r
items = []
for g, r in best.items():
    ev = F.prepare(X[r["file"] - 1]); th = np.array(r["theta"])
    p = M.decode(th[None], r["ground"])
    cls = ("ground-compensated" if p["kappa"][0] >= 0.5 else "ground-isolated") if r["ground"] else "phase-phase"
    items.append(dict(g=g, file=r["file"], cls=cls, ev=ev, theta=th, ground=r["ground"],
                      trig_off=[t - ev["n0"] for t in ev["triggers"]], real=Gm.real_stats(ev)))
print({c: sum(1 for it in items if it["cls"] == c) for c in ["ground-isolated", "ground-compensated", "phase-phase"]})

STAT = ["log_peak", "duration_cyc", "pulses", "pow", "dv_max", "u0_end"]
rows = []; fams = []
rng = np.random.default_rng(11)
for cls in ["ground-isolated", "ground-compensated", "phase-phase"]:
    C = [it for it in items if it["cls"] == cls]; ground = C[0]["ground"]
    bnd = M.bounds(ground)
    full = Gm.Generator(np.array([it["theta"] for it in C]), bnd, copula=True)
    for j, nm in enumerate(M.names(ground)):
        fams.append(dict(cls=cls, param=nm, family=full.marg[j][0]))
    for rep in range(5):
        perm = rng.permutation(len(C)); half = len(C) // 2
        for tr_idx, te_idx in [(perm[:half], perm[half:]), (perm[half:], perm[:half])]:
            tr = [C[i] for i in tr_idx]; te = [C[i] for i in te_idx]
            Th = np.array([it["theta"] for it in tr])
            pool = [it["trig_off"] for it in tr]
            real_te = pd.DataFrame([it["real"] for it in te]); real_tr = pd.DataFrame([it["real"] for it in tr])
            for mode in ["copula", "independent"]:
                gen = Gm.Generator(Th, bnd, copula=(mode == "copula"))
                syn = pd.DataFrame(Gm.synth_stats(gen, [it["ev"] for it in te], 12, rng, ground, pool))
                for s in STAT:
                    if s in syn and s in real_te and real_te[s].notna().all():
                        rows.append(dict(cls=cls, rep=rep, mode=mode, stat=s,
                                         ks=stats.ks_2samp(syn[s], real_te[s]).statistic))
            for s in STAT:                                # noise floor: real train vs real test clusters
                if s in real_te and real_te[s].notna().all():
                    rows.append(dict(cls=cls, rep=rep, mode="real-vs-real", stat=s,
                                     ks=stats.ks_2samp(real_tr[s], real_te[s]).statistic))
        print(cls, "rep", rep, flush=True)
df = pd.DataFrame(rows); df.to_csv("results/gen_validation.csv", index=False)
pd.DataFrame(fams).to_csv("results/gen_marginals.csv", index=False)
pd.set_option("display.width", 200)
print(df.groupby(["cls", "mode"]).ks.mean().unstack().round(3))
print(df.groupby(["stat", "mode"]).ks.mean().unstack().round(3))
print(pd.DataFrame(fams).groupby("family").size())
