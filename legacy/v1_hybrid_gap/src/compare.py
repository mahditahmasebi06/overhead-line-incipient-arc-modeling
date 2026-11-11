"""Common-index comparison of NE-HDA against classical arc models embedded in the same network.
Same 15 records, same objective, same budget (40 DE generations), same triggers.
Indices: literature (EI_i, EI_v, EI_h1 [Hosseini]; R^2 [Paye]) and proposed (EI_q, EI_dv, EI_u0)."""
import sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

d = np.load("data/raw.npz"); X = d["X"]


def r2(x, xh, cycles, org):
    idx = np.concatenate([np.arange(org + c * 82, org + (c + 1) * 82) for c in cycles])
    idx = idx[idx < len(x)]
    ss = ((x[idx] - xh[idx]) ** 2).sum(); st = ((x[idx] - x[idx].mean()) ** 2).sum() + 1e-12
    return 1 - ss / st


def load(pattern, arc):
    out = {}
    for p in glob.glob(pattern):
        for l in open(p):
            r = json.loads(l)
            if "theta" in r:
                out[r["file"]] = (np.array(r["theta"]), arc)
    return out


models = {"NE-HDA (proposed)": load("results/fits_abl_full_p*.jsonl", "hybrid"),
          "Mayr": load("results/fits_base_mayr.jsonl", "mayr"),
          "Cassie": load("results/fits_base_cassie.jsonl", "cassie"),
          "Schwarz": load("results/fits_base_schwarz.jsonl", "schwarz"),
          "Kizilcay": load("results/fits_base_kizilcay.jsonl", "kizilcay")}
rows = []
for name, fits in models.items():
    for f, (th, arc) in fits.items():
        ev = F.prepare(X[f - 1]); mech = {"arc": arc}
        io, dv, u0, ns = M.simulate(th[None], ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"], mech)
        c, o = ev["cycles"], ev["org"]
        rows.append(dict(model=name, file=f, ground=ev["ground"],
                         J=float(F.objective_factory(ev, mech)(th[:, None])[0]),
                         EI_i=float(M.ei(ev["i_m"], io, c, org=o)[0]),
                         EI_v=float(M.ei(ev["v_m"], dv + ev["e"], c, org=o)[0]),
                         EI_h1=float(M.ei_harm(ev["i_m"], io, c, orders=(1,), org=o)[1][0]),
                         R2_i=r2(ev["i_m"], io[0], c, o), R2_v=r2(ev["dv_m"], dv[0], c, o),
                         EI_q=float(M.ei(ev["q_m"], M.charge(io, c, org=o), c, org=o)[0]),
                         EI_dv=float(M.ei(ev["dv_m"], dv, c, org=o)[0]),
                         EI_u0=float(M.ei(ev["u0"], u0, c, org=o)[0]) if ev["ground"] else np.nan,
                         n_par=len(th)))
df = pd.DataFrame(rows); df.to_csv("results/compare.csv", index=False)
common = set.intersection(*[set(df[df.model == m].file) for m in models])
df = df[df.file.isin(common)]
pd.set_option("display.width", 220)
print("records:", len(common))
summ = df.groupby("model")[["J", "EI_i", "EI_v", "EI_h1", "R2_i", "R2_v", "EI_q", "EI_dv", "EI_u0", "n_par"]].median().round(3)
print(summ.to_string())
base = df[df.model == "NE-HDA (proposed)"].set_index("file")
for m in models:
    if m.startswith("NE-HDA"): continue
    g = df[df.model == m].set_index("file").loc[base.index]
    dJ = g.J - base.J
    print(f"{m}: median dJ vs proposed {dJ.median():+.3f}, proposed better on {(dJ > 0.02).sum()}/{len(dJ)}, worse on {(dJ < -0.02).sum()}")
summ.to_csv("results/compare_summary.csv")
