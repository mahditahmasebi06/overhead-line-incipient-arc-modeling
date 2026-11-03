"""Aggregate EI results, physical parameter summaries, figure of representative fits."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import model as M

recs = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/fits_final.jsonl") if '"theta"' in l]
groups = np.load("data/groups.npy")
rows = []
for r in recs:
    p = M.decode(np.array(r["theta"])[None], r["ground"])
    d = {k: float(v[0]) for k, v in p.items()}
    loop = ("ground-compensated" if d["kappa"] >= 0.5 else "ground-isolated") if r["ground"] else "phase-phase"
    f_ring = 1 / (2 * np.pi * np.sqrt(d["L"] * d["Cp"]))
    rows.append(dict(file=r["file"], sub=r["sub"], grp=int(groups[r["file"] - 1]), loop=loop,
                     EI_i=r["EI_i"], EI_q=r.get("EI_q", np.nan), EI_dv=r["EI_dv"], EI_v=r["EI_v"], EI_u0=r.get("EI_u0", np.nan),
                     EIh1=r["EIh_i1"], EIh3=r["EIh_i3"], EIh5=r["EIh_i5"], strikes=r["n_strikes"],
                     n_cycles=r["n_cycles"], f_ring=f_ring, **{f"p_{k}": v for k, v in d.items()}))
df = pd.DataFrame(rows).sort_values("file")
df.to_csv("results/fit_summary.csv", index=False)
if "p_dU" not in df: df["p_dU"] = np.nan
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
ei_cols = ["EI_i", "EI_q", "EI_dv", "EI_v", "EI_u0", "EIh1", "EIh3", "EIh5"]
print("records:", len(df), " groups:", df.grp.nunique())
print("\n== EI by subtype (median [IQR]) ==")
for s, g in df.groupby("sub"):
    print(s, len(g), {c: f"{g[c].median():.3f} [{g[c].quantile(.25):.3f}-{g[c].quantile(.75):.3f}]" for c in ei_cols if g[c].notna().any()})
print("\n== EI by identified loop class ==")
for s, g in df.groupby("loop"):
    print(s, len(g), {c: f"{g[c].median():.3f}" for c in ei_cols if g[c].notna().any()})
print("\n== all: median", {c: round(df[c].median(), 3) for c in ei_cols}, " mean", {c: round(df[c].mean(), 3) for c in ei_cols})
print("\n== physical parameters (median) by subtype ==")
print(df.groupby("sub")[["p_kappa", "p_C0", "p_L", "p_Cp", "f_ring", "p_tau", "p_P0", "p_tauP", "p_Umin", "p_dU", "p_tau_r", "strikes", "p_tau_ct"]].median())
print(pd.crosstab(df["sub"], df["loop"]))
