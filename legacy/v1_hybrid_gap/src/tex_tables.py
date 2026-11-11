"""Emit LaTeX rows for the fit-quality and physics tables from results/ci_subtype.csv and phys_table.csv."""
import numpy as np, pandas as pd
ci = pd.read_csv("results/ci_subtype.csv")
nm = {0: "0 (SIF)", 1: "1 (SIF)", 2: "2 (MIF)", 3: "3 (MIF)"}


def cell(s, idx):
    q = ci[(ci["sub"] == s) & (ci.idx == idx)]
    if not len(q): return "--"
    q = q.iloc[0]
    return f"{q.med_clu:.2f} ({q.lo:.2f}--{q.hi:.2f})" if q.med_clu >= .095 else f"{q.med_clu:.3f} ({q.lo:.3f}--{q.hi:.3f})"


rows = []
for s in range(4):
    n = int(ci[(ci["sub"] == s) & (ci.idx == "EI_i")].n_clu.iloc[0])
    nu = ci[(ci["sub"] == s) & (ci.idx == "EI_u0")]
    ns = f"{n} ({int(nu.n_clu.iloc[0])})" if len(nu) else f"{n}"
    rows.append(f"{nm[s]} & {ns} & {cell(s, 'EI_i')} & {cell(s, 'EI_q')} & {cell(s, 'EI_dv')} & {cell(s, 'EI_u0')}\\\\")
open("results/tex_fitrows.tex", "w").write("\n".join(rows))
print("\n".join(rows))

df = pd.read_csv("results/phys_table.csv")
cl = df.groupby(["sub", "grp"]).median(numeric_only=True).reset_index()
out = []
for s in range(4):
    g = cl[cl["sub"] == s]
    out.append(f"{nm[s]} & {g.EIv_mod.median():.2f} & {g.EIv_nof.median():.2f} & ${g.peak_bias.median():+.2f}$ & {g.tau_ms.median():.2f} & {g.tau_vd_ms.median():.0f}\\\\")
out.append(f"All & {cl.EIv_mod.median():.2f} & {cl.EIv_nof.median():.2f} & ${cl.peak_bias.median():+.2f}$ & {cl.tau_ms.median():.2f} & {cl.tau_vd_ms.median():.0f}\\\\")
open("results/tex_physrows.tex", "w").write("\n".join(out).replace("$+0.00$", "$\\phantom{-}0.00$"))
print("\n".join(out))
