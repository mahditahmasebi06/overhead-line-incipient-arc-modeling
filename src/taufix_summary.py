"""Records whose arc time constant converged below the integration substep, refitted with tau >= h:
compare the objective (both evaluated with the current objective) and the event-level indices."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

X = np.load("data/raw.npz")["X"]
fin = {json.loads(l)["file"]: json.loads(l) for l in open("results/fits_final.jsonl")}
tf = {json.loads(l)["file"]: json.loads(l) for l in open("results/fits_taufix.jsonl")}
st = pd.read_csv("results/seed_stats.csv")
floor = st.J_range.median()
rows = []
for f, r in tf.items():
    ev = F.prepare(X[f - 1]); obj = F.objective_factory(ev)
    J0 = float(obj(np.array(fin[f]["theta"])[:, None])[0]); J1 = float(obj(np.array(r["theta"])[:, None])[0])
    tau1 = 10 ** r["theta"][M.names(r["ground"]).index("tau")]
    rows.append(dict(file=f, sub=r["sub"], J_final=J0, J_taufix=J1, dJ=J1 - J0, tau_ms=tau1 * 1e3,
                     at_bound=r["theta"][M.names(r["ground"]).index("tau")] < -4.8 + .02 * 4,
                     EI_i0=fin[f]["EI_i"], EI_i1=r["EI_i"], EI_q0=fin[f]["EI_q"], EI_q1=r["EI_q"],
                     EI_dv0=fin[f]["EI_dv"], EI_dv1=r["EI_dv"]))
df = pd.DataFrame(rows).sort_values("file"); df.to_csv("results/taufix_summary.csv", index=False)
pd.set_option("display.width", 220)
print(df.round(3).to_string())
print(f"n={len(df)} median dJ={df.dJ.median():.3f}  worse by > seed-range median ({floor:.3f}): {(df.dJ > floor).sum()}"
      f"  better by >: {(df.dJ < -floor).sum()}  tau at new bound: {df.at_bound.sum()}  median tau {df.tau_ms.median():.3f} ms")
for k in ["EI_i", "EI_q", "EI_dv"]:
    print(k, round(df[k + "0"].median(), 3), "->", round(df[k + "1"].median(), 3))
