"""Fault-point quantities of the fitted model (not measured): gap voltage u_g = e + u and arc current, obtained by
moving from the recorder to the fault through the estimated loop impedance. Prints, per subtype, the arc voltage
while the gap conducts (kV, 10-kV network: 1 p.u. = 8.165 kV phase peak) and the share of the series-impedance drop
between recorder and fault. Usage: python3 src/fault_point.py [fits.jsonl]"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

PU_KV = 10.0 / np.sqrt(3) * np.sqrt(2)
X = np.load("data/raw.npz")["X"]; groups = np.load("data/groups.npy")
rows = []
for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/fits_final.jsonl"):
    r = json.loads(l)
    if "theta" not in r: continue
    ev = F.prepare(X[r["file"] - 1]); th = np.array(r["theta"])[None]
    M.simulate(th, ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"], {"internal": True})
    ug, ia, g = M.INTERNAL["u_gap"][0], M.INTERNAL["i_arc"][0], M.INTERNAL["g"][0]
    on = (g > 0) & (np.abs(ia) > 0.1 * np.abs(ia).max())
    if on.sum() < 2: continue
    p = M.decode(th, ev["ground"])
    rows.append(dict(file=r["file"], grp=int(groups[r["file"] - 1]), sub=r["sub"], ground=ev["ground"],
                     n_on=int(on.sum()), u_arc_kv=float(np.median(np.abs(ug[on]))) * PU_KV,
                     u_arc_pu=float(np.median(np.abs(ug[on]))), i_arc_pk=float(np.abs(ia).max()),
                     R=float(p["R"][0]), X=float(M.W50 * p["L"][0]), beta=float(p["beta"][0]), rho=float(p["rho"][0])))
df = pd.DataFrame(rows); df.to_csv("results/fault_point.csv", index=False)
cl = df.groupby(["sub", "grp"]).median(numeric_only=True).reset_index()
pd.set_option("display.width", 200)
print(cl.groupby("sub")[["u_arc_kv", "u_arc_pu", "i_arc_pk", "rho", "beta", "n_on"]].median().round(3))
print("events:", len(cl), " all: median arc voltage", round(cl.u_arc_kv.median(), 2), "kV")
