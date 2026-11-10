"""Table: voltage index against a no-fault predictor, peak-current bias and identified physics, at event
(cluster) level. Usage: python3 src/phys_table.py [fits.jsonl]"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M, events as E

src = sys.argv[1] if len(sys.argv) > 1 else "results/fits_final.jsonl"
X = np.load("data/raw.npz")["X"]; groups = np.load("data/groups.npy")
h = 1 / (E.FS * M.SUB); rows = []
for l in open(src):
    r = json.loads(l)
    if "theta" not in r: continue
    f = r["file"]; ev = F.prepare(X[f - 1]); th = np.array(r["theta"])
    io, vo, u0, _ = M.simulate(th[None], ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"])
    c, o = ev["cycles"], ev["org"]
    ei_nof = float(M.ei(ev["v_m"], ev["e"][None], c, org=o)[0])
    ei_mod = float(M.ei(ev["v_m"], vo + ev["e"], c, org=o)[0])
    w = slice(ev["n0"], ev["n0"] + 4 * 82)
    pk = np.log10(np.abs(io[0, w]).max() + 1e-9) - np.log10(np.abs(ev["i_m"][w]).max() + 1e-9)
    p = M.decode(th[None], ev["ground"])
    rows.append(dict(file=f, grp=int(groups[f - 1]), sub=r["sub"], ground=ev["ground"], EIv_nof=ei_nof, EIv_mod=ei_mod,
                     peak_bias=pk, damp0=float(p["G"][0] / (M.W50 * p["C0"][0])) if ev["ground"] else np.nan, tau_ms=float(p["tau"][0]) * 1e3,
                     tau_sub=float(p["tau"][0]) < h, J=r["J"], tau_vd_ms=float(p["tau_vd"][0]) * 1e3))
df = pd.DataFrame(rows); df.to_csv("results/phys_table.csv", index=False)
cl = df.groupby(["sub", "grp"]).median(numeric_only=True).reset_index()
out = cl.groupby("sub")[["EIv_mod", "EIv_nof", "peak_bias", "damp0", "tau_ms", "tau_vd_ms"]].median()
out.loc["all"] = cl[["EIv_mod", "EIv_nof", "peak_bias", "damp0", "tau_ms", "tau_vd_ms"]].median()
out["n_ev"] = list(cl.groupby("sub").size()) + [len(cl)]
out["n_ground_ev"] = list(cl.groupby("sub").ground.sum()) + [int(cl.ground.sum())]
pd.set_option("display.width", 200)
print(out.round(3).to_string())
print("tau below sub-step:", int(df.tau_sub.sum()), "records")
# zero-sequence damping d0 = G/(w C0) of the coil-grounded return path (ground events)
g = cl[cl.ground > 0]
print("ground events:", len(g), " median d0:", round(g.damp0.median(), 3), " d0 > 0.2:", int((g.damp0 > .2).sum()))
print(g.groupby("sub").damp0.describe().round(3))
