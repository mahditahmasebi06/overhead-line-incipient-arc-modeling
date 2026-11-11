"""Statistical-rigor checks requested in review: cluster-level medians with bootstrap CIs, bound hits,
sub-step arc time constants, resonances above Nyquist, ringing-frequency consistency, trigger usage."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scipy import stats
import fit as F, model as M, events as E

rng = np.random.default_rng(7)
d = np.load("data/raw.npz"); X = d["X"]
df = pd.read_csv("results/fit_summary.csv")
fin = {json.loads(l)["file"]: json.loads(l) for l in open("results/fits_final.jsonl")}
out = {}

# (a) cluster-level medians with cluster bootstrap 95% CI -------------------------------------------
cols = ["EI_i", "EI_q", "EI_dv", "EI_v", "EI_u0", "EIh1"]
rows = []
for s, g in df.groupby("sub"):
    cl = g.groupby("grp")[cols].median()                       # one value per independent event
    for c in cols:
        v = cl[c].dropna().values
        if len(v) == 0: continue
        bs = [np.median(rng.choice(v, len(v))) for _ in range(4000)]
        rows.append(dict(sub=s, idx=c, n_rec=int(g[c].notna().sum()), n_clu=len(v), med_rec=g[c].median(),
                         med_clu=np.median(v), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         q1=np.percentile(v, 25), q3=np.percentile(v, 75)))
ci = pd.DataFrame(rows); ci.to_csv("results/ci_subtype.csv", index=False)
pd.set_option("display.width", 200)
print(ci.round(3).to_string())

# (b) bound hits ------------------------------------------------------------------------------------
hits = []
for f, r in fin.items():
    for nm, lo, hi, _ in M.spec(r["ground"]):
        v = r["theta"][M.names(r["ground"]).index(nm)]
        hits.append(dict(file=f, ground=r["ground"], p=nm, lo=(v - lo) < .02 * (hi - lo), hi=(hi - v) < .02 * (hi - lo)))
hits = pd.DataFrame(hits); hits["any"] = hits.lo | hits.hi
bh = hits.groupby("p")["any"].mean().sort_values(ascending=False)
print("\nbound-hit rate (within 2% of range):\n", bh.round(2).to_string())
print("overall fraction of parameter values at a bound:", round(hits["any"].mean(), 3))
out["bound_hit_overall"] = float(hits["any"].mean()); out["bound_hit"] = bh.round(3).to_dict()

# (c) sub-step tau and resonance above Nyquist ---------------------------------------------------------
h = 1 / (E.FS * M.SUB)
out["tau_below_h"] = int((df.p_tau < h).sum()); out["h_us"] = h * 1e6
out["fring_above_nyq"] = int((df.f_ring > E.FS / 2).sum())
print("\ntau < h:", out["tau_below_h"], "of", len(df), "  f_LC > Nyquist:", out["fring_above_nyq"])
print("tau<h by subtype:", df[df.p_tau < h].groupby("sub").size().to_dict())

# (d) ringing consistency on subtype-0 records: dominant frequency (>120 Hz) of the measured fault current
#     over the active segment vs 1/(2 pi sqrt(L Cp)) of the identified parameters
rr = []
for _, r in df[df["sub"] == 0].iterrows():
    ev = F.prepare(X[int(r.file) - 1]); o = ev["org"]; c0, c1 = min(ev["cycles"]), max(ev["cycles"])
    seg = ev["i_m"][o + c0 * 82: o + (c1 + 1) * 82]
    Fm = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))); fr = np.fft.rfftfreq(len(seg), 1 / E.FS)
    band = fr > 120; fd = fr[band][np.argmax(Fm[band])]
    rr.append(dict(file=r.file, f_meas=fd, f_lc=r.f_ring))
rr = pd.DataFrame(rr); rr["within25"] = (np.abs(np.minimum(rr.f_lc, 1e9) / rr.f_meas - 1) <= .25)
rho, p = stats.spearmanr(rr.f_meas, rr.f_lc)
out.update(ring_n=len(rr), ring_within25=int(rr.within25.sum()), ring_rho=float(rho), ring_p=float(p),
           ring_fmeas_median=float(rr.f_meas.median()), ring_lc_above_nyq=int((rr.f_lc > E.FS / 2).sum()))
print("\nringing:", {k: out[k] for k in out if k.startswith("ring")})

# (e) triggers and endogenous re-strikes --------------------------------------------------------------
tr = []
for f, r in fin.items():
    ev = F.prepare(X[f - 1])
    tr.append(dict(file=f, sub=r["sub"], ntrig=len(ev["triggers"]), nstr=r["n_strikes"],
                   endo=r["n_strikes"] - 1 - len(ev["triggers"])))
tr = pd.DataFrame(tr)
out.update(rec_with_trig=int((tr.ntrig > 0).sum()), rec_with_endo=int((tr.endo > 0).sum()))
print("\nrecords with exogenous triggers:", out["rec_with_trig"], " with endogenous re-strikes:", out["rec_with_endo"])
print(tr.groupby("sub")[["ntrig", "endo"]].agg(lambda v: (v > 0).sum()))

# (f) J by loop type
J = pd.Series({f: r["J"] for f, r in fin.items()}); gr = pd.Series({f: r["ground"] for f, r in fin.items()})
out.update(J_ground=float(J[gr].median()), J_pp=float(J[~gr].median()))
print("\nmedian J ground/pp:", out["J_ground"], out["J_pp"])
json.dump(out, open("results/rigor.json", "w"), indent=1)
