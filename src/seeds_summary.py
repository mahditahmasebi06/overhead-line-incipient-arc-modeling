"""Optimizer variability (5 DE seeds, 40 generations, 15 records) and its use as a noise floor for the paired
comparisons (classical arc models, ablations). Writes results/seed_stats.csv and results/paired.csv."""
import sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import model as M


def load(pat):
    out = {}
    for p in glob.glob(pat):
        for l in open(p):
            r = json.loads(l)
            if "theta" in r: out[r["file"]] = r
    return out


runs = {0: load("results/fits_abl_full_p*.jsonl")}
for s in (1, 2, 3, 4):
    runs[s] = load(f"results/fits_seed{s}.jsonl")
files = sorted(set.intersection(*[set(v) for v in runs.values()]))
rows = []
for f in files:
    Js = np.array([runs[s][f]["J"] for s in runs]); r0 = runs[0][f]
    th = np.array([runs[s][f]["theta"] for s in runs]); sp = M.spec(r0["ground"])
    rng_ = np.array([hi - lo for _, lo, hi, _ in sp])
    pspread = (th.max(0) - th.min(0)) / rng_                         # parameter spread / search range
    rows.append(dict(file=f, sub=r0["sub"], ground=r0["ground"], J_min=Js.min(), J_med=np.median(Js), J_max=Js.max(),
                     J_range=Js.max() - Js.min(), J_sd=Js.std(ddof=1), **{f"spread_{n}": v for (n, *_), v in zip(sp, pspread)},
                     **{f"EIu0_s{s}": runs[s][f].get("EI_u0", np.nan) for s in runs}))
st = pd.DataFrame(rows); st.to_csv("results/seed_stats.csv", index=False)
pd.set_option("display.width", 220)
print(st[["file", "sub", "J_min", "J_med", "J_max", "J_range", "J_sd"]].round(3).to_string())
print("median J range over 5 seeds:", st.J_range.median().round(3), " median SD:", st.J_sd.median().round(3))
sc = [c for c in st if c.startswith("spread_")]
print("median parameter spread / range over seeds:\n", st[sc].median().sort_values().round(2).to_string())

# paired comparisons against the NE-HDA seed median; 'exceeds' = outside [J_min, J_max] of the 5 seeds
cmp_ = {"Mayr": "mayr", "Cassie": "cassie", "Schwarz": "schwarz", "Kizilcay": "kizilcay"}
pr = []
S = st.set_index("file")
for lab, k in cmp_.items():
    b = load(f"results/fits_base_{k}.jsonl")
    for f in files:
        if f in b:
            J = b[f]["J"]; pr.append(dict(row=lab, kind="model", file=f, dJ=J - S.J_med[f],
                                          outside=(J < S.J_min[f]) or (J > S.J_max[f]), better=J < S.J_min[f], worse=J > S.J_max[f]))
for v, lab in [("norecovery", "- recovery"), ("noescal", "- escalation"), ("nocooling", "- cooling growth"),
               ("nolocalcap", "- local Cp"), ("nonetwork", "- network"), ("novsensor", "- voltage divider"),
               ("2lg", "2LG equivalent")]:
    b = load(f"results/fits_abl_{v}_p*.jsonl")
    for f in files:
        if f in b:
            J = b[f]["J"]; pr.append(dict(row=lab, kind="ablation", file=f, dJ=J - S.J_med[f],
                                          outside=(J < S.J_min[f]) or (J > S.J_max[f]), better=J < S.J_min[f], worse=J > S.J_max[f]))
# network ablation with u0 removed from the objective (fair test on i and dv); reference = full model, same objective
a = load("results/fits_abl_full_nou0_p*.jsonl"); b = load("results/fits_abl_nonetwork_nou0_p*.jsonl")
for f in files:
    if f in a and f in b:
        pr.append(dict(row="- network (J w/o u0)", kind="ablation", file=f, dJ=b[f]["J"] - a[f]["J"],
                       outside=abs(b[f]["J"] - a[f]["J"]) > S.J_range[f], better=b[f]["J"] - a[f]["J"] < -S.J_range[f],
                       worse=b[f]["J"] - a[f]["J"] > S.J_range[f]))
pr = pd.DataFrame(pr); pr.to_csv("results/paired.csv", index=False)
print(pr.groupby("row").agg(n=("dJ", "size"), med_dJ=("dJ", "median"), better=("better", "sum"), worse=("worse", "sum"),
                            inside=("outside", lambda v: (~v).sum())).round(3).to_string())

# rank test: under H0 (alternative run is exchangeable with the 5 NE-HDA seeds) its rank among the 6 values is
# uniform on 1..6; the mean rank over records is compared with its Monte-Carlo null distribution (two-sided).
rng = np.random.default_rng(3); rt = []
runs_by_file = {f: np.array([runs[s][f]["J"] for s in runs]) for f in files}
for row in pr.row.unique():
    if row.startswith("- network (J"): continue
    q = pr[pr.row == row]
    lo_, eq_ = [], []
    for _, z in q.iterrows():
        Jalt = z.dJ + S.J_med[z.file]; Js = runs_by_file[z.file]
        lo_.append(int((Js < Jalt - 1e-9).sum())); eq_.append(int((np.abs(Js - Jalt) <= 1e-9).sum()))
    lo_, eq_ = np.array(lo_), np.array(eq_); n = len(lo_)
    mid = 1 + lo_ + eq_ / 2                                   # mid-ranks for exact ties
    m = mid.mean()
    null = rng.integers(1, 7, size=(200000, n)).mean(1)       # exact null under exchangeability (no ties)
    p = min(1.0, 2 * min((null <= m).mean(), (null >= m).mean()))
    # randomised tie-breaking gives an exactly uniform rank under H0; average the p-value over tie draws
    pr_ = []
    for _ in range(200):
        rr = 1 + lo_ + np.array([rng.integers(0, e + 1) for e in eq_])
        mm = rr.mean(); pr_.append(min(1.0, 2 * min((null <= mm).mean(), (null >= mm).mean())))
    fr = np.array([(pr.loc[(pr.row == row) & (pr.file == f)].outside.iloc[0]) for f in q.file])
    big = (q.dJ.abs() >= .02).values
    rt.append(dict(row=row, n=n, ties=int((eq_ > 0).sum()), mean_rank=round(m, 2), p=round(p, 4), p_rand=round(float(np.mean(pr_)), 4),
                   n_better=int(((q.dJ < 0).values & fr & big).sum()), n_worse=int(((q.dJ > 0).values & fr & big).sum())))
rt = pd.DataFrame(rt); rt.to_csv("results/rank_test.csv", index=False)
print("\nmid-rank of alternative among 5 NE-HDA seeds (H0 mean 3.5); n_better/n_worse: outside the seed range and |dJ| >= 0.02:")
print(rt.to_string())
