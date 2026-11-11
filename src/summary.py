"""All numbers of the paper from the result files. Writes results/summary.json, results/best.jsonl and CSV tables.
Statistics are computed over independent events (a cluster of near-duplicate records is represented by the median
of its records); confidence intervals are percentile bootstrap intervals over events."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import fit as F, model as M, events as E

R = "results"
PU_V = 10e3 / np.sqrt(3) * np.sqrt(2)
RNG = np.random.default_rng(0)
SEEDS = os.environ.get("SEEDS", "final,seed1,seed2,seed3,seed4").split(",")
EQS = ["resistor", "cassie", "mayr", "mayr_g", "schavemaker", "schwarz", "kizilcay", "habedank"]
ABL = ["abl_nolocalcap", "abl_src", "abl_novsensor", "abl_noct", "abl_aa", "abl_point"]
# classes: ground loops; phase-to-phase loops with the arc on the monitored feeder ("phase_long", the arcs burn for
# more than a cycle) and with the arc behind the recorder ("phase_short"); see events.py (direction of the
# superimposed energy at the recorder)


def load(tag, pre="fits"):
    p = f"{R}/{pre}_{tag}.jsonl"
    if not os.path.exists(p): return {}
    out = {}
    for l in open(p):
        r = json.loads(l)
        if not r.get("skipped"): out[r["file"]] = r
    return out


def klass(row):
    if row["loop"] == "ground": return "ground"
    return "phase_short" if row["behind"] else "phase_long"


def nb(f):
    """Parameter names and search bounds of the reference model of record f."""
    g = use.loc[f, "loop"] == "ground"; bh = bool(use.loc[f, "behind"]); a = "mayr" if (g or bh) else "mayr_g"
    return M.names(g, a, bh), np.array(M.bounds(g, a, bh))


def ev_median(df, col, by="grp"):
    return df.groupby(by)[col].median().dropna().values


def boot(x, f=np.median, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0: return [float("nan")] * 3
    if len(x) == 1: return [float(x[0])] * 3
    b = [f(RNG.choice(x, len(x))) for _ in range(n)]
    return [float(f(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def phys(r):
    """Estimated parameters in physical units."""
    bh = bool(r.get("behind", False))
    p = M.decode(np.array(r["theta"])[None], r["ground"], r.get("arc", "mayr"), bh); o = {}
    o["L_mH"] = np.nan if bh else float(p["L"][0] * PU_V * 1e3); o["R_ohm"] = float(p["R"][0] * PU_V); o["rho"] = float(p["rho"][0])
    o["Cp_uF"] = float(p["Cp"][0] / PU_V * 1e6); o["beta"] = float(p["beta"][0]); o["d_on"] = float(p["d_on"][0])
    if "tau" in p: o["tau_ms"] = float(p["tau"][0] * 1e3)
    if "P0" in p: o["P0_kW"] = float(p["P0"][0] * PU_V / 1e3)
    o["tau_ct_ms"] = float(p["tau_ct"][0] * 1e3) if "tau_ct" in p else np.nan; o["tau_vd_ms"] = float(p["tau_vd"][0] * 1e3)
    if bh:                                           # monitored feeder (least squares inside the estimation)
        o["Rl_ohm"] = float(r["Rl"] * PU_V); o["tau_l_ms"] = float(r["tau_l"] * 1e3); o["Cl_uF"] = float(r["Cl"] / PU_V * 1e6)
    if "Cs" in p: o["Cs_uF"] = float(p["Cs"][0] / PU_V * 1e6)
    if r["ground"]:
        o["C0_uF"] = float(p["C0"][0] / PU_V * 1e6); o["alpha"] = float(p["alpha"][0])
        o["zeta0"] = float(p["G"][0] / (M.W50 * p["C0"][0]))
    return o


S = {}
arc = pd.read_csv(f"{R}/arc_data.csv"); arc["klass"] = arc.apply(klass, axis=1)
use = arc[arc.usable].set_index("file")
S["data"] = dict(records=int(len(arc)), usable=int(len(use)), events=int(use.grp.nunique()),
                 unusable=arc[~arc.usable].groupby("loop").size().to_dict(),
                 by_class={k: dict(records=int(len(g)), events=int(g.grp.nunique()), n_arc_med=float(g.n_arc.median()),
                                   n_arc_min=int(g.n_arc.min()), n_arc_max=int(g.n_arc.max()),
                                   n_iv_med=float(g.n_iv.median()), len_med_ms=float(g.med_len.median() / 4.096),
                                   maxlen_med_ms=float(g.max_len.median() / 4.096), peak_med=float(g.peak.median()),
                                   subtypes=g.groupby("sub").size().to_dict())
                           for k, g in use.groupby("klass")},
                 by_loop={k: dict(records=int(len(g)), events=int(g.grp.nunique())) for k, g in use.groupby("loop")})

# ---------------------------------------------------------------- five restarts, best of five
runs = {t: load(t) for t in SEEDS}; runs = {t: v for t, v in runs.items() if v}
files = sorted(set.intersection(*[set(v) for v in runs.values()])) if runs else []
best = {}; seedJ = {}
for f in files:
    js = [runs[t][f]["J"] for t in runs]; seedJ[f] = js
    t = list(runs)[int(np.argmin(js))]; best[f] = dict(runs[t][f], seed_tag=t)
with open(f"{R}/best.jsonl", "w") as fh:
    for f in files: fh.write(json.dumps(best[f]) + "\n")
rows = []
for f in files:
    r = best[f]; a = use.loc[f]
    rows.append(dict(file=f, grp=int(a.grp), sub=int(a["sub"]), loop=a["loop"], klass=a.klass, n_arc=int(a.n_arc),
                     n_iv=int(a.n_iv), max_len=int(a.max_len), med_len=float(a.med_len), J=r["J"],
                     J_range=float(max(seedJ[f]) - min(seedJ[f])), J_med=float(np.median(seedJ[f])),
                     **{k: r.get(k, np.nan) for k in ("EI_i", "EI_q", "EI_dv", "EI_v", "EI_v0", "EI_u0", "R2_i", "R2_dv",
                                                      "u_arc_kv", "i_arc_pk", "peak_bias")}, **{"Cs_uF": np.nan, **phys(r)}))
    if r.get("behind"): rows[-1]["EI_q"] = np.nan        # the recorded current carries no arc charge
df = pd.DataFrame(rows); df.to_csv(f"{R}/fit_summary.csv", index=False)
S["n_seeds"] = len(runs); S["fit"] = {}
IDX = ["EI_i", "EI_q", "EI_dv", "EI_v", "EI_v0", "EI_u0", "R2_i", "R2_dv", "peak_bias", "J_range"]
if len(df):
    for k, g in list(df.groupby("klass")) + [("all", df)] + [("phase", df[df.loop == "phase"])]:
        S["fit"][k] = dict(records=int(len(g)), events=int(g.grp.nunique()),
                           **{c: boot(ev_median(g, c)) for c in IDX if g[c].notna().any()})
    PH = ["L_mH", "R_ohm", "rho", "Cp_uF", "Cs_uF", "beta", "d_on", "tau_ms", "P0_kW", "tau_ct_ms", "tau_vd_ms", "C0_uF", "alpha", "zeta0",
          "u_arc_kv", "i_arc_pk", "Rl_ohm", "tau_l_ms", "Cl_uF"]
    for c in PH:
        if c not in df: df[c] = np.nan
    S["phys"] = {k: {c: [float(np.nanpercentile(ev_median(g, c), q)) for q in (25, 50, 75)] for c in PH if g[c].notna().any()}
                 for k, g in df.groupby("klass")}
    # noise floor of the current index and charge/voltage consistency of ground-loop intervals
    X = np.load(F.DATA)["X"]; nf = []; cons = []
    for f in files:
        ev = F.prepare(X[f - 1]); m = ev["mask"]
        pre = ev["dv_m"][max(0, ev["n0"] - 82):ev["n0"] - 2]; sv = 1.4826 * np.median(np.abs(pre - np.median(pre)))
        nf.append(dict(file=f, floor_i=float(ev["sigma"] * np.sqrt(2 / np.pi) * m.sum() / np.abs(ev["i_m"][m]).sum()),
                       floor_dv=float(sv * np.sqrt(2 / np.pi) * m.sum() / np.abs(ev["dv_m"][m]).sum())))
        if ev["ground"] and len(ev["arcs"]) >= 4:
            dq = [ev["i_m"][a:b + 1].sum() / E.FS for a, b in ev["arcs"]]
            dq_raw = [ev["i_raw"][a:b + 1].sum() / E.FS for a, b in ev["arcs"]]
            du = [ev["u0"][min(b + 1, len(m) - 1)] - ev["u0"][a - 1] for a, b in ev["arcs"]]
            cons.append(dict(file=f, n=len(dq), rho=float(stats.spearmanr(dq, du)[0]), rho_raw=float(stats.spearmanr(dq_raw, du)[0]),
                             same_sign=float(np.mean(np.sign(dq) == np.sign(np.median(np.array(dq) / np.array(du))) * np.sign(du)))))
    nf = pd.DataFrame(nf).set_index("file"); df["floor_i"] = df.file.map(nf.floor_i)
    df["floor_dv"] = df.file.map(nf.floor_dv)
    S["noise_floor_i"] = {k: float(np.median(ev_median(g, "floor_i"))) for k, g in df.groupby("klass")}
    S["noise_floor_dv"] = {k: float(np.median(ev_median(g, "floor_dv"))) for k, g in df.groupby("klass")}
    if cons:
        c = pd.DataFrame(cons); c.to_csv(f"{R}/charge_consistency.csv", index=False)
        S["charge_consistency"] = dict(records=int(len(c)), abs_rho_med=float(c.rho.abs().median()), abs_rho_raw_med=float(c.rho_raw.abs().median()),
                                       n_abs_rho_gt_0p8=int((c.rho.abs() > 0.8).sum()), same_sign_med=float(c.same_sign.median()))
    # seed spread of the parameters (range across restarts, fraction of the search range) and of the arc voltage
    sp = []
    for f in files:
        nm, b = nb(f)
        th = np.array([runs[t][f]["theta"] for t in runs]); rg = (th.max(0) - th.min(0)) / (b[:, 1] - b[:, 0])
        ua = np.array([runs[t][f]["u_arc_kv"] for t in runs], float); ua = ua[np.isfinite(ua) & (ua > 0)]
        # restarts that reach the best objective within 0.02
        js = np.array(seedJ[f]); near = js <= js.min() + 0.02
        rg2 = (th[near].max(0) - th[near].min(0)) / (b[:, 1] - b[:, 0]) if near.sum() >= 2 else np.full(len(nm), np.nan)
        un = np.array([runs[t][f]["u_arc_kv"] for t, k in zip(runs, near) if k], float); un = un[np.isfinite(un) & (un > 0)]
        sp.append(dict(file=f, grp=int(use.loc[f, "grp"]), klass=use.loc[f, "klass"], n_near=int(near.sum()),
                       u_arc_ratio=float(ua.max() / ua.min()) if len(ua) >= 2 else np.nan,
                       u_arc_ratio_near=float(un.max() / un.min()) if len(un) >= 2 else np.nan,
                       **{f"sp_{n}": float(v) for n, v in zip(nm, rg)}, **{f"sn_{n}": float(v) for n, v in zip(nm, rg2)}))
    sp = pd.DataFrame(sp); sp.to_csv(f"{R}/seed_spread.csv", index=False)
    S["seed_spread"] = {k: {c[3:]: float(np.nanmedian(ev_median(g, c))) for c in sp.columns if c.startswith("sp_") and g[c].notna().any()}
                        for k, g in sp.groupby("klass")}
    S["seed_spread_near"] = {k: dict(n_records=int((g.n_near >= 2).sum()),
                                     **{c[3:]: float(np.nanmedian(g[c])) for c in sp.columns if c.startswith("sn_") and g[c].notna().any()})
                             for k, g in sp.groupby("klass")}
    S["u_arc"] = {k: dict(kv=boot(ev_median(df[df.klass == k], "u_arc_kv")), i_pk=boot(ev_median(df[df.klass == k], "i_arc_pk")),
                          seed_ratio_med=float(np.nanmedian(ev_median(g, "u_arc_ratio"))),
                          seed_ratio_max=float(np.nanmax(g.u_arc_ratio)),
                          near_ratio_med=float(np.nanmedian(g.u_arc_ratio_near)) if g.u_arc_ratio_near.notna().any() else float("nan"),
                          near_n=int(g.u_arc_ratio_near.notna().sum()))
                  for k, g in sp.groupby("klass")}


# ---------------------------------------------------------------- arc voltage among all equally good runs
if len(df):
    eqr = {e: load(f"arc_{e}") for e in EQS}; rows = []
    for f in files:
        js = [(runs[t][f]["J"], runs[t][f]["u_arc_kv"]) for t in runs] + [(eqr[e][f]["J"], eqr[e][f]["u_arc_kv"]) for e in EQS if f in eqr[e]]
        jb = min(j for j, _ in js); u = np.array([v for j, v in js if j <= jb + 0.02], float); u = u[np.isfinite(u) & (u > 0)]
        rows.append(dict(file=f, grp=int(use.loc[f, "grp"]), klass=use.loc[f, "klass"], n=len(u),
                         ratio=float(u.max() / u.min()) if len(u) >= 2 else np.nan, umin=float(u.min()) if len(u) else np.nan,
                         umax=float(u.max()) if len(u) else np.nan))
    d = pd.DataFrame(rows); d.to_csv(f"{R}/u_arc_equiv.csv", index=False)
    S["u_arc_equiv"] = {k: dict(records=int(g.ratio.notna().sum()), n_runs_med=float(g.n.median()), ratio_med=float(np.nanmedian(ev_median(g, "ratio"))),
                                ratio_max=float(g.ratio.max()), umin_med=float(np.nanmedian(ev_median(g, "umin"))), umax_med=float(np.nanmedian(ev_median(g, "umax"))))
                        for k, g in d.groupby("klass")}

# ---------------------------------------------------------------- alternatives against the five restarts
def versus(tag, ref_runs=None, files_sub=None):
    alt = load(tag); ref_runs = ref_runs or runs
    if not alt or not ref_runs: return None
    rows = []
    for f in sorted(set(alt) & set(files)):
        if files_sub is not None and f not in files_sub: continue
        js = np.array([ref_runs[t][f]["J"] for t in ref_runs if f in ref_runs[t]]); ja = alt[f]["J"]
        rank = 1 + (js < ja).sum() + 0.5 * (js == ja).sum()
        rows.append(dict(file=f, grp=int(use.loc[f, "grp"]), klass=use.loc[f, "klass"], J=ja, dJ=ja - np.median(js), dJbest=ja - js.min(),
                         rank=rank, better=bool(ja < js.min() - 0.02), worse=bool(ja > js.max() + 0.02),
                         **{k: alt[f].get(k, np.nan) for k in ("EI_i", "EI_q", "EI_dv", "EI_u0", "R2_i", "u_arc_kv")}))
    if not rows: print("versus: no common records for", tag); return None
    d = pd.DataFrame(rows); d.to_csv(f"{R}/vs_{tag}.csv", index=False); out = {}
    for k, g in list(d.groupby("klass")) + [("all", d)]:
        er = g.groupby("grp")["rank"].mean().values - (len(ref_runs) + 2) / 2
        p = float(stats.wilcoxon(er).pvalue) if len(er) >= 6 and np.any(er != 0) else float("nan")
        out[k] = dict(records=int(len(g)), events=int(g.grp.nunique()), dJ=boot(ev_median(g, "dJ")), mean_rank=float(g.groupby("grp")["rank"].mean().mean()),
                      p=p, better=int(g.better.sum()), worse=int(g.worse.sum()),
                      **{c: float(np.nanmedian(ev_median(g, c))) for c in ("EI_i", "EI_q", "EI_dv", "EI_u0") if g[c].notna().any()})
    return out


S["equations"] = {e: versus(f"arc_{e}") for e in EQS}
S["equations"] = {k: v for k, v in S["equations"].items() if v}
S["ablation"] = {a: versus(a) for a in ABL}; S["ablation"] = {k: v for k, v in S["ablation"].items() if v}
# return path: with u0 in J (reference: five restarts) and without u0 in J (reference: abl_nou0)
nn, nu = load("abl_nonetwork"), load("abl_nou0")
if nn and nu and len(df):
    rows = []
    for f in sorted(set(nn) & set(nu) & set(files)):
        rows.append(dict(file=f, grp=int(use.loc[f, "grp"]), dJ=nn[f]["J"] - nu[f]["J"], dv_without=nn[f]["EI_dv"], dv_with=nu[f]["EI_dv"],
                         q_without=nn[f]["EI_q"], q_with=nu[f]["EI_q"], J_range=float(df.set_index("file").loc[f, "J_range"])))
    d = pd.DataFrame(rows); d.to_csv(f"{R}/vs_nonetwork.csv", index=False)
    S["return_path"] = dict(records=int(len(d)), events=int(d.grp.nunique()), dJ=boot(ev_median(d, "dJ")),
                            n_gt_seed=int((d.dJ > d.J_range).sum()), n_better_without=int((d.dJ < -d.J_range).sum()),
                            dv_with=float(np.median(ev_median(d, "dv_with"))), dv_without=float(np.median(ev_median(d, "dv_without"))),
                            q_with=float(np.median(ev_median(d, "q_with"))), q_without=float(np.median(ev_median(d, "q_without"))))

# ---------------------------------------------------------------- pre-processing settings
W = {}
for tag in ["win_kr05", "win_kr20", "win_gap2", "win_gap8", "win_pre1", "win_pre3", "win_slow31", "win_slow61", "win_bgap20", "win_bgap82"]:
    alt = load(tag)
    if not alt or not len(df): continue
    rows = []
    for f in sorted(set(alt) & set(files)):
        nm, b = nb(f)
        d = np.abs(np.array(alt[f]["theta"]) - np.array(best[f]["theta"])) / (b[:, 1] - b[:, 0])
        grp_of = {n: k for k, v in M.GROUPS.items() for n in v}
        o = dict(file=f, grp=int(use.loc[f, "grp"]), klass=use.loc[f, "klass"], n_arc=alt[f]["n_arc"], n_arc_ref=int(use.loc[f, "n_arc"]),
                 changed=bool(alt[f]["n_arc"] != use.loc[f, "n_arc"] or alt[f]["n_iv"] != use.loc[f, "n_iv"]) or tag.startswith("win_pre"),
                 dEI_q=np.nan if use.loc[f, "behind"] else alt[f]["EI_q"] - best[f]["EI_q"], dEI_dv=alt[f]["EI_dv"] - best[f]["EI_dv"], dEI_i=alt[f]["EI_i"] - best[f]["EI_i"])
        for gk in ("path", "arc", "return", "sensor"):
            v = [d[i] for i, n in enumerate(nm) if grp_of.get(n) == gk]
            o[f"mv_{gk}"] = float(np.median(v)) if v else np.nan
        rows.append(o)
    d = pd.DataFrame(rows); d.to_csv(f"{R}/vs_{tag}.csv", index=False); ch = d[d.changed]
    W[tag] = dict(usable=int(len(alt)), compared=int(len(d)), changed=int(len(ch)), lost=int(len(set(files) - set(alt))),
                  gained=int(len(set(alt) - set(files))),
                  **{c: float(np.nanmedian(ch[c])) if len(ch) else float("nan") for c in ("mv_path", "mv_arc", "mv_return", "mv_sensor")},
                  **{c: float(np.nanmedian(ch[c].abs())) if len(ch) else float("nan") for c in ("dEI_q", "dEI_dv", "dEI_i")})
S["settings"] = W
if len(df) and "final" in runs and len(runs) >= 2:   # reference: the seed-0 restart against the best of the other restarts
    rows = []
    for f in files:
        nm, b = nb(f); grp_of = {n: k for k, v in M.GROUPS.items() for n in v}
        oth = [t for t in runs if t != "final"]; r0 = runs["final"][f]; rb = min((runs[t][f] for t in oth), key=lambda x: x["J"])
        d = np.abs(np.array(r0["theta"]) - np.array(rb["theta"])) / (b[:, 1] - b[:, 0])
        r = dict(file=f, dEI_q=np.nan if use.loc[f, "behind"] else abs(r0["EI_q"] - rb["EI_q"]), dEI_dv=abs(r0["EI_dv"] - rb["EI_dv"]), dEI_i=abs(r0["EI_i"] - rb["EI_i"]))
        for gk in ("path", "arc", "return", "sensor"):
            v = [d[i] for i, n in enumerate(nm) if grp_of.get(n) == gk]; r[f"mv_{gk}"] = float(np.median(v)) if v else np.nan
        rows.append(r)
    d = pd.DataFrame(rows); S["settings_ref_restarts"] = {c: float(np.nanmedian(d[c])) for c in d.columns if c != "file"}

# ---------------------------------------------------------------- prediction of later intervals
P = [json.loads(l) for l in open(f"{R}/predict_p.jsonl")] if os.path.exists(f"{R}/predict_p.jsonl") else []
if P and len(df):
    rows = []
    for r in P:
        if r["file"] not in use.index: continue
        o = dict(file=r["file"], grp=int(use.loc[r["file"], "grp"]), klass=use.loc[r["file"], "klass"], n_train=r["n_train"], n_test=r["n_test"])
        for k in ("EI_i", "EI_q", "EI_dv", "EI_u0"):
            o[f"tr_{k}"] = r["train"].get(k, np.nan); o[f"te_{k}"] = r["test"].get(k, np.nan); o[f"fu_{k}"] = r.get("full_on_test", {}).get(k, np.nan)
        if use.loc[r["file"], "behind"]: o["tr_EI_q"] = o["te_EI_q"] = o["fu_EI_q"] = np.nan
        rows.append(o)
    d = pd.DataFrame(rows); d.to_csv(f"{R}/predict_summary.csv", index=False)
    S["predict"] = {k: dict(records=int(len(g)), events=int(g.grp.nunique()),
                            **{c: float(np.nanmedian(ev_median(g, c))) for c in d.columns if c[:3] in ("tr_", "te_", "fu_") and g[c].notna().any()})
                    for k, g in list(d.groupby("klass")) + [("all", d)]}

# ---------------------------------------------------------------- blind recovery
Rv = [json.loads(l) for l in open(f"{R}/recover_r.jsonl")] if os.path.exists(f"{R}/recover_r.jsonl") else []
if Rv and len(df):
    rows = []
    for r in Rv:
        if r["file"] not in use.index: continue
        nm, b = nb(r["file"]); g_ = r["ground"]; bh = bool(use.loc[r["file"], "behind"])
        sp = M.spec(g_, "mayr" if (g_ or bh) else "mayr_g", bh)
        err = np.abs(np.array(r["est"]) - np.array(r["true"]))
        o = dict(file=r["file"], grp=int(use.loc[r["file"], "grp"]), klass=use.loc[r["file"], "klass"], reached=bool(r["J_est"] <= r["J_true"] + 1e-9),
                 J_true=r["J_true"], J_est=r["J_est"], EI_i=r["EI_i"], EI_q=r["EI_q"] if not use.loc[r["file"], "behind"] else np.nan,
                 u_ratio=float(r["u_arc_est"] / r["u_arc_true"]) if r.get("u_arc_true") and r.get("u_arc_est") and r["u_arc_true"] > 0 else np.nan)
        for i, s in enumerate(sp):
            o[f"e_{s[0]}"] = float(err[i] / (b[i, 1] - b[i, 0])); o[f"ok_{s[0]}"] = bool(err[i] <= (0.3 if s[3] else 0.1 * (b[i, 1] - b[i, 0])))
        # resistance: R = rho w L
        if "L" in nm:
            iL, ir = nm.index("L"), nm.index("rho")
            o["ok_R"] = bool(abs((r["est"][ir] + r["est"][iL]) - (r["true"][ir] + r["true"][iL])) <= 0.3)
        rows.append(o)
    d = pd.DataFrame(rows); d.to_csv(f"{R}/recover_summary.csv", index=False)
    S["recover"] = {k: dict(records=int(len(g)), reached=int(g.reached.sum()), EI_i=float(g.EI_i.median()), EI_q=float(g.EI_q.median()),
                            u_within_25pct=int(((g.u_ratio > 0.8) & (g.u_ratio < 1.25)).sum()), u_n=int(g.u_ratio.notna().sum()),
                            ok={c[3:]: [int(g[c].dropna().astype(bool).sum()), int(g[c].notna().sum())] for c in d.columns if c.startswith("ok_") and g[c].notna().any()},
                            EI_q_n=int(g.EI_q.notna().sum()),
                            err={c[2:]: float(g[c].median()) for c in d.columns if c.startswith("e_") and g[c].notna().any()})
                    for k, g in list(d.groupby("klass")) + [("all", d)]}

json.dump(S, open(f"{R}/summary.json", "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
