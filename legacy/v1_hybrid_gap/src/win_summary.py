"""Sensitivity of the estimates to the pre-processing / window settings (one setting changed at a time, 15 records,
40 generations). For each variant and parameter group: median change of the estimate relative to the baseline run
(same budget, default settings), in fractions of the search range, against the median seed-to-seed change; and the
median fit indices. Writes results/win_sensitivity.csv."""
import os, sys, json, glob, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import model as M

GROUPS = {"recorder-to-fault path": ["delta_ms", "beta", "L", "rho", "Cp"], "return path": ["C0", "G", "alpha"],
          "gap": ["tau", "P0", "tauP", "Umin", "dU", "tau_r"], "recorder": ["tau_ct", "tau_vd"]}


def load(pattern):
    d = {}
    for p in sorted(glob.glob(pattern)):
        for l in open(p):
            r = json.loads(l); d[r["file"]] = r
    return d


def rel(a, b):
    """per-parameter |a - b| / range for two records of the same file."""
    nm = M.names(a["ground"]); bd = M.bounds(a["ground"])
    return {n: abs(x - y) / (hi - lo) for n, x, y, (lo, hi) in zip(nm, a["theta"], b["theta"], bd)}


base = load("results/fits_abl_full_p*.jsonl")
seeds = [base] + [load(f"results/fits_seed{s}.jsonl") for s in (1, 2, 3, 4)]
# seed-to-seed reference: all pairs of the five seeds
ref = {g: [] for g in GROUPS}
for a, b in itertools.combinations(seeds, 2):
    for f in base:
        d = rel(a[f], b[f])
        for g, ps in GROUPS.items():
            ref[g] += [d[p] for p in ps if p in d]
rows = [dict(variant="seed-to-seed (reference)", **{g: np.median(v) for g, v in ref.items()})]
import importlib, events as E, fit as F
X = np.load("data/raw.npz")["X"]


def prep_all(win):
    os.environ["NEHDA_WIN"] = win; importlib.reload(E); importlib.reload(F)
    return {f: F.prepare(X[f - 1]) for f in base}


def key(ev):
    return (tuple(ev["cycles"]), tuple(ev["triggers"]), ev["org"], float(np.round(ev["e"][ev["n0"] + 40], 6)))


ref_ev = {f: key(ev) for f, ev in prep_all("").items()}
for p in sorted(glob.glob("results/fits_win_*.jsonl")):
    var = load(p); name = p.split("fits_win_")[1][:-6].replace("_", "=", 1).replace("_", ".")
    evs = prep_all(name.replace("=", "=", 1))
    hit = [f for f in var if key(evs[f]) != ref_ev[f]]
    var = {f: var[f] for f in hit}
    acc = {g: [] for g in GROUPS}
    for f, r in var.items():
        d = rel(r, base[f])
        for g, ps in GROUPS.items():
            acc[g] += [d[q] for q in ps if q in d]
    row = dict(variant=name, n=len(hit), **{g: (np.median(v) if v else np.nan) for g, v in acc.items()})
    for k in ("EI_q", "EI_dv", "EI_u0", "EI_i"):
        row[k] = np.nanmedian([r.get(k, np.nan) for r in var.values()])
        row[k + "_base"] = np.nanmedian([base[f].get(k, np.nan) for f in var])
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv("results/win_sensitivity.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print(df.round(3).to_string(index=False))
