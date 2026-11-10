"""Evaluate the two model extensions under test.
A) anti-aliasing filter (NEHDA_EXTRA=aa): 15 records, 40 generations, compared with the five NE-HDA seeds
   (rank test as in seeds_summary.py) and on current indices / peak bias.
B) switched zero-sequence losses (NEHDA_EXTRA=gsw): subtype-3 records, warm-started 40-generation runs with and
   without the extension (paired)."""
import os, sys, json, glob, importlib
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))


def load(pattern):
    d = {}
    for p in sorted(glob.glob(pattern)):
        for l in open(p):
            r = json.loads(l); d[r["file"]] = r
    return d


def rank_test(var, seeds, nperm=20000, rng=np.random.default_rng(0)):
    ranks = []
    for f, r in var.items():
        js = np.array([s[f]["J"] for s in seeds if f in s])
        if len(js) < 5: continue
        below = (js < r["J"]).sum(); ties = (js == r["J"]).sum()
        ranks.append(1 + below + ties / 2)
    ranks = np.array(ranks); n = len(ranks); k = len(seeds) + 1
    null = rng.integers(1, k + 1, size=(nperm, n)).mean(1)
    m = ranks.mean(); p = (np.abs(null - (k + 1) / 2) >= abs(m - (k + 1) / 2)).mean()
    return m, p, n


def peak_bias(rec, extra):
    os.environ["NEHDA_EXTRA"] = extra
    import model as M; importlib.reload(M)
    import fit as F; importlib.reload(F)
    X = np.load("data/raw.npz")["X"]
    ev = F.prepare(X[rec["file"] - 1]); th = np.array(rec["theta"])[None]
    i, _, _, _ = M.simulate(th, ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"])
    w = slice(ev["n0"], ev["n0"] + 4 * 82)            # first four cycles from onset, as in phys_table.py
    return float(np.log10(np.abs(i[0, w]).max() + 1e-9) - np.log10(np.abs(ev["i_m"][w]).max() + 1e-9))


if __name__ == "__main__":
    seeds = [load("results/fits_abl_full_p*.jsonl")] + [load(f"results/fits_seed{s}.jsonl") for s in (1, 2, 3, 4)]
    if glob.glob("results/fits_abl_aa.jsonl"):
        aa = load("results/fits_abl_aa.jsonl"); full = seeds[0]
        m, p, n = rank_test(aa, seeds)
        print(f"== A) anti-aliasing filter: {n} records, mean rank {m:.2f} among 5 seeds + variant (null 3.5), p = {p:.3f}")
        rows = []
        for f, r in aa.items():
            js = [s[f]["J"] for s in seeds if f in s]
            names = None
            os.environ["NEHDA_EXTRA"] = "aa"; import model as M; importlib.reload(M)
            fa = 10 ** r["theta"][M.names(r["ground"]).index("f_aa")]
            rows.append((f, r["sub"], r["J"], min(js), max(js), r["EI_i"], full[f]["EI_i"], r["EI_q"], full[f]["EI_q"], fa,
                         peak_bias(r, "aa"), peak_bias(full[f], "")))
        print("file sub  J_aa  [seed min-max]  EI_i aa/full  EI_q aa/full  f_aa(Hz)  peak bias aa/full")
        for x in rows:
            flag = "better" if x[2] < x[3] - .02 else ("worse" if x[2] > x[4] + .02 else "")
            print(f"{x[0]:4d} {x[1]}  {x[2]:.3f} [{x[3]:.3f}-{x[4]:.3f}] {x[5]:.2f}/{x[6]:.2f}  {x[7]:.2f}/{x[8]:.2f}  {x[9]:7.0f}  "
                  f"{x[10]:+.2f}/{x[11]:+.2f} {flag}")
        imp = [x for x in rows if x[1] != 2]
        print("impulsive: median EI_i aa/full", np.median([x[5] for x in imp]).round(3), np.median([x[6] for x in imp]).round(3),
              " peak bias", np.median([x[10] for x in imp]).round(2), np.median([x[11] for x in imp]).round(2),
              " f_aa median", round(float(np.median([x[9] for x in rows]))))
    if glob.glob("results/fits_w3_gsw.jsonl"):
        b = load("results/fits_w3_base.jsonl"); g = load("results/fits_w3_gsw.jsonl")
        os.environ["NEHDA_EXTRA"] = "gsw"; import model as M; importlib.reload(M)
        nm = M.names(True); W = M.W50
        print("== B) switched losses, subtype 3 (paired, warm start, 40 generations)")
        print("file  J base  J gsw   dJ   EI_u0 base/gsw  d0 before  d0 after  switch (ms)")
        d = []
        for f in g:
            if f not in b: continue
            th = dict(zip(nm, g[f]["theta"])); C0 = 10 ** th["C0"]
            d0 = 10 ** th["G"] / (W * C0); d1 = 10 ** th["G1"] / (W * C0)
            dj = g[f]["J"] - b[f]["J"]; d.append((dj, d0, d1, th["d_sw_ms"], b[f].get("EI_u0", np.nan), g[f].get("EI_u0", np.nan)))
            print(f"{f:4d}  {b[f]['J']:.3f}  {g[f]['J']:.3f}  {dj:+.3f}   {d[-1][4]:.2f}/{d[-1][5]:.2f}   {d0:8.3f}  {d1:8.3f}  {th['d_sw_ms']:6.1f}")
        d = np.array(d)
        print(f"records {len(d)}: median dJ {np.median(d[:, 0]):+.3f}; better by >0.05: {(d[:, 0] < -.05).sum()}; "
              f"median damping before/after switch {np.median(d[:, 1]):.3f}/{np.median(d[:, 2]):.3f}; "
              f"median switch delay {np.median(d[:, 3]):.0f} ms; EI_u0 {np.nanmedian(d[:, 4]):.2f} -> {np.nanmedian(d[:, 5]):.2f}")
