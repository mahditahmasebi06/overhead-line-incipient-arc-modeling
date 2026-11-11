"""Prediction of later arc intervals: the parameters are estimated on the first arc intervals of a record
(at least half of its arc samples) and the model is then scored on the remaining intervals, which were not used.
Records with one interval (arc on the monitored feeder burning for more than a cycle; arc behind the recorder): the
first half of the samples of the interval is used for estimation and the second half for scoring.
Usage: python3 src/predict.py <files> <tag> [generations]"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit as F, model as M

MIN_TEST = 4


def split(ev):
    ln = np.array([b - a + 1 for a, b in ev["arcs"]]); cs = np.cumsum(ln)
    k = int(np.searchsorted(cs, 0.5 * cs[-1])) + 1            # first k intervals hold at least half of the samples
    if k >= len(ln) or cs[k - 1] < F.MIN_ARC or cs[-1] - cs[k - 1] < MIN_TEST: return None
    return k


def subset(ev, arcs):
    s = dict(ev); s["arcs"] = arcs; m = np.zeros(len(ev["i_m"]), bool)
    for a, b in arcs: m[a:b + 1] = True
    s["mask"] = m; s["n_arc"] = int(m.sum()); s["q_m"] = M.charge(ev["i_m"], arcs)
    return s


def score(ev, theta, mask):
    io, vo, u0 = F.outputs(ev, np.asarray(theta)[None])
    out = dict(EI_i=float(M.ei(ev["i_m"], io, mask)[0]), EI_q=float(M.ei(ev["q_m"], M.charge(io, ev["arcs"]), mask)[0]),
               EI_dv=float(M.ei(ev["dv_m"], vo, mask)[0]))
    if ev["ground"]: out["EI_u0"] = float(M.ei(ev["u0"], u0, mask)[0])
    return out


if __name__ == "__main__":
    X = np.load(F.DATA)["X"]; ys = np.load(F.DATA)["ys"]
    files = [int(a) for a in sys.argv[1].split(",")]; tag = sys.argv[2]
    maxiter = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    full = {}
    src = "results/best.jsonl" if os.path.exists("results/best.jsonl") else "results/fits_final.jsonl"
    if os.path.exists(src):
        for l in open(src):
            r = json.loads(l)
            if "theta" in r: full[r["file"]] = r["theta"]
    for f in files:
        ev = F.prepare(X[f - 1])
        if ev["n_arc"] < F.MIN_ARC: continue
        if ev["ground"]:
            if len(ev["arcs"]) < 2: continue
            k = split(ev)
            if k is None: continue
            tr = subset(ev, ev["arcs"][:k])
        else:                                                 # split inside the interval(s): first half of the samples
            idx = np.where(ev["mask"])[0]; k = 0
            if len(idx) < 2 * F.MIN_ARC: continue
            tr = dict(ev); m = np.zeros(len(ev["mask"]), bool); m[idx[:len(idx) // 2]] = True
            tr["mask"] = m; tr["n_arc"] = int(m.sum())
        te_mask = ev["mask"] & ~tr["mask"]
        res = F.fit(tr, maxiter=maxiter, seed=int(os.environ.get("SEED", "0")))
        rec = dict(file=f, sub=int(ys[f - 1]), ground=ev["ground"], k_train=k, n_iv=len(ev["arcs"]),
                   n_train=tr["n_arc"], n_test=int(te_mask.sum()), theta=[float(v) for v in res.x],
                   train={k_: v for k_, v in score(tr, res.x, tr["mask"]).items()},
                   test={k_: v for k_, v in score(dict(ev, fit_mask=tr["mask"]), res.x, te_mask).items()})
        if f in full: rec["full_on_test"] = score(ev, full[f], te_mask)
        print(json.dumps(rec), flush=True)
        with open(f"results/predict_{tag}.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
