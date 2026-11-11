"""Worked examples on two field records: convergence of the estimation over the generations (five restarts),
the estimate, and the influence of each parameter on the recorder signals around the estimate.
Writes results/case.json and results/case_waves.npz."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fit as F, model as M

CASES = [int(x) for x in os.environ.get("CASES", "215,95").split(",")]
SEEDS = [0, 1, 2, 3, 4]
X = np.load(F.DATA)["X"]; out = {}; waves = {}
for f in CASES:
    ev = F.prepare(X[f - 1]); g = ev["ground"]; bh = ev["behind"]; arc, _ = F.reference(ev)
    nm = F.names(ev); b = np.array(F.bounds(ev)); sp = M.spec(g, arc, bh)
    hist = {}; ests = {}
    for sd in SEEDS:
        h = []
        def cb(intermediate_result): h.append(float(intermediate_result.fun))
        res = F.fit(ev, seed=sd, callback=cb); hist[sd] = h; ests[sd] = dict(J=float(res.fun), theta=[float(v) for v in res.x], nfev=int(res.nfev))
    sb = min(ests, key=lambda k: ests[k]["J"]); th = np.array(ests[sb]["theta"])
    obj = F.objective_factory(ev); J0 = float(obj(th[:, None])[0])
    # one-at-a-time perturbations: +-0.3 decades (log parameters) or +-10 % of the range (linear parameters)
    sens = {}; W = {}
    for i, s in enumerate(sp):
        step = 0.3 if s[3] else 0.1 * (b[i, 1] - b[i, 0]); row = {}
        for sgn in (-1, 1):
            t2 = th.copy(); t2[i] = np.clip(t2[i] + sgn * step, b[i, 0], b[i, 1])
            row["minus" if sgn < 0 else "plus"] = float(obj(t2[:, None])[0]) - J0
            io, vo, u0 = F.outputs(ev, t2[None]); W[f"{f}_{s[0]}_{'m' if sgn < 0 else 'p'}"] = np.stack([io[0], vo[0], u0[0]])
        sens[s[0]] = row
    io, vo, u0 = F.outputs(ev, th[None]); W[f"{f}_best"] = np.stack([io[0], vo[0], u0[0]])
    m, _ = F.evaluate(ev, th)
    W[f"{f}_ug"] = M.INTERNAL["u_gap"][0].copy(); W[f"{f}_ia"] = M.INTERNAL["i_arc"][0].copy()
    waves.update(W)
    out[f] = dict(names=nm, behind=bool(bh), arc=arc, best_seed=sb, J=J0, est=ests, hist=hist, sens=sens, metrics=m, phys=None)
    print(f, "best seed", sb, "J", round(J0, 4), {k: round(v["J"], 4) for k, v in ests.items()}, flush=True)
json.dump(out, open("results/case.json", "w"), indent=1)
np.savez_compressed("results/case_waves.npz", **waves)
