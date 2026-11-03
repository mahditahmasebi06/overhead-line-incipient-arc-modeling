"""LEGACY (provenance only): first identification run "v2" (no escalation, objective EI_i + EI_dv (+ EI_u0),
episode-based triggers) that produced results/fits_v2.jsonl. Its parameter vectors are re-scored with the current
objective by src/merge.py (dU = 0 inserted)."""
import sys, json, time, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scipy.optimize import differential_evolution
import events as E, model_v2 as M


def prepare(raw):
    ev = E.extract(raw)
    cyc = [int(c) for c in np.where(ev["active"])[0]]
    trig = []
    for (a, b) in ev["episodes"][1:]:
        o = ev["org"]; sl = slice(o + a * E.NCYC, o + (b + 1) * E.NCYC)
        seg = np.abs(ev["i_m"][sl])
        trig.append(o + a * E.NCYC + int(np.argmax(seg > 0.5 * seg.max())))
    ev["cycles"] = cyc; ev["triggers"] = trig
    ev["n_start"] = max(0, ev["n0"] - 41)
    return ev


def objective_factory(ev, mech=None):
    def f(theta):                                  # theta (D, S) from scipy vectorised DE
        th = theta.T
        io, vo, u0, _ = M.simulate(th, ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"], mech)
        J = M.ei(ev["i_m"], io, ev["cycles"], org=ev["org"]) + M.ei(ev["dv_m"], vo, ev["cycles"], org=ev["org"])
        if ev["ground"]:
            J = J + M.ei(ev["u0"], u0, ev["cycles"], org=ev["org"])
        return np.where(np.isfinite(J), J, 1e6)
    return f


def informed_seeds(ev, n, rng):
    """Physics-informed starting points (system-identification heuristics from the record itself)."""
    names = M.names(ev["ground"]); b = np.array(M.bounds(ev["ground"]))
    o = ev["org"]; c0 = min(ev["cycles"]); c1 = max(ev["cycles"])
    seg = ev["i_m"][o + c0 * 82: o + (c1 + 1) * 82]
    F = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))); fr = np.fft.rfftfreq(len(seg), 1 / E.FS)
    band = fr > 120; f_r = fr[band][np.argmax(F[band])] if band.any() else 500.0
    seeds = []
    for k in range(n):
        th = rng.uniform(b[:, 0], b[:, 1])
        d = dict(zip(names, th))
        Lg = rng.uniform(-6.5, -4); d["L"] = Lg
        if rng.random() < 0.6:                                   # ringing at the observed frequency
            d["Cp"] = np.clip(-2 * np.log10(2 * np.pi * f_r) - Lg, b[names.index("Cp")][0], b[names.index("Cp")][1])
        d["R"] = rng.uniform(-5, -3); d["delta_ms"] = rng.uniform(-0.3, 0.3)
        d["tau"] = rng.uniform(-5, -3.5); d["P0"] = rng.uniform(0, 2); d["tauP"] = rng.uniform(-2.5, 0)
        d["Umin"] = rng.uniform(0.3, 1.8); d["tau_r"] = rng.uniform(-3, -0.5); d["tau_ct"] = rng.uniform(-0.5, 1)
        if ev["ground"]:
            du = ev["u0"][o + c0 * 82: o + (c1 + 1) * 82]
            q = np.abs(np.sum(seg)) / E.FS; dU = np.abs(du).max() + 1e-3
            d["C0"] = np.clip(np.log10(q / dU) + rng.normal(0, 0.3), -4, 0)
            # 50-Hz-like free oscillation of u0 after the strike -> compensated (coil), DC hold -> isolated
            tail = ev["u0"][o + (c0 + 1) * 82: o + (c0 + 3) * 82]
            osc = (np.sign(tail[:-1]) != np.sign(tail[1:])).sum() if len(tail) > 2 else 0
            d["kappa"] = rng.uniform(0.8, 1.2) if osc >= 2 else rng.uniform(0.0, 0.2)
            d["alpha"] = rng.uniform(0, 0.6); d["G"] = rng.uniform(-2, 0.5)
        seeds.append([d[nm] for nm in names])
    return np.clip(np.array(seeds), b[:, 0], b[:, 1])


def fit(ev, mech=None, maxiter=80, popsize=8, seed=0):
    b = M.bounds(ev["ground"]); D = len(b); S = popsize * D
    rng = np.random.default_rng(seed)
    init = np.vstack([informed_seeds(ev, S // 2, rng),
                      rng.uniform([x[0] for x in b], [x[1] for x in b], (S - S // 2, D))])
    res = differential_evolution(objective_factory(ev, mech), b, vectorized=True, updating="deferred",
                                 maxiter=maxiter, tol=1e-4, seed=seed, polish=False, init=init,
                                 mutation=(0.5, 0.9), recombination=0.8)
    return res


def evaluate(ev, theta, mech=None):
    io, vo, u0, ns = M.simulate(theta[None], ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"], mech)
    c = ev["cycles"]; o = ev["org"]
    out = dict(EI_i=float(M.ei(ev["i_m"], io, c, org=o)[0]),
               EI_v=float(M.ei(ev["v_m"], vo + ev["e"], c, org=o)[0]),          # full loop voltage (Hosseini-style)
               EI_dv=float(M.ei(ev["dv_m"], vo, c, org=o)[0]),  # superimposed loop voltage (strict)
               n_strikes=int(ns[0]))
    if ev["ground"]:
        out["EI_u0"] = float(M.ei(ev["u0"], u0, c, org=o)[0])
    h = M.ei_harm(ev["i_m"], io, c, org=o)
    out.update({f"EIh_i{j}": float(v[0]) for j, v in h.items()})
    return out, (io[0], vo[0], u0[0])


if __name__ == "__main__":
    d = np.load("data/raw.npz"); X, y, ys = d["X"], d["y"], d["ys"]
    files = [int(a) for a in sys.argv[1].split(",")]
    tag = sys.argv[2]; maxiter = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    mech = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
    for f in files:
        t = time.time()
        ev = prepare(X[f - 1])
        if not ev["cycles"]:
            print(json.dumps(dict(file=f, skipped=True)), flush=True); continue
        res = fit(ev, mech, maxiter=maxiter)
        m, _ = evaluate(ev, res.x, mech)
        rec = dict(file=f, sub=int(ys[f - 1]), ground=ev["ground"], n_cycles=len(ev["cycles"]),
                   n_episodes=len(ev["episodes"]), J=float(res.fun), theta=[float(v) for v in res.x],
                   secs=round(time.time() - t, 1), **m)
        print(json.dumps(rec), flush=True)
        with open(f"results/fits_{tag}.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
