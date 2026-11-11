"""Estimate the parameters of the network-embedded arc model per record with vectorised differential evolution.
Only the samples inside the arc intervals enter the objective and the indices.
Usage: python3 src/fit.py <files> <tag> [generations] [json options]
  options: {"arc": "mayr|mayr_g|cassie|schwarz|kizilcay|schavemaker|habedank|resistor", "local_cap": false, "network": false,
            "vsensor": false, "ct": false, "f_aa": 1600, "obj_u0": false}
  env: SEED (optimizer seed), NEARC_SET (pre-processing settings), DATA (path of raw.npz)"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import differential_evolution
import events as E, model as M

DATA = os.environ.get("DATA", "data/raw.npz")
MIN_ARC = 12            # records with fewer arc samples than the largest parameter count are not modelled
PU_KV = 10.0 / np.sqrt(3) * np.sqrt(2)      # 1 p.u. = phase-to-ground peak of the 10-kV network


def prepare(raw):
    ev = E.extract(raw)
    ev["q_m"] = M.charge(ev["i_m"], ev["arcs"])
    return ev


def outputs(ev, theta, arc="mayr", mech=None):
    io, vo, u0 = M.simulate(theta, ev["ground"], ev["e"], ev["arcs"], arc, mech)
    if ev["ground"]:                               # same slow-component removal as for the measured current
        lo = max(0, ev["arcs"][0][0] - 64); hi = min(io.shape[1], ev["arcs"][-1][1] + 64)
        io[:, lo:hi] -= E.slow(io[:, lo:hi])
    return io, vo, u0


def objective_factory(ev, arc="mayr", mech=None):
    m = ev["mask"]; use_u0 = ev["ground"] and (mech or {}).get("obj_u0", True)

    def f(theta):                                  # theta (D, S) from scipy vectorised DE
        io, vo, u0 = outputs(ev, theta.T, arc, mech)
        J = 0.5 * M.ei(ev["i_m"], io, m) + M.ei(ev["q_m"], M.charge(io, ev["arcs"]), m) + M.ei(ev["dv_m"], vo, m)
        if use_u0: J = J + M.ei(ev["u0"], u0, m)
        return np.where(np.isfinite(J), J, 1e6)
    return f


def ring_frequency(ev):
    """Dominant frequency of the arc-interval current from its sign changes (Hz); None if it does not oscillate."""
    nz = 0; ns = 0
    for a, b in ev["arcs"]:
        seg = ev["i_m"][a:min(len(ev["i_m"]), b + 4)]
        seg = seg[np.abs(seg) > 0.5 * ev["thr"]]
        if len(seg) >= 3: nz += int((np.sign(seg[1:]) != np.sign(seg[:-1])).sum()); ns += len(seg) - 1
    return 0.5 * nz / ns * E.FS if ns >= 2 and nz >= 2 else None


def informed_seeds(ev, n, rng, arc):
    """Starting points derived from the arc-interval data of the record itself."""
    nm = M.names(ev["ground"], arc); b = np.array(M.bounds(ev["ground"], arc))
    f_r = ring_frequency(ev); c0 = None
    if ev["ground"]:                               # C0 from the charge and the neutral-voltage change of the intervals
        r = []
        for a, bb in ev["arcs"]:
            dq = abs(ev["i_m"][a:bb + 1].sum()) / E.FS; du = abs(ev["u0"][min(bb + 1, len(ev["u0"]) - 1)] - ev["u0"][a - 1])
            if du > 0.02 and dq > 0: r.append(dq / du)
        c0 = float(np.median(r)) if r else None
    seeds = []
    for _ in range(n):
        d = dict(zip(nm, rng.uniform(b[:, 0], b[:, 1])))
        d["L"] = rng.uniform(-6.5, -4); d["rho"] = rng.uniform(-1, 0.3); d["d_on"] = rng.uniform(0, 1.2)
        if "tau" in d: d["tau"] = rng.uniform(M.LOG_H, -3)
        if "P0" in d: d["P0"] = rng.uniform(0, 2.5)
        d["tau_ct"] = rng.uniform(-0.5, 1); d["tau_vd"] = rng.uniform(-2, 0.5)
        if ev["ground"]:
            d["alpha"] = rng.uniform(0, 0.6); d["G"] = rng.uniform(-2, 0.5)
            if c0 is not None: d["C0"] = np.log10(c0) + rng.normal(0, 0.3)
            if f_r is not None and rng.random() < 0.7:           # series L-C0 oscillation while the arc burns
                d["L"] = -2 * np.log10(2 * np.pi * f_r * 10 ** rng.normal(0, 0.12)) - d["C0"]
        elif f_r is not None and rng.random() < 0.6:             # L-Cp oscillation at the observed frequency
            d["Cp"] = -2 * np.log10(2 * np.pi * f_r * 10 ** rng.normal(0, 0.12)) - d["L"]
        if "Cs" in d and f_r is not None and rng.random() < 0.5:   # (1-beta)L-Cs oscillation behind the recorder
            d["Cs"] = -2 * np.log10(2 * np.pi * f_r * 10 ** rng.normal(0, 0.12)) - d["L"] - np.log10(max(1 - d["beta"], .05))
        seeds.append([d[k] for k in nm])
    return np.clip(np.array(seeds), b[:, 0], b[:, 1])


def fit(ev, arc="mayr", mech=None, maxiter=80, popsize=8, seed=0, callback=None):
    b = M.bounds(ev["ground"], arc); D = len(b); S = popsize * D
    rng = np.random.default_rng(seed)
    init = np.vstack([informed_seeds(ev, S // 2, rng, arc),
                      rng.uniform([x[0] for x in b], [x[1] for x in b], (S - S // 2, D))])
    return differential_evolution(objective_factory(ev, arc, mech), b, vectorized=True, updating="deferred",
                                  maxiter=maxiter, tol=1e-4, seed=seed, polish=False, init=init,
                                  mutation=(0.5, 0.9), recombination=0.8, callback=callback)


def evaluate(ev, theta, arc="mayr", mech=None):
    """Indices over the arc samples and fault-point quantities of one parameter set."""
    mm = dict(mech or {}); mm["internal"] = True
    io, vo, u0 = outputs(ev, np.asarray(theta)[None], arc, mm); m = ev["mask"]
    out = dict(EI_i=float(M.ei(ev["i_m"], io, m)[0]), EI_q=float(M.ei(ev["q_m"], M.charge(io, ev["arcs"]), m)[0]),
               EI_dv=float(M.ei(ev["dv_m"], vo, m)[0]), EI_v=float(M.ei(ev["v_m"], vo + ev["e"], m)[0]),
               EI_v0=float(M.ei(ev["v_m"], ev["e"][None], m)[0]),            # no-fault predictor v = e
               R2_i=float(M.r2(ev["i_m"], io, m)[0]), R2_dv=float(M.r2(ev["dv_m"], vo, m)[0]))
    if ev["ground"]:
        out["EI_u0"] = float(M.ei(ev["u0"], u0, m)[0])
    ug, ia = M.INTERNAL["u_gap"][0][m], M.INTERNAL["i_arc"][0][m]
    w = np.abs(ia) > 0.1 * np.abs(ia).max() if np.abs(ia).max() > 0 else np.zeros(len(ia), bool)
    out["u_arc_kv"] = float(np.median(np.abs(ug[w])) * PU_KV) if w.sum() >= 2 else float("nan")
    out["i_arc_pk"] = float(np.abs(ia).max())
    out["peak_bias"] = float(np.log10(np.abs(io[0][m]).max() + 1e-9) - np.log10(np.abs(ev["i_m"][m]).max() + 1e-9))
    return out, (io[0], vo[0], u0[0])


if __name__ == "__main__":
    d = np.load(DATA); X, ys = d["X"], d["ys"]
    files = [int(a) for a in sys.argv[1].split(",")]
    tag = sys.argv[2]; maxiter = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    opt = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    arc = opt.pop("arc", "mayr"); mech = opt or None
    for f in files:
        t = time.time(); ev = prepare(X[f - 1])
        base = dict(file=f, sub=int(ys[f - 1]), ground=ev["ground"], n_arc=ev["n_arc"], n_iv=len(ev["arcs"]))
        if ev["n_arc"] < MIN_ARC:
            rec = dict(base, skipped=True)
        else:
            res = fit(ev, arc, mech, maxiter=maxiter, seed=int(os.environ.get("SEED", "0")))
            m, _ = evaluate(ev, res.x, arc, mech)
            rec = dict(base, arc=arc, mech=mech, J=float(res.fun), theta=[float(v) for v in res.x],
                       secs=round(time.time() - t, 1), **m)
        print(json.dumps(rec), flush=True)
        with open(f"results/fits_{tag}.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
