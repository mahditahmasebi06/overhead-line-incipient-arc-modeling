"""Identify NE-HDA parameters per record with vectorised differential evolution; save fits + EI."""
import sys, os, json, time, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scipy.optimize import differential_evolution
import events as E, model as M


_RAW = np.load("data/raw.npz")
_SUB = {hash(_RAW["X"][k].tobytes()): int(_RAW["ys"][k]) for k in range(len(_RAW["X"])) if _RAW["y"][k] in (0, 1)}


def prepare(raw):
    sub = _SUB.get(hash(np.asarray(raw).tobytes()))
    mp = (sub in (0, 2, 3)) if sub is not None else None
    if not os.environ.get("USE2LG"): mp = False          # default: loop from the neutral current (SLG/LL)
    ev = E.extract(raw, multiphase=mp)
    ev["sub"] = sub
    cyc = [int(c) for c in np.where(ev["active"])[0]]
    # breakdown instants after the first: current pulses that follow >= 1 cycle without strike activity.
    # They are treated as exogenous (stochastic) triggers; the response to each one is modelled physically.
    x = np.abs(ev["i_m"]); n0 = ev["n0"]
    pre = ev["i_m"][max(0, n0 - 82):n0]
    noise = pre.std() if len(pre) > 20 else np.median(x) / 0.67
    thr = max(6 * noise, E.WIN["trig"] * x[n0:].max())
    above = np.where(x[n0:] > thr)[0] + n0
    trig = [int(k) for j, k in enumerate(above) if j > 0 and k - above[j - 1] > E.WIN["quiet"]]
    ev["cycles"] = cyc; ev["triggers"] = trig
    ev["n_start"] = max(0, ev["n0"] - 41)
    ev["q_m"] = M.charge(ev["i_m"], cyc, org=ev["org"])
    return ev


def objective_factory(ev, mech=None):
    def f(theta):                                  # theta (D, S) from scipy vectorised DE
        th = theta.T
        io, vo, u0, _ = M.simulate(th, ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"], mech)
        o = ev["org"]; c = ev["cycles"]
        J = (0.5 * M.ei(ev["i_m"], io, c, org=o) + M.ei(ev["q_m"], M.charge(io, c, org=o), c, org=o)
             + M.ei(ev["dv_m"], vo, c, org=o))
        if ev["ground"] and (mech or {}).get("obj_u0", True):
            J = J + M.ei(ev["u0"], u0, ev["cycles"], org=ev["org"])
        return np.where(np.isfinite(J), J, 1e6)
    return f


def search_bounds(ground, mech=None):
    """Search box; mech["tau_lo"] optionally raises the lower bound of log10(tau) (e.g. to the integration step)."""
    arc = (mech or {}).get("arc", "hybrid")
    b = [list(x) for x in M.bounds(ground, arc)]
    if (mech or {}).get("tau_lo") is not None:
        k = M.names(ground, arc).index("tau"); b[k][0] = float(mech["tau_lo"])
    return [tuple(x) for x in b]


def informed_seeds(ev, n, rng, arc="hybrid", b=None):
    """Physics-informed starting points (system-identification heuristics from the record itself)."""
    names = M.names(ev["ground"], arc); b = np.array(b if b is not None else M.bounds(ev["ground"], arc))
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
        d["rho"] = rng.uniform(-1, 0.3); d["delta_ms"] = rng.uniform(-0.3, 0.3)
        d["tau"] = rng.uniform(-5, -3.5); d["P0"] = rng.uniform(0, 2); d["tauP"] = rng.uniform(-2.5, 0)
        d["Umin"] = rng.uniform(0.3, 1.8); d["dU"] = rng.uniform(0, 0.6); d["tau_r"] = rng.uniform(-3, -0.5); d["tau_ct"] = rng.uniform(-0.5, 1); d["tau_vd"] = rng.uniform(-2, 0.5)
        if ev["ground"]:
            du = ev["u0"][o + c0 * 82: o + (c1 + 1) * 82]
            q = np.abs(np.sum(seg)) / E.FS; dU = np.abs(du).max() + 1e-3
            d["C0"] = np.clip(np.log10(q / dU) + rng.normal(0, 0.3), -4, 0)
            d["alpha"] = rng.uniform(0, 0.6); d["G"] = rng.uniform(-2, 0.5)
        seeds.append([d[nm] for nm in names])
    return np.clip(np.array(seeds), b[:, 0], b[:, 1])


def n_ext(ground):
    return sum(len(M.EXTRA_P[x]) for x in M.EXTRA if not (x == "gsw" and not ground))


def fit(ev, mech=None, maxiter=80, popsize=8, seed=0, x0=None):
    arc = (mech or {}).get("arc", "hybrid")
    b = search_bounds(ev["ground"], mech); D = len(b); S = popsize * D
    rng = np.random.default_rng(seed)
    init = np.vstack([informed_seeds(ev, S // 2, rng, arc, b),
                      rng.uniform([x[0] for x in b], [x[1] for x in b], (S - S // 2, D))])
    if x0 is not None:                                 # warm start (e.g. the previous model's parameters)
        init[-1] = np.clip(x0, [x[0] for x in b], [x[1] for x in b])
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
               EI_q=float(M.ei(ev["q_m"], M.charge(io, c, org=o), c, org=o)[0]),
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
        x0 = None
        if os.environ.get("WARM"):                       # one population member from an earlier run of the model
            old = {json.loads(l)["file"]: json.loads(l) for l in open(os.environ["WARM"])}
            if f in old:
                th = list(old[f]["theta"]); nm = M.names(ev["ground"])
                conv = os.environ.get("WARM_CONVERT") == "1"   # warm file from the development version (free kappa, free R)
                if conv and ev["ground"] and len(th) == len(nm) - n_ext(ev["ground"]) + 1:
                    k = nm.index("C0") + 1; th = th[:k] + th[k + 1:]   # drop the free compensation degree
                if conv:                                             # free R -> rho = R/(w L)
                    k = nm.index("rho"); th[k] = th[k] - th[nm.index("L")] - np.log10(M.W50)
                if len(th) == len(nm) - n_ext(ev["ground"]):         # extensions start transparent
                    for nmx in nm[len(th):]:
                        th.append({"f_aa": 5.0, "G1": th[nm.index("G")] if "G" in nm else 0.0, "d_sw_ms": 250.0}[nmx])
                if len(th) == len(nm): x0 = np.array(th)
        res = fit(ev, mech, maxiter=maxiter, seed=int(os.environ.get("SEED", "0")), x0=x0)
        m, _ = evaluate(ev, res.x, mech)
        rec = dict(file=f, sub=int(ys[f - 1]), ground=ev["ground"], n_cycles=len(ev["cycles"]),
                   n_episodes=len(ev["episodes"]), J=float(res.fun), theta=[float(v) for v in res.x], extra=M.EXTRA,
                   secs=round(time.time() - t, 1), **m)
        print(json.dumps(rec), flush=True)
        with open(f"results/fits_{tag}.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
