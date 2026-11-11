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
HORIZON = (25, 50)       # samples after the ignition scored in the first stages (arc behind the recorder)
MIN_ARC = 12            # records with fewer arc samples than the largest parameter count are not modelled
PU_KV = 10.0 / np.sqrt(3) * np.sqrt(2)      # 1 p.u. = phase-to-ground peak of the 10-kV network


FEEDER = [None]           # (R_l, tau_l, C_l) of the last call of outputs() for a record with the arc behind the recorder


def prepare(raw):
    ev = E.extract(raw)
    ev["q_m"] = M.charge(ev["i_m"], ev["arcs"])
    return ev


def reference(ev):
    """Reference arc equation and recorder options of the class of a record.
    Phase-to-phase arc on the monitored feeder (the arc burns for more than a cycle): Mayr equation with cooling
    power growing during the interval, recorder anti-aliasing low-pass at 1.6 kHz. Other classes: Mayr equation."""
    if not ev["ground"] and not ev.get("behind", False): return "mayr_g", {"f_aa": 1600}
    return "mayr", None


def resolve(ev, arc=None, mech=None):
    """arc=None -> reference equation of the class; mech=None -> reference options of the class."""
    ra, rm = reference(ev)
    return (arc or ra), (rm if mech is None else mech)


def names(ev, arc=None):
    return M.names(ev["ground"], resolve(ev, arc)[0], ev.get("behind", False))


def bounds(ev, arc=None):
    return M.bounds(ev["ground"], resolve(ev, arc)[0], ev.get("behind", False))


def outputs(ev, theta, arc=None, mech=None):
    arc, mech = resolve(ev, arc, mech)
    mech = dict(mech or {}, meas=(ev["i_m"], ev["dv_m"], ev["u0"]), behind=ev.get("behind", False))
    io, vo, u0 = M.simulate(theta, ev["ground"], ev["e"], ev["arcs"], arc, mech)
    if mech["behind"]: io, FEEDER[0] = feeder_current(ev)
    if ev["ground"]:                               # same slow-component removal as for the measured current
        lo = max(0, ev["arcs"][0][0] - 64); hi = min(io.shape[1], ev["arcs"][-1][1] + 64)
        io[:, lo:hi] -= E.slow(io[:, lo:hi])
    return io, vo, u0


def objective_factory(ev, arc=None, mech=None):
    arc, mech = resolve(ev, arc, mech)
    m = ev["mask"]; use_u0 = ev["ground"] and (mech or {}).get("obj_u0", True)
    use_q = not ev.get("behind", False)            # arc behind the recorder: the recorded current carries no arc charge

    def f(theta):                                  # theta (D, S) from scipy vectorised DE
        io, vo, u0 = outputs(ev, theta.T, arc, mech)
        J = 0.5 * M.ei(ev["i_m"], io, m) + M.ei(ev["dv_m"], vo, m)
        if use_q: J = J + M.ei(ev["q_m"], M.charge(io, ev["arcs"]), m)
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


def ring_frequency_v(ev):
    """Frequency (Hz) and decay rate (1/s) of the recorded voltage oscillation after the ignition: least-squares fit
    of one damped sinusoid to dv between 10 and 90 samples after the first sample of the interval."""
    a = ev["arcs"][0][0]; y = ev["dv_m"][a + 10:min(len(ev["dv_m"]), a + 90)]
    if len(y) < 40: return None
    t = np.arange(len(y)) / E.FS; best = None
    for al in (5.0, 20.0, 40.0, 80.0, 160.0, 320.0):
        for f in np.exp(np.linspace(np.log(90.0), np.log(700.0), 140)):
            A = np.stack([np.exp(-al * t) * np.cos(2 * np.pi * f * t), np.exp(-al * t) * np.sin(2 * np.pi * f * t), np.ones_like(t)], 1)
            co, *_ = np.linalg.lstsq(A, y, rcond=None); err = np.abs(y - A @ co).sum()
            if best is None or err < best[0]: best = (err, f, al)
    return (best[1], best[2]) if best[0] < 0.8 * np.abs(y - np.median(y)).sum() else None


def feeder_current(ev):
    """Recorder current of a record with the arc behind the recorder: response of the monitored feeder to the
    simulated busbar voltage, i = (1/R_l) F_tau{w} + C_l dw/dt, with 1/R_l, C_l >= 0 by least squares over the scored
    samples for every tau_l of the grid; the tau_l with the smallest absolute error is kept (per parameter set).
    Returns the current (S, Ls) and (R_l, tau_l, C_l)."""
    m = ev.get("fit_mask", ev["mask"]); y = ev["i_m"][m]; D = M.BASIS["D"]; Dm = D[:, m]; S = D.shape[0]
    a22 = (Dm * Dm).sum(1) + 1e-30; b2 = Dm @ y
    best = np.full(S, np.inf); io = np.zeros_like(D); par = np.zeros((3, S))
    for k, tau in enumerate(M.TAUS):
        Fk = M.BASIS["F"][k]; Fm = Fk[:, m]
        a11 = (Fm * Fm).sum(1) + 1e-30; a12 = (Fm * Dm).sum(1); b1 = Fm @ y
        det = a11 * a22 - a12 ** 2; ok = det > 1e-9 * a11 * a22
        c1 = np.where(ok, (b1 * a22 - b2 * a12) / np.where(ok, det, 1.0), b1 / a11)
        c2 = np.where(ok, (a11 * b2 - a12 * b1) / np.where(ok, det, 1.0), 0.0)
        neg1 = c1 < 0; neg2 = c2 < 0                       # passive feeder: both coefficients non-negative
        c2 = np.where(neg1, np.maximum(b2 / a22, 0.0), c2); c1 = np.where(neg1, 0.0, c1)
        c1 = np.where(neg2 & ~neg1, np.maximum(b1 / a11, 0.0), c1); c2 = np.where(neg2 & ~neg1, 0.0, c2)
        ih = c1[:, None] * Fk + c2[:, None] * D; err = np.abs(y[None] - ih[:, m]).sum(1)
        up = err < best
        if up.any():
            best = np.where(up, err, best); io[up] = ih[up]
            par[0, up] = 1.0 / np.maximum(c1[up], 1e-12); par[1, up] = tau; par[2, up] = c2[up]
    return io, par


def informed_seeds(ev, n, rng, arc):
    """Starting points derived from the arc-interval data of the record itself."""
    bh = ev.get("behind", False)
    nm = M.names(ev["ground"], arc, bh); b = np.array(M.bounds(ev["ground"], arc, bh))
    f_r = ring_frequency(ev); c0 = None
    f_v = ring_frequency_v(ev) if bh else None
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
        if bh:                                               # busbar oscillation after the arc: beta L_NOM with C_s
            d["d_on"] = rng.uniform(-3, 1.5); d["tau"] = rng.uniform(M.LOG_H, -3.3)
            d["Cp"] = rng.uniform(-4, 0); d["beta"] = rng.uniform(0.15, 0.9); d["P0"] = rng.uniform(0.3, 2.5)
            if f_v is not None and rng.random() < 0.85:
                d["Cs"] = -2 * np.log10(2 * np.pi * f_v[0] * 10 ** rng.normal(0, 0.012)) - np.log10(M.L_NOM) - np.log10(d["beta"])
                d["rho"] = np.log10(2 * f_v[1] / M.W50) + rng.normal(0, 0.3)
            seeds.append([d[k] for k in nm]); continue
        if "tau" in d: d["tau"] = rng.uniform(M.LOG_H, -3)
        if "P0" in d: d["P0"] = rng.uniform(0, 2.5)
        d["tau_ct"] = rng.uniform(-0.5, 1); d["tau_vd"] = rng.uniform(-2, 0.5)
        if bh: d["tau_vd"] = rng.uniform(-1.5, 1)
        if ev["ground"]:
            d["alpha"] = rng.uniform(0, 0.6)
            if "G" in d: d["G"] = rng.uniform(-2, 0.5)
            if c0 is not None: d["C0"] = np.log10(c0) + rng.normal(0, 0.3)
            if f_r is not None and rng.random() < 0.7:           # series L-C0 oscillation while the arc burns
                d["L"] = -2 * np.log10(2 * np.pi * f_r * 10 ** rng.normal(0, 0.12)) - d["C0"]
        elif f_r is not None and rng.random() < 0.6:             # L-Cp oscillation at the observed frequency
            d["Cp"] = -2 * np.log10(2 * np.pi * f_r * 10 ** rng.normal(0, 0.12)) - d["L"]
        if "Cs" in d and f_r is not None and rng.random() < 0.5:   # (1-beta)L-Cs oscillation behind the recorder
            d["Cs"] = -2 * np.log10(2 * np.pi * f_r * 10 ** rng.normal(0, 0.12)) - d["L"] - np.log10(max(1 - d["beta"], .05))
        seeds.append([d[k] for k in nm])
    return np.clip(np.array(seeds), b[:, 0], b[:, 1])


def fit(ev, arc=None, mech=None, maxiter=80, popsize=8, seed=0, callback=None):
    arc, mech = resolve(ev, arc, mech)
    b = M.bounds(ev["ground"], arc, ev.get("behind", False)); D = len(b); S = popsize * D
    rng = np.random.default_rng(seed)
    init = np.vstack([informed_seeds(ev, S // 2, rng, arc),
                      rng.uniform([x[0] for x in b], [x[1] for x in b], (S - S // 2, D))])
    kw = dict(vectorized=True, updating="deferred", tol=1e-4, seed=seed, polish=False, mutation=(0.5, 0.9), recombination=0.8)
    if ev.get("behind", False):
        # The recorded voltage of these records is an oscillation; a search over the whole interval at once ends in
        # the non-oscillating solutions. The horizon of the objective therefore grows in stages (one and two periods
        # of the oscillation, then the whole interval); every stage starts from the population of the previous one.
        a0 = ev["arcs"][0][0]; idx = np.arange(len(ev["mask"]))
        for hz in HORIZON:
            evs = dict(ev); evs["mask"] = ev["mask"] & (idx < a0 + hz)
            if evs["mask"].sum() >= ev["mask"].sum(): break
            r = differential_evolution(objective_factory(evs, arc, mech), b, maxiter=max(10, maxiter // 2), init=init, **kw)
            init = r.population
    return differential_evolution(objective_factory(ev, arc, mech), b, maxiter=maxiter, init=init, callback=callback, **kw)


def evaluate(ev, theta, arc=None, mech=None):
    """Indices over the arc samples and fault-point quantities of one parameter set."""
    arc, mech = resolve(ev, arc, mech)
    mm = dict(mech or {}); mm["internal"] = True
    io, vo, u0 = outputs(ev, np.asarray(theta)[None], arc, mm); m = ev["mask"]
    out = dict(EI_i=float(M.ei(ev["i_m"], io, m)[0]), EI_q=float(M.ei(ev["q_m"], M.charge(io, ev["arcs"]), m)[0]),
               EI_dv=float(M.ei(ev["dv_m"], vo, m)[0]), EI_v=float(M.ei(ev["v_m"], vo + ev["e"], m)[0]),
               EI_v0=float(M.ei(ev["v_m"], ev["e"][None], m)[0]),            # no-fault predictor v = e
               R2_i=float(M.r2(ev["i_m"], io, m)[0]), R2_dv=float(M.r2(ev["dv_m"], vo, m)[0]))
    if ev["ground"]:
        out["EI_u0"] = float(M.ei(ev["u0"], u0, m)[0])
    if ev.get("behind", False):
        out.update(Rl=float(FEEDER[0][0][0]), tau_l=float(FEEDER[0][1][0]), Cl=float(FEEDER[0][2][0]))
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
    for f in files:
        t = time.time(); ev = prepare(X[f - 1])
        arc, mech = reference(ev); arc = opt.get("arc", arc)          # options act on the reference model of the class
        mech = dict(mech or {}); mech.update({k: v for k, v in opt.items() if k != "arc"})
        base = dict(file=f, sub=int(ys[f - 1]), ground=ev["ground"], behind=ev["behind"], dirn=ev["dirn"], n_arc=ev["n_arc"], n_iv=len(ev["arcs"]))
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
