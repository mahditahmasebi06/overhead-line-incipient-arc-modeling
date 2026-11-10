"""Network-embedded hybrid dielectric-thermal arc model of incipient faults (NE-HDA), superimposed form.

Superimposed network seen from the fault point (p.u. voltage, A current, s time):
    fault node:   C_p du/dt = i_s - i_a                         local shunt capacitance (cable section at the fault)
    series path:  L di_s/dt = -u - R i_s - v_c                  source/line impedance between bus and fault
    return path:  C_0 dv_c/dt = i_s - i_L - G v_c,  di_L/dt = w50^2 C_0 v_c
                  (zero-sequence capacitance, arc-suppression coil tuned to resonance with C_0 - the networks
                   of the dataset are documented as coil-grounded, the detuning is not documented and neglected -,
                   losses G; ground loops only - for phase-to-phase loops v_c = 0)
    gap voltage:  u_gap = e(t) + u        (e = pre-fault loop voltage at the fault, extrapolated)
    arc current:  i_a = g u_gap  while the gap conducts, 0 otherwise
Arc thermal dynamics (Mayr, cooling power growing in time -> self-extinction):
    d ln g/dt = (1/tau)(g u_gap^2 / P(t) - 1),  P(t) = P0 exp((t - t_first)/tau_P);  extinction when g < G_EXT
Gap dielectric dynamics (hybrid switching):
    first breakdown forced at t0 = detected onset + delta;  after an extinction at t_ext the strength recovers
    U_b(t) = U_s + (U_INF - U_s)(1 - exp(-(t - t_ext)/tau_r)),  U_s = max(U_min + (k-1) dU, 1.05 |u_gap(t_ext)|),
    k = number of strikes so far (including exogenous triggers);  re-strike when |u_gap| >= U_b(t) after a dead
    time of one sample.  Implementation constants: g = G_IGN at a strike, g <= exp(LNG_MAX), ln g step clipped to
    +-50 per substep, P(t) exponent clipped at 50.
Series resistance: R = rho w50 L with rho = R/X of the loop in [0.1, 2] (10-kV overhead lines and distribution
    transformers); a free R traded off against the arc voltage and was not estimable.
Current transformer: first-order high-pass with time constant tau_ct (unipolar charge pulses leave a tail).
Observed (feeder-head) outputs:
    current  i_obs = (1-alpha) i_s + alpha (i_L + G v_c) = i_s - alpha C_0 dv_c/dt
             [ground: alpha = share of the zero-sequence capacitance on the faulted feeder; i_s averaged over the
              sample, voltages taken at its end]
             i_obs = i_s                                   [phase-to-phase]
    loop-voltage disturbance at the bus  dv_obs = -v_c - beta (R i_s + L di_s/dt)
    neutral displacement                 u0     = -v_c
The (i_s, u, v_c) step is backward-Euler (stiff: C_p and the arc), i_L explicit. Vectorised over parameter rows.
"""
import numpy as np

FS = 4096.0
SUB = 16
G_IGN = 1e3
G_EXT = 1e-2
U_INF = 3.0
LNG_MAX = np.log(1e4)
W50 = 2 * np.pi * 50.0
KAPPA = 1.0          # compensation degree of the arc-suppression coil (fixed: resonant grounding)

PARAMS_GROUND = [("delta_ms", -1.0, 1.0, False), ("rho", -1, 0.3, True), ("L", -8, -3, True),
                 ("Cp", -6, -1, True), ("C0", -4, 0, True), ("G", -3, 3, True),
                 ("alpha", 0.0, 0.95, False), ("beta", 0.0, 1.0, False),
                 ("tau", -6, -2, True), ("P0", -1, 3, True), ("tauP", -3, 1, True),
                 ("Umin", 0.0, 2.0, False), ("dU", 0.0, 1.0, False), ("tau_r", -4, 0, True), ("tau_ct", -2, 1, True),
                 ("tau_vd", -3, 1, True)]
PARAMS_PP = [("delta_ms", -1.0, 1.0, False), ("rho", -1, 0.3, True), ("L", -8, -3, True),
             ("Cp", -6, -1, True), ("beta", 0.0, 1.0, False), ("tau", -6, -2, True), ("P0", -1, 3, True),
             ("tauP", -3, 1, True), ("Umin", 0.0, 2.0, False), ("dU", 0.0, 1.0, False), ("tau_r", -4, 0, True), ("tau_ct", -2, 1, True),
             ("tau_vd", -3, 1, True)]


# ---- classical black-box arc models used as baselines (same network, same exogenous triggers,
#      constant parameters, no dielectric logic): Mayr, Cassie, Schwarz, Kizilcay-Pniok
NET_G = [("delta_ms", -1.0, 1.0, False), ("rho", -1, 0.3, True), ("L", -8, -3, True), ("Cp", -6, -1, True),
         ("C0", -4, 0, True), ("G", -3, 3, True), ("alpha", 0.0, 0.95, False),
         ("beta", 0.0, 1.0, False)]
NET_P = [("delta_ms", -1.0, 1.0, False), ("rho", -1, 0.3, True), ("L", -8, -3, True), ("Cp", -6, -1, True),
         ("beta", 0.0, 1.0, False)]
ARC_BASE = {"mayr": [("tau", -6, -2, True), ("P0", -1, 3, True)],
            "cassie": [("tau", -6, -2, True), ("Uc", -2, 0.5, True)],
            "schwarz": [("tau", -6, -2, True), ("P0", -1, 3, True), ("a", -1.0, 1.0, False), ("b", -1.0, 1.0, False)],
            "kizilcay": [("tau", -6, -2, True), ("ua", -2, 0.5, True), ("r0", -5, -1, True)]}
CT = [("tau_ct", -2, 1, True), ("tau_vd", -3, 1, True)]

# optional extensions under test, switched on with the environment variable NEHDA_EXTRA (comma separated):
#   aa  - anti-aliasing low-pass of the recorder (two first-order stages, corner f_aa) before sampling
#   gsw - zero-sequence losses switched from G to G1 at t0 + d_sw (damping resistor connected during the fault)
import os as _os
EXTRA = [x for x in _os.environ.get("NEHDA_EXTRA", "").split(",") if x]
_FA = _os.environ.get("NEHDA_FAA")          # fixed common corner (log10 Hz) instead of a per-record estimate
EXTRA_P = {"aa": [("f_aa", float(_FA), float(_FA) + 1e-6, True)] if _FA else [("f_aa", 2.6, 5.0, True)], "gsw": [("G1", -3, 3, True), ("d_sw_ms", 0.0, 250.0, False)]}


def spec(ground, arc="hybrid"):
    base = (PARAMS_GROUND if ground else PARAMS_PP) if arc == "hybrid" else (NET_G if ground else NET_P) + ARC_BASE[arc] + CT
    ext = []
    for x in EXTRA:
        if x == "gsw" and not ground: continue
        ext += EXTRA_P[x]
    return base + ext


def bounds(ground, arc="hybrid"):
    return [(lo, hi) for _, lo, hi, _ in spec(ground, arc)]


def names(ground, arc="hybrid"):
    return [n for n, *_ in spec(ground, arc)]


def decode(theta, ground, arc="hybrid"):
    out = {}
    for j, (name, lo, hi, lg) in enumerate(spec(ground, arc)):
        v = theta[:, j]
        out[name] = 10.0 ** v if lg else v
    S = theta.shape[0]
    if "rho" in out:                       # series resistance tied to the series reactance: R = rho * w50 * L
        out["R"] = out["rho"] * W50 * out["L"]
    if not ground:
        out.update(C0=np.full(S, np.inf), G=np.zeros(S), alpha=np.zeros(S))
    return out


INTERNAL = {}


def simulate(theta, ground, e, n_start, n0, triggers=(), mech=None):
    """theta (S,D); e (Ls,) loop source voltage [p.u.]. Returns i_obs, dv_obs, u0 (S,Ls), n_strikes (S,).
    mech switches (ablations): recovery (dielectric re-strike), cooling_growth (tau_P), network (C0 path),
    local_cap (C_p)."""
    mech = {"recovery": True, "cooling_growth": True, "network": True, "local_cap": True, "escalation": True,
            "arc": "hybrid", **(mech or {})}
    arcm = mech["arc"]
    p = decode(np.atleast_2d(theta), ground, arcm)
    S = len(p["R"]); Ls = len(e); h = 1.0 / (FS * SUB)
    if arcm != "hybrid":                       # classical models: no dielectric logic, constant parameters
        mech.update(recovery=False, escalation=False, cooling_growth=False)
        for k, v in dict(P0=1.0, Umin=3.0, tau_r=1.0, dU=0.0, tauP=1e9).items():
            p.setdefault(k, np.full(S, v))
    R, L, tau, P0, Umin, tr, beta = p["R"], p["L"], p["tau"], p["P0"], p["Umin"], p["tau_r"], p["beta"]
    dU = p["dU"] if mech["escalation"] else np.zeros(S)
    tauP = p["tauP"] if mech["cooling_growth"] else np.full(S, 1e9)
    Cpinv = 1.0 / p["Cp"] if mech["local_cap"] else np.full(S, 1.0 / 1e-7)   # tiny C_p ~ no local cap
    net = ground and mech["network"]
    C0inv = 1.0 / p["C0"] if net else np.zeros(S)
    Gam = KAPPA * W50 ** 2 * p["C0"] if net else np.zeros(S)
    Gc = p["G"] if net else np.zeros(S)
    gsw = net and ("G1" in p)
    if gsw:
        G0c, G1c = Gc.copy(), p["G1"]
        t_sw = (n0 + p["delta_ms"] * 1e-3 * FS) / FS + p["d_sw_ms"] * 1e-3
    aa = "f_aa" in p
    if aa:
        ca = h * 2 * np.pi * p["f_aa"]; da = 1.0 / (1.0 + ca)
        fi1 = np.zeros(S); fi2 = np.zeros(S); fv1 = np.zeros(S); fv2 = np.zeros(S); fl1 = np.zeros(S); fl2 = np.zeros(S)
    alpha = p["alpha"] if net else np.zeros(S)
    t0 = n0 + p["delta_ms"] * 1e-3 * FS
    trig = np.array(sorted(triggers), float)

    i = np.zeros(S); u = np.zeros(S); vc = np.zeros(S); iL = np.zeros(S)
    lng = np.full(S, np.log(G_EXT)); arc = np.zeros(S, bool); fired = np.zeros(S, bool)
    t_ext = np.full(S, -1e9); t_first = np.zeros(S); n_str = np.zeros(S, int)
    U_start = Umin.copy()                                  # strength right after the last extinction
    T_DEAD = 1.0 / FS                                     # minimum dead time between extinction and re-strike
    i_obs = np.zeros((S, Ls)); dv_obs = np.zeros((S, Ls)); u0 = np.zeros((S, Ls))
    e_ext = np.append(e, e[-1])
    a_ct = p["tau_ct"] / (p["tau_ct"] + 1.0 / FS) if mech.get("ct", True) else np.ones(S)
    y_ct = np.zeros(S); x_prev = np.zeros(S)
    # capacitive (space) voltage divider: first-order high-pass with time constant tau_vd (Xiong et al.: the
    # measured voltages drift because the measuring capacitor charges and discharges)
    vs = mech.get("vsensor", True)
    a_vd = p["tau_vd"] / (p["tau_vd"] + 1.0 / FS) if vs else np.ones(S)
    y_dv = np.zeros(S); xdv_prev = np.zeros(S); y_u0 = np.zeros(S); xu0_prev = np.zeros(S)
    hL = h / L; hC0 = h * C0inv; hCp = h * Cpinv
    bden = 1.0 / (1.0 + h * Gc * C0inv)
    rec_int = mech.get("internal", False)            # also return fault-point quantities (gap voltage, arc current)
    if rec_int:
        INTERNAL.clear(); INTERNAL.update(u_gap=np.zeros((S, Ls)), i_arc=np.zeros((S, Ls)), g=np.zeros((S, Ls)))
    for n in range(n_start, Ls):
        i_begin = (fi2 if aa else i).copy(); i_avg = np.zeros(S); ia_avg = np.zeros(S)
        for k in range(SUB):
            tn = n + k / SUB; ts = tn / FS
            if gsw:
                Gc = np.where(ts >= t_sw, G1c, G0c); bden = 1.0 / (1.0 + h * Gc * C0inv)
            ev = e_ext[n] + (e_ext[n + 1] - e_ext[n]) * ((k + 1) / SUB)
            # --- gap switching ---
            ugap = ev + u
            force = (~fired) & (tn >= t0)
            if trig.size and np.any(np.abs(trig - tn) < 0.5 / SUB):
                force |= fired & (~arc)
            if mech["recovery"]:
                Ub = U_start + (U_INF - U_start) * (1.0 - np.exp(-(ts - t_ext) / tr))
                Ub = np.where(ts - t_ext < T_DEAD, np.inf, Ub)
                strike = (~arc) & (force | (fired & (np.abs(ugap) >= Ub)))
            else:
                strike = (~arc) & force
            if strike.any():
                t_first = np.where(strike & ~fired, ts, t_first)
                fired |= strike; arc |= strike; n_str += strike
                lng = np.where(strike, np.log(G_IGN), lng)
            g = np.where(arc, np.exp(lng), 0.0)
            if rec_int: ia_avg += g * (ev + u) / SUB
            # --- implicit step for (i_s, u, v_c) ---
            k2 = hCp * g
            a = 1.0 / (1.0 + k2)
            ru = a * (u - k2 * ev)                     # u+ = ru + a*hCp*i+
            rv = bden * (vc - hC0 * iL)                # vc+ = rv + bden*hC0*i+
            i_new = (i - hL * (ru + rv)) / (1.0 + hL * R + hL * (a * hCp + bden * hC0))
            u = ru + a * hCp * i_new
            vc = rv + bden * hC0 * i_new
            iL = iL + h * Gam * vc
            i = i_new
            if aa:                                     # recorder anti-aliasing filter (2 x first order)
                fi1 = (fi1 + ca * i) * da; fi2 = (fi2 + ca * fi1) * da
                fv1 = (fv1 + ca * vc) * da; fv2 = (fv2 + ca * fv1) * da
                fl1 = (fl1 + ca * iL) * da; fl2 = (fl2 + ca * fl1) * da
                i_avg += fi2 / SUB
            else:
                i_avg += i_new / SUB
            # --- arc thermal state ---
            ugap = ev + u
            if arcm in ("hybrid", "mayr"):
                Pt = P0 * np.exp(np.minimum((ts - t_first) / tauP, 50.0))
                dl = (h / tau) * (g * ugap ** 2 / Pt - 1.0)
            elif arcm == "cassie":
                dl = (h / tau) * (ugap ** 2 / p["Uc"] ** 2 - 1.0)
            elif arcm == "schwarz":
                gg = np.maximum(g, G_EXT)
                dl = (h / (tau * gg ** p["a"])) * (g * ugap ** 2 / (P0 * gg ** p["b"]) - 1.0)
            else:                                   # Kizilcay-Pniok: dg/dt = (G_st - g)/tau, G_st = |i|/(u_a + r0|i|)
                ia = np.abs(g * ugap)
                Gst = ia / (p["ua"] + p["r0"] * ia)
                dl = (h / tau) * (Gst / np.maximum(g, 1e-12) - 1.0)
            lng = np.where(arc, np.minimum(lng + np.clip(dl, -50, 50), LNG_MAX), lng)
            ext = arc & (lng < np.log(G_EXT))
            if ext.any():
                arc &= ~ext; t_ext = np.where(ext, ts, t_ext)
                U_start = np.where(ext, np.maximum(Umin + dU * (n_str - 1), 1.05 * np.abs(ugap)), U_start)
        io, vco, iLo = (fi2, fv2, fl2) if aa else (i, vc, iL)
        didt = (io - i_begin) * FS
        if rec_int:
            INTERNAL["u_gap"][:, n] = e_ext[n + 1] + u; INTERNAL["i_arc"][:, n] = ia_avg
            INTERNAL["g"][:, n] = np.where(arc, np.exp(lng), 0.0)
        x_true = (1 - alpha) * i_avg + alpha * (iLo + Gc * vco) if net else i_avg
        y_ct = a_ct * (y_ct + x_true - x_prev); x_prev = x_true          # first-order CT (high-pass) response
        i_obs[:, n] = y_ct
        x_dv = -vco - beta * (R * i_avg + L * didt)
        y_dv = a_vd * (y_dv + x_dv - xdv_prev); xdv_prev = x_dv
        dv_obs[:, n] = y_dv
        if net:
            y_u0 = a_vd * (y_u0 + (-vco) - xu0_prev); xu0_prev = -vco
            u0[:, n] = y_u0
    return i_obs, dv_obs, u0, n_str


def ei(x, xh, cycles, ncyc=82, org=0):
    """Hosseini et al. error index: EI = (1/n_w) sum_cycles sum|x - xh| / sum|x|. xh (S,Ls) -> (S,)."""
    tot = 0.0
    for c in cycles:
        sl = slice(org + c * ncyc, org + (c + 1) * ncyc)
        tot = tot + np.abs(x[sl] - xh[:, sl]).sum(1) / (np.abs(x[sl]).sum() + 1e-12)
    return tot / max(len(cycles), 1)


def charge(x, cycles, ncyc=82, org=0, fs=FS):
    """Cumulative charge from the start of the evaluation grid [A s] (timing-tolerant view of impulses)."""
    q = np.zeros_like(x, dtype=float)
    q[..., org:] = np.cumsum(x[..., org:], axis=-1) / fs
    return q


def ei_harm(x, xh, cycles, orders=(1, 3, 5, 7), ncyc=82, org=0):
    """Harmonic EI: mean over cycles of |X_j - Xh_j| / |X_j| (j-th harmonic magnitude per cycle)."""
    out = {}
    n = np.arange(ncyc)
    for j in orders:
        ph = np.exp(-2j * np.pi * j * n * 50.0 / FS); acc = 0.0
        for c in cycles:
            sl = slice(org + c * ncyc, org + (c + 1) * ncyc)
            X = abs(x[sl] @ ph); Xh = np.abs(xh[:, sl] @ ph)
            acc = acc + np.abs(X - Xh) / (X + 1e-12)
        out[j] = acc / max(len(cycles), 1)
    return out
