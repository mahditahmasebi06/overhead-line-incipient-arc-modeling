"""Network-embedded hybrid dielectric-thermal arc model of incipient faults (NE-HDA), superimposed form.

Superimposed network seen from the fault point (p.u. voltage, A current, s time):
    fault node:   C_p du/dt = i_s - i_a                         local shunt capacitance (cable section at the fault)
    series path:  L di_s/dt = -u - R i_s - v_c                  source/line impedance between bus and fault
    return path:  C_0 dv_c/dt = i_s - i_L - G v_c,  di_L/dt = kappa w50^2 C_0 v_c
                  (zero-sequence capacitance, arc-suppression coil with compensation degree kappa,
                   losses G; ground loops only - for phase-to-phase loops v_c = 0)
    gap voltage:  u_gap = e(t) + u        (e = pre-fault loop voltage at the fault, extrapolated)
    arc current:  i_a = g u_gap  while the gap conducts, 0 otherwise
Arc thermal dynamics (Mayr, cooling power growing in time -> self-extinction):
    d ln g/dt = (1/tau)(g u_gap^2 / P(t) - 1),  P(t) = P0 exp((t - t_first)/tau_P);  extinction when g < G_EXT
Gap dielectric dynamics (hybrid switching):
    first breakdown forced at t0 = detected onset + delta;  after an extinction at t_ext the strength recovers
    U_b(t) = U_min + (U_INF - U_min)(1 - exp(-(t - t_ext)/tau_r));  re-strike when |u_gap| >= U_b(t)
Current transformer: first-order high-pass with time constant tau_ct (unipolar charge pulses leave a tail).
Observed (feeder-head) outputs:
    current  i_obs = (1-alpha) i_s + alpha (i_L + G v_c)   [ground: alpha = share of zero-seq capacitance on this feeder]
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

PARAMS_GROUND = [("delta_ms", -1.0, 1.0, False), ("R", -5, -1, True), ("L", -8, -3, True),
                 ("Cp", -6, -1, True), ("C0", -4, 0, True), ("kappa", 0.0, 1.5, False), ("G", -3, 3, True),
                 ("alpha", 0.0, 0.95, False), ("beta", 0.0, 1.0, False),
                 ("tau", -6, -2, True), ("P0", -1, 3, True), ("tauP", -3, 1, True),
                 ("Umin", 0.0, 2.0, False), ("tau_r", -4, 0, True), ("tau_ct", -2, 1, True)]
PARAMS_PP = [("delta_ms", -1.0, 1.0, False), ("R", -5, -1, True), ("L", -8, -3, True),
             ("Cp", -6, -1, True), ("beta", 0.0, 1.0, False), ("tau", -6, -2, True), ("P0", -1, 3, True),
             ("tauP", -3, 1, True), ("Umin", 0.0, 2.0, False), ("tau_r", -4, 0, True), ("tau_ct", -2, 1, True)]


def spec(ground):
    return PARAMS_GROUND if ground else PARAMS_PP


def bounds(ground):
    return [(lo, hi) for _, lo, hi, _ in spec(ground)]


def names(ground):
    return [n for n, *_ in spec(ground)]


def decode(theta, ground):
    out = {}
    for j, (name, lo, hi, lg) in enumerate(spec(ground)):
        v = theta[:, j]
        out[name] = 10.0 ** v if lg else v
    S = theta.shape[0]
    if not ground:
        out.update(C0=np.full(S, np.inf), kappa=np.zeros(S), G=np.zeros(S), alpha=np.zeros(S))
    return out


def simulate(theta, ground, e, n_start, n0, triggers=(), mech=None):
    """theta (S,D); e (Ls,) loop source voltage [p.u.]. Returns i_obs, dv_obs, u0 (S,Ls), n_strikes (S,).
    mech switches (ablations): recovery (dielectric re-strike), cooling_growth (tau_P), network (C0 path),
    local_cap (C_p)."""
    mech = {"recovery": True, "cooling_growth": True, "network": True, "local_cap": True, **(mech or {})}
    p = decode(np.atleast_2d(theta), ground)
    S = len(p["R"]); Ls = len(e); h = 1.0 / (FS * SUB)
    R, L, tau, P0, Umin, tr, beta = p["R"], p["L"], p["tau"], p["P0"], p["Umin"], p["tau_r"], p["beta"]
    tauP = p["tauP"] if mech["cooling_growth"] else np.full(S, 1e9)
    Cpinv = 1.0 / p["Cp"] if mech["local_cap"] else np.full(S, 1.0 / 1e-7)   # tiny C_p ~ no local cap
    net = ground and mech["network"]
    C0inv = 1.0 / p["C0"] if net else np.zeros(S)
    Gam = p["kappa"] * W50 ** 2 * p["C0"] if net else np.zeros(S)
    Gc = p["G"] if net else np.zeros(S)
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
    hL = h / L; hC0 = h * C0inv; hCp = h * Cpinv
    bden = 1.0 / (1.0 + h * Gc * C0inv)
    for n in range(n_start, Ls):
        i_begin = i.copy(); i_avg = np.zeros(S)
        for k in range(SUB):
            tn = n + k / SUB; ts = tn / FS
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
            # --- implicit step for (i_s, u, v_c) ---
            k2 = hCp * g
            a = 1.0 / (1.0 + k2)
            ru = a * (u - k2 * ev)                     # u+ = ru + a*hCp*i+
            rv = bden * (vc - hC0 * iL)                # vc+ = rv + bden*hC0*i+
            i_new = (i - hL * (ru + rv)) / (1.0 + hL * R + hL * (a * hCp + bden * hC0))
            u = ru + a * hCp * i_new
            vc = rv + bden * hC0 * i_new
            iL = iL + h * Gam * vc
            i = i_new; i_avg += i_new / SUB
            # --- arc thermal state ---
            ugap = ev + u
            Pt = P0 * np.exp(np.minimum((ts - t_first) / tauP, 50.0))
            dl = (h / tau) * (g * ugap ** 2 / Pt - 1.0)
            lng = np.where(arc, np.minimum(lng + np.clip(dl, -50, 50), LNG_MAX), lng)
            ext = arc & (lng < np.log(G_EXT))
            if ext.any():
                arc &= ~ext; t_ext = np.where(ext, ts, t_ext)
                U_start = np.where(ext, np.maximum(Umin, 1.05 * np.abs(ugap)), U_start)
        didt = (i - i_begin) * FS
        x_true = (1 - alpha) * i_avg + alpha * (iL + Gc * vc) if net else i_avg
        y_ct = a_ct * (y_ct + x_true - x_prev); x_prev = x_true          # first-order CT (high-pass) response
        i_obs[:, n] = y_ct
        if net:
            u0[:, n] = -vc
        dv_obs[:, n] = -vc - beta * (R * i_avg + L * didt)
    return i_obs, dv_obs, u0, n_str


def ei(x, xh, cycles, ncyc=82, org=0):
    """Hosseini et al. error index: EI = (1/n_w) sum_cycles sum|x - xh| / sum|x|. xh (S,Ls) -> (S,)."""
    tot = 0.0
    for c in cycles:
        sl = slice(org + c * ncyc, org + (c + 1) * ncyc)
        tot = tot + np.abs(x[sl] - xh[:, sl]).sum(1) / (np.abs(x[sl]).sum() + 1e-12)
    return tot / max(len(cycles), 1)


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
