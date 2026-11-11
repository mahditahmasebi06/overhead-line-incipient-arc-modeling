"""Network-embedded arc model for field-recorded arc intervals (vectorised over parameter sets).

Scope. The model describes the burning arc only. The instants at which the arc starts and ends (the arc intervals)
are taken from the recording; ignition and extinction are not modelled. Outside the intervals the gap is open.

Superimposed (fault-induced) quantities; voltages in p.u. of the pre-fault phase peak, currents in A, so that all
circuit parameters are loop-equivalent quantities in mixed units.

  (i)   arc (between fault node F and return node N), gap voltage u_g = e + u, arc current i_a = g u_g
          mayr        d ln g/dt = (g u_g^2 / P0 - 1) / tau
          mayr_g      as mayr with P = P0 exp((t - t_on)/tauP)        (cooling power growing during the interval)
          cassie      d ln g/dt = (u_g^2 / Uc^2 - 1) / tau
          schwarz     d ln g/dt = (g u_g^2 / (P0 g^b) - 1) / (tau g^a)
          kizilcay    dg/dt = (G_st - g) / tau,  G_st = |i_a| / (ua + r0 |i_a|)
          schavemaker d ln g/dt = (u_g i_a / (P0 + P1 u_g i_a) - 1) / tau               (modified Mayr)
          habedank    Cassie and Mayr conductances in series: 1/g = 1/g_c + 1/g_m
          resistor    g = g0 (constant conductance; linear reference without arc dynamics)
        The conductance is set to G_IGN at the start of an interval and kept within [G_EXT, G_MAX].
  (ii)  recorder-to-fault path and local capacitance:   C_p du/dt = i_s - i_a,   L di_s/dt = -u - R i_s - v_c
        with R = rho w50 L (rho = R/X of the loop in [0.1, 2]); the share beta of Z = R + jwL lies behind the recorder
  (iii) zero-sequence return path (ground loops):  C_0 dv_c/dt = i_s - i_L - G v_c,   di_L/dt = w50^2 C_0 v_c
        (arc-suppression coil tuned to resonance; the networks are documented as resonant-grounded)
  (iv)  recorder:  i_obs = H_ct{ i_s - alpha C_0 dv_c/dt },  dv = H_vd{ -v_c - beta (R i_s + L di_s/dt) },
        u0 = H_vd{ -v_c };  H_ct (Rogowski coil + integrator) and H_vd (capacitive divider) are first-order
        high-pass responses with time constants tau_ct, tau_vd.
Timing: every interval starts d_on samples (0..2) before its first above-threshold sample.
Integration: backward Euler for (i_s, u, v_c) with SUB substeps per sample, explicit Euler for ln g; SUB_OPEN
substeps per sample while the gap is open and no interval is near.
"""
import os
import numpy as np

# Phase-to-phase loops (NEARC_SRC=1, default; NEARC_SRC=0 removes it): capacitance C_s of the network behind the recorder,
# connected at the recorder node between the two shares of the series impedance:
#   beta L di_b/dt = -w - beta R i_b,   C_s dw/dt = i_b - i_s,   (1-beta) L di_s/dt = w - u - (1-beta) R i_s,
# with the recorder voltage dv = H_vd{w} and the recorder current i_s.
# NEARC_SRC=2 applies the same element to ground loops, where the source branch also carries the return path:
#   beta L di_b/dt = -w - beta R i_b - v_c,  C_0 dv_c/dt = i_b - i_L - G v_c,  recorder current i_s - alpha C_0 dv_c/dt.
SRC_MODE = os.environ.get("NEARC_SRC", "0")        # default: no capacitance at the recorder node of a loop with the arc on the
                                                   # monitored feeder (the arc-behind-the-recorder topology always has its busbar C_s)
SRC_CAP = SRC_MODE in ("1", "2")
# NEARC_INIT=1: every arc interval is an initial-value problem. At the ignition instant (taken from the recording) the
# network state is taken from the recording as well: the recorder voltage and current one sample before ignition (and
# the neutral voltage for ground loops) set the corresponding model states; the states that are not recorded follow
# from the network equations and the first differences of the recorded signals. Between the intervals nothing is
# simulated, so the elements that only act there (arc-suppression coil, zero-sequence conductance) are not part of
# the model. NEARC_INIT=0: one continuous simulation from rest at the first interval (previous version).
INIT = os.environ.get("NEARC_INIT", "0") == "1"
FS = 4096.0
SUB = 16                                        # substeps per sample while an arc burns (and shortly after)
SUB_OPEN = 4                                    # substeps per sample while the gap is open (linear circuit)
TAIL = 8                                        # samples after an interval that are still integrated with SUB
H = 1.0 / FS / SUB
W50 = 2 * np.pi * 50.0
G_IGN, G_EXT, G_MAX = 1e3, 1e-2, 1e4            # A/p.u.
LOG_H = float(np.log10(H))                      # arc time constants are bounded below by the substep

TIMING = [("d_on", 0.0, 2.0, False)]
NET_P = [("rho", -1, 0.3, True), ("L", -8, -3, True), ("Cp", -6, -1, True), ("beta", 0.0, 1.0, False)]
NET_G = [("rho", -1, 0.3, True), ("L", -8, -3, True), ("Cp", -6, -1, True), ("beta", 0.0, 1.0, False),
         ("C0", -4, 0, True), ("G", -3, 3, True), ("alpha", 0.0, 0.95, False)]
ARC = {"mayr": [("tau", LOG_H, -2, True), ("P0", -1, 3, True)],
       "mayr_g": [("tau", LOG_H, -2, True), ("P0", -1, 3, True), ("tauP", -3, 1, True)],
       "cassie": [("tau", LOG_H, -2, True), ("Uc", -2, 0.5, True)],
       "schwarz": [("tau", LOG_H, -2, True), ("P0", -1, 3, True), ("a", -1.0, 1.0, False), ("b", -1.0, 1.0, False)],
       "kizilcay": [("tau", LOG_H, -2, True), ("ua", -2, 0.5, True), ("r0", -5, -1, True)],
       "schavemaker": [("tau", LOG_H, -2, True), ("P0", -1, 3, True), ("P1", 0.0, 0.99, False)],
       "habedank": [("tau", LOG_H, -2, True), ("Uc", -2, 0.5, True), ("tau_m", LOG_H, -2, True), ("P0", -1, 3, True)],
       "resistor": [("g0", -1, 4, True)]}
SENS = [("tau_ct", -2, 1, True), ("tau_vd", -3, 1, True)]
# Arc behind the recorder (phase-to-phase loops whose superimposed energy flows into the monitored feeder): the arc
# current is not recorded. The arc branch leaves the busbar node (voltage w, capacitance C_s) on the side that the
# recorder does not see; the recorder measures w and the response of the monitored feeder to it,
#   L_l di_l/dt = w - R_l i_l,   i_rec = i_l + C_l dw/dt        (series R-L load and feeder capacitance).
# i_rec is linear in 1/R_l and C_l for a given tau_l = L_l/R_l, so these three follow from the simulated w by
# non-negative least squares over a grid of tau_l (TAUS) instead of the search (see fit.feeder_current); the
# feeder current is small against the fault current and is left out of the busbar node equation. The response of
# the current sensor cannot be separated from the feeder admittance and is not a parameter of these records.
# The recorded voltage fixes the fault-branch current only up to the unknown loop inductance, so L is not estimated
# but fixed at L_NOM (50 mH, the median of the loops with the arc on the monitored feeder); currents, P0 and the
# capacitances of these records scale with the assumed value, voltages and time constants do not.
L_NOM = 50e-3 / (10e3 / np.sqrt(3) * np.sqrt(2))
TIMING_B = [("d_on", -6.0, 2.0, False)]
NET_B = [("rho", -1, 0.3, True), ("Cp", -5, 1.5, True), ("beta", 0.02, 0.98, False), ("Cs", -5, 1.5, True)]
SENS_B = [("tau_vd", -3, 1, True)]
TAUS = np.logspace(-4.3, -1.7, 8)              # grid of the feeder time constant tau_l (s)
BASIS = {}                                      # filled by simulate() for records with the arc behind the recorder
GROUPS = {"timing": ["d_on"], "path": ["rho", "L", "Cp", "beta", "Cs"], "return": ["C0", "G", "alpha"], "feeder": ["Rl", "tau_l", "Cl"],
          "arc": ["tau", "P0", "tauP", "Uc", "a", "b", "ua", "r0", "P1", "tau_m", "g0"], "sensor": ["tau_ct", "tau_vd"]}


def spec(ground, arc="mayr", behind=False):
    if behind: return TIMING_B + NET_B + ARC[arc] + SENS_B
    cs = [("Cs", -6, -1, True)] if (SRC_CAP and not ground) or (SRC_MODE == "2" and ground) else []
    net = (NET_G if ground else NET_P) + cs
    if INIT and ground: net = [x for x in net if x[0] != "G"]
    return TIMING + net + ARC[arc] + SENS


def names(ground, arc="mayr", behind=False):
    return [s[0] for s in spec(ground, arc, behind)]


def bounds(ground, arc="mayr", behind=False):
    return [(s[1], s[2]) for s in spec(ground, arc, behind)]


def decode(theta, ground, arc="mayr", behind=False):
    """theta (S, D) in search coordinates -> dict of physical parameter arrays (S,)."""
    theta = np.atleast_2d(theta); out = {}
    for k, (name, lo, hi, lg) in enumerate(spec(ground, arc, behind)):
        out[name] = 10.0 ** theta[:, k] if lg else theta[:, k]
    if behind: out["L"] = np.full(theta.shape[0], L_NOM)
    out["R"] = out["rho"] * W50 * out["L"]
    return out


INTERNAL = {}


def simulate(theta, ground, e, arcs, arc="mayr", mech=None):
    """Simulate the recorder outputs over the arc intervals.
    theta (S, D); e (Ls,) pre-fault loop voltage; arcs: list of (first, last) sample indices.
    mech (optional): local_cap, network, vsensor, ct (False removes the element), f_aa (Hz, recorder anti-aliasing
    low-pass before sampling), point (True: the recorder samples the current instantaneously at the end of each
    sampling interval instead of averaging it over the interval), internal (True also stores gap voltage, arc current and conductance in INTERNAL).
    Returns i_obs, dv_obs, u0 of shape (S, Ls); zero outside [first arc start - 3, last arc end]."""
    mech = mech or {}
    behind = bool(mech.get("behind", False)) and not ground
    p = decode(theta, ground, arc, behind); S = np.atleast_2d(theta).shape[0]; Ls = len(e)
    net = ground and mech.get("network", True)
    L = p["L"]; R = p["R"]; beta = p["beta"]; tau = p.get("tau")
    Cp = p["Cp"] if mech.get("local_cap", True) else np.full(S, 1e-7)
    meas = mech.get("meas") if INIT else None
    if net and meas is not None:
        Gc = np.zeros(S); Gam = np.zeros(S); alpha = p["alpha"]
    elif net:
        Gc = p["G"]; Gam = W50 ** 2 * p["C0"]; alpha = p["alpha"]
    else:
        Gc = np.zeros(S); Gam = np.zeros(S); alpha = np.zeros(S)
    aa = mech.get("f_aa") is not None
    point = bool(mech.get("point", False))

    def coef(nsub):                                 # step-size dependent coefficients
        hh = 1.0 / FS / nsub
        c = dict(h=hh, hL=hh / L, hCp=hh / Cp)
        if net: c.update(hC0=hh / p["C0"], bden=1.0 / (1.0 + hh * Gc / p["C0"]))
        else: c.update(hC0=np.zeros(S), bden=np.ones(S))
        if aa: c["ca"] = hh * 2 * np.pi * float(mech["f_aa"]); c["da"] = 1.0 / (1.0 + c["ca"])
        return c
    c_fine, c_open = coef(SUB), coef(SUB_OPEN)
    src = (SRC_CAP and not ground) or (SRC_MODE == "2" and ground) or behind
    if behind:
        K = len(TAUS); fl = np.zeros((K, S)); BASIS.clear(); BASIS.update(F=np.zeros((K, S, Ls)), D=np.zeros((S, Ls)))
    if src:
        bb = np.clip(beta, 0.02, 0.98); Lb = bb * L; Lf = (1 - bb) * L; Rb = bb * R; Rf = (1 - bb) * R
        ib = np.zeros(S); w = np.zeros(S); ib_avg = np.zeros(S)
    a_ct = p["tau_ct"] / (p["tau_ct"] + 1.0 / FS) if mech.get("ct", True) and not behind else np.ones(S)
    a_vd = p["tau_vd"] / (p["tau_vd"] + 1.0 / FS) if mech.get("vsensor", True) else np.ones(S)
    if aa:
        fi1 = np.zeros(S); fi2 = np.zeros(S); fv1 = np.zeros(S); fv2 = np.zeros(S); fl1 = np.zeros(S); fl2 = np.zeros(S)
    A_on = np.array([a for a, _ in arcs], float); A_off = np.array([b + 1 for _, b in arcs], float)
    d_on = p["d_on"]
    n_lo = max(0, int(A_on.min()) - 3); n_hi = min(Ls, int(A_off.max()) + 1)

    i = np.zeros(S); u = np.zeros(S); vc = np.zeros(S); iL = np.zeros(S)
    burning = np.zeros(S, bool); lng = np.full(S, np.log(G_EXT)); lgm = lng.copy(); t_on = np.zeros(S)
    lmin, lmax = np.log(G_EXT), np.log(G_MAX)
    i_obs = np.zeros((S, Ls)); dv_obs = np.zeros((S, Ls)); u0 = np.zeros((S, Ls))
    y_ct = np.zeros(S); x_prev = np.zeros(S); y_dv = np.zeros(S); xdv_prev = np.zeros(S); y_u0 = np.zeros(S); xu0_prev = np.zeros(S)
    e_ext = np.append(e, e[-1])
    rec = mech.get("internal", False)
    if rec:
        INTERNAL.clear(); INTERNAL.update(u_gap=np.zeros((S, Ls)), i_arc=np.zeros((S, Ls)), g=np.zeros((S, Ls)))
    for n in range(n_lo, n_hi):
        near = (A_on - 2.0 <= n + 1) & (A_off >= n)
        an, af = A_on[near], A_off[near]
        fine = bool(((A_on - 2.0 <= n + 1) & (A_off + TAIL >= n)).any())
        if meas is not None and not near.any(): continue    # initial-value mode: nothing is simulated between intervals
        nsub = SUB if fine else SUB_OPEN; c = c_fine if fine else c_open
        h = c["h"]; hL = c["hL"]; hCp = c["hCp"]; hC0 = c["hC0"]; bden = c["bden"]
        if aa: ca = c["ca"]; da = c["da"]
        i_begin = (fi2 if aa else i).copy(); i_avg = np.zeros(S); ia_avg = np.zeros(S)
        if src: ib_avg = np.zeros(S)
        if behind: fl_avg = np.zeros((K, S)); w_begin = w.copy(); cl = (h / (TAUS + h))[:, None]
        for k in range(nsub):
            tn = n + k / nsub; ts = tn / FS
            ev = e_ext[n] + (e_ext[n + 1] - e_ext[n]) * ((k + 1) / nsub)
            # --- arc interval: closed between (start - d_on) and the end taken from the recording
            if an.size:
                closed = ((tn >= an[None, :] - d_on[:, None]) & (tn < af[None, :])).any(1)
            else:
                closed = np.zeros(S, bool)
            strike = closed & ~burning
            if strike.any():
                t_on = np.where(strike, ts, t_on)
                if arc == "habedank":
                    lng = np.where(strike, np.log(2 * G_IGN), lng); lgm = np.where(strike, np.log(2 * G_IGN), lgm)
                elif arc == "resistor":
                    lng = np.where(strike, np.log(p["g0"]), lng)
                else:
                    lng = np.where(strike, np.log(G_IGN), lng)
            if meas is not None and strike.any():           # network state at ignition from the recording
                j = max(n - 1, 1); m_i, m_dv, m_u0 = meas
                i0 = 0.0 if net else float(m_i[j]); w0 = float(m_dv[j])
                di0 = 0.0 if net else float(m_i[j] - m_i[j - 1]) * FS; dw0 = float(m_dv[j] - m_dv[j - 1]) * FS
                i = np.where(strike, i0, i); i_begin = np.where(strike, i0, i_begin); i_avg = np.where(strike, i0 * k / nsub, i_avg)
                y_ct = np.where(strike, i0, y_ct); x_prev = np.where(strike, i0, x_prev)
                y_dv = np.where(strike, w0, y_dv)
                if net:
                    v0 = -float(m_u0[j])
                    vc = np.where(strike, v0, vc); u = np.where(strike, -v0, u); iL = np.where(strike, 0.0, iL)
                    y_u0 = np.where(strike, -v0, y_u0); xu0_prev = np.where(strike, -v0, xu0_prev)
                    xdv_prev = np.where(strike, -v0, xdv_prev)
                elif src:
                    w = np.where(strike, w0, w); ib = np.where(strike, i0 + p["Cs"] * dw0, ib)
                    u = np.where(strike, w0 - Rf * i0 - Lf * di0, u); xdv_prev = np.where(strike, w0, xdv_prev)
                    ib_avg = np.where(strike, 0.0, ib_avg)
                else:
                    u = np.where(strike, -(R * i0 + L * di0), u); xdv_prev = np.where(strike, -beta * (R * i0 + L * di0), xdv_prev)
                if aa:
                    fi1 = np.where(strike, i0, fi1); fi2 = np.where(strike, i0, fi2)
                    fv1 = np.where(strike, vc, fv1); fv2 = np.where(strike, vc, fv2); fl1 = np.where(strike, 0.0, fl1); fl2 = np.where(strike, 0.0, fl2)
            burning = closed
            if arc == "habedank":
                gc = np.exp(lng); gm = np.exp(lgm); g = np.where(burning, gc * gm / (gc + gm), 0.0)
            else:
                g = np.where(burning, np.exp(lng), 0.0)
            if rec: ia_avg += g * (ev + u) / nsub
            # --- implicit step for (i_s, u, v_c)
            k2 = hCp * g
            a = 1.0 / (1.0 + k2)
            ru = a * (u - k2 * ev)                     # u+ = ru + a*hCp*i+
            rv = bden * (vc - hC0 * iL)                # vc+ = rv + bden*hC0*i+
            if src:
                hb = h / Lb; hf = h / Lf; hs = h / p["Cs"]; q1 = 1.0 / (1.0 + hb * Rb)
                q2 = q1 / (1.0 + q1 * hb * bden * hC0)
                Dn = 1.0 + hs * q2 * hb; Aw = (w + hs * q2 * (ib - hb * rv)) / Dn; Bw = hs / Dn
                i_new = (i + hf * (Aw - ru)) / (1.0 + hf * Rf + hf * Bw + hf * a * hCp)
                w = Aw - Bw * i_new; ib = q2 * (ib - hb * rv - hb * w)
                u = ru + a * hCp * i_new
                vc = rv + bden * hC0 * ib
                ib_avg += ib / nsub
                if behind:
                    fl = fl + cl * (w[None] - fl); fl_avg += fl / nsub       # first-order responses to w
            else:
                i_new = (i - hL * (ru + rv)) / (1.0 + hL * R + hL * (a * hCp + bden * hC0))
                u = ru + a * hCp * i_new
                vc = rv + bden * hC0 * i_new
            iL = iL + h * Gam * vc
            di_last = (i_new - i) / h
            i = i_new
            if aa:
                fi1 = (fi1 + ca * i) * da; fi2 = (fi2 + ca * fi1) * da
                fv1 = (fv1 + ca * vc) * da; fv2 = (fv2 + ca * fv1) * da
                fl1 = (fl1 + ca * iL) * da; fl2 = (fl2 + ca * fl1) * da
                i_avg += fi2 / nsub
            else:
                i_avg += i_new / nsub
            if not an.size: continue                    # gap open: no arc state to advance
            # --- arc conductance (explicit in ln g)
            ug = ev + u
            if arc == "resistor":
                dl = 0.0
            elif arc == "mayr":
                dl = (h / tau) * (g * ug ** 2 / p["P0"] - 1.0)
            elif arc == "mayr_g":
                Pt = p["P0"] * np.exp(np.minimum((ts - t_on) / p["tauP"], 50.0))
                dl = (h / tau) * (g * ug ** 2 / Pt - 1.0)
            elif arc == "cassie":
                dl = (h / tau) * (ug ** 2 / p["Uc"] ** 2 - 1.0)
            elif arc == "schwarz":
                gg = np.maximum(g, G_EXT)
                dl = (h / (tau * gg ** p["a"])) * (g * ug ** 2 / (p["P0"] * gg ** p["b"]) - 1.0)
            elif arc == "kizilcay":
                ia = np.abs(g * ug); Gst = ia / (p["ua"] + p["r0"] * ia)
                dl = (h / tau) * (Gst / np.maximum(g, 1e-12) - 1.0)
            elif arc == "schavemaker":
                pw = g * ug ** 2
                dl = (h / tau) * (pw / (p["P0"] + p["P1"] * pw) - 1.0)
            else:                                       # habedank
                ia2 = (g * ug) ** 2
                dl = (h / tau) * (ia2 / (gc ** 2 * p["Uc"] ** 2) - 1.0)
                dm = (h / p["tau_m"]) * (ia2 / (gm * p["P0"]) - 1.0)
                lgm = np.where(burning, np.clip(lgm + np.clip(dm, -50, 50), lmin, lmax + 0.7), lgm)
            lng = np.where(burning, np.clip(lng + np.clip(dl, -50, 50), lmin, lmax + (0.7 if arc == "habedank" else 0.0)), lng)
        io, vco, iLo = (fi2, fv2, fl2) if aa else (i, vc, iL)
        didt = (io - i_begin) * FS
        if point: i_avg = io.copy(); didt = di_last
        if rec:
            INTERNAL["u_gap"][:, n] = e_ext[n + 1] + u; INTERNAL["i_arc"][:, n] = ia_avg; INTERNAL["g"][:, n] = g
        if behind:
            BASIS["F"][:, :, n] = fl_avg; BASIS["D"][:, n] = (w - w_begin) * FS; x_true = np.zeros(S)
        elif net and src:
            x_true = i_avg - alpha * (ib_avg - iLo - Gc * vco)
        else:
            x_true = (1 - alpha) * i_avg + alpha * (iLo + Gc * vco) if net else i_avg
        y_ct = a_ct * (y_ct + x_true - x_prev); x_prev = x_true
        i_obs[:, n] = y_ct
        x_dv = w if src else -vco - beta * (R * i_avg + L * didt)
        y_dv = a_vd * (y_dv + x_dv - xdv_prev); xdv_prev = x_dv
        dv_obs[:, n] = y_dv
        if net:
            y_u0 = a_vd * (y_u0 + (-vco) - xu0_prev); xu0_prev = -vco
            u0[:, n] = y_u0
    return i_obs, dv_obs, u0


# ------------------------------------------------------------------ indices (arc-interval samples only)
def ei(x, xh, mask):
    """Error index pooled over the arc samples: sum|x - xh| / sum|x|.  xh (S, Ls) -> (S,)."""
    return np.abs(x[mask] - xh[:, mask]).sum(1) / (np.abs(x[mask]).sum() + 1e-12)


def charge(x, arcs):
    """Charge transferred within each arc interval (cumulative from the start of the interval) [A s]."""
    q = np.zeros_like(x, dtype=float)
    for a, b in arcs:
        q[..., a:b + 1] = np.cumsum(x[..., a:b + 1], axis=-1) / FS
    return q


def r2(x, xh, mask):
    x = x[mask]; xh = xh[:, mask]
    return 1.0 - ((x - xh) ** 2).sum(1) / (((x - x.mean()) ** 2).sum() + 1e-12)
