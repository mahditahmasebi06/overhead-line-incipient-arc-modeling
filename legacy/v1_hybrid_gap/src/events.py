"""Event extraction for incipient-fault modelling (SIF + MIF records only).

For every record:
  * onset n0 from the superimposed-current tape,
  * pre-fault sinusoidal fits (50 Hz + odd harmonics for currents) on the cycles before n0,
    extrapolated over the record -> source voltages e_p(t) [p.u.] and superimposed signals,
  * fault-loop identification: ground (zero-sequence current carries the event) or
    phase-to-phase (two phases with opposite superimposed currents, In ~ 0),
  * measured fault current i_m(t) [A], measured loop voltage v_m(t) [p.u.], its superimposed
    part dv_m(t), and (ground loops) the neutral displacement u0(t) [p.u.],
  * activity mask per cycle and episode segmentation (bursts separated by >= 3 quiet cycles).
"""
import numpy as np

FS = 4096.0; F0 = 50.0; W0 = 2 * np.pi * F0; SPC = FS / F0   # 81.92 samples / cycle
NCYC = 82                                                   # samples per evaluation cycle
# pre-processing settings (defaults of the paper); override for the sensitivity study with
# NEHDA_WIN="org=8,act=6,trig=0.2,quiet=82,pre=2"
import os as _os
WIN = dict(org=8, act=6.0, trig=0.2, quiet=82, pre=2.0)
for _kv in [x for x in _os.environ.get("NEHDA_WIN", "").split(",") if x]:
    _k, _v = _kv.split("="); WIN[_k] = type(WIN[_k])(float(_v))
EPS = 1e-9


def _design(t, harmonics):
    cols = [np.ones_like(t)]
    for h in harmonics:
        cols += [np.cos(h * W0 * t), np.sin(h * W0 * t)]
    return np.stack(cols, 1)


def prefit(x, t, n0, harmonics=(1,)):
    """LS fit of DC + harmonics on the pre-onset window, extrapolated over t. x: (L,C)."""
    lo = max(0, n0 - int(WIN["pre"] * SPC) - 4); hi = max(lo + 40, n0 - 4)
    A = _design(t[lo:hi], harmonics)
    coef, *_ = np.linalg.lstsq(A, x[lo:hi], rcond=None)
    return _design(t, harmonics) @ coef, coef


def onset(I):
    d = np.zeros_like(I); n = int(round(SPC)); d[n:] = I[n:] - I[:-n]
    hc = int(SPC // 2)
    M = len(d) // hc
    e = np.sqrt((d[:M * hc, :3].reshape(M, hc, 3) ** 2).mean(1)).sum(1)
    e[:2] = 0
    thr = 4 * np.percentile(e[2:], 20) + 1e-3 * np.median(e[2:])
    k = int(np.argmax(e > thr))
    seg = np.abs(d[k * hc:(k + 1) * hc, :3]).sum(1)
    return k * hc + int(np.argmax(seg > 0.5 * seg.max()))


def extract(raw, multiphase=None):
    """multiphase: dataset label (True for multi-phase subtypes 0, 2, 3; False for single-phase subtype 1).
    Ground events of a multi-phase subtype are modelled as two-phase-to-ground (2LG) loops."""
    x = raw.astype(np.float64); L = len(x); t = np.arange(L) / FS
    I, V = x[:, :4], x[:, 4:7]
    n0 = onset(I)
    if n0 < 45:                         # need some pre-fault data for the fit
        n0 = 45
    Vfit, cv = prefit(V, t, n0)
    amp = np.hypot(cv[1], cv[2])                         # fundamental peak per phase
    Vn = (V - cv[0]) / amp                               # measured phase voltages, p.u.
    E = (Vfit - cv[0]) / amp                             # extrapolated source voltages, p.u.
    Ifit, _ = prefit(I, t, n0, harmonics=(1, 3, 5))
    dI = I - Ifit                                        # superimposed currents (A)
    w = slice(n0, min(L, n0 + int(4 * SPC)))
    rms = np.sqrt((dI[w] ** 2).mean(0))
    ground = rms[3] > 0.5 * rms[:3].max()
    if ground:
        c = [abs(np.dot(dI[w, k], dI[w, 3])) / (np.linalg.norm(dI[w, k]) * np.linalg.norm(dI[w, 3]) + EPS)
             * rms[k] for k in range(3)]
        order = [int(k) for k in np.argsort(c)[::-1]]
        p = order[0]; q = None
        e = E[:, p]
        i_m = dI[:, 3].copy()
        v_m = Vn[:, p]
        if multiphase:                                   # 2LG: bonded faulted pair, driving voltage (E_p+E_q)/2
            q = order[1]
            e = 0.5 * (E[:, p] + E[:, q])
            v_m = 0.5 * (Vn[:, p] + Vn[:, q])
        u0 = Vn.mean(1) - E.mean(1)                     # neutral displacement (superimposed), p.u.
    else:
        p, q = [int(k) for k in np.argsort(rms[:3])[::-1][:2]]
        e = E[:, p] - E[:, q]
        i_m = 0.5 * (dI[:, p] - dI[:, q])
        v_m = Vn[:, p] - Vn[:, q]
        u0 = None
    # sign convention: fault current follows the loop voltage at breakdown
    k = n0 + int(np.argmax(np.abs(i_m[n0:n0 + 20])))
    s = np.sign(i_m[k]) * np.sign(e[n0] if abs(e[n0]) > 0.05 else e[k])
    if s < 0:
        i_m = -i_m
    # activity per evaluation cycle (relative to pre-fault noise of the fault-current signal)
    org = max(0, n0 - WIN["org"])                        # evaluation grid aligned to the onset
    ncy = (L - org) // NCYC
    cyc_pk = np.abs(i_m[org:org + ncy * NCYC].reshape(ncy, NCYC)).max(1)
    pre = slice(max(0, n0 - int(SPC)), n0)
    noise = np.sqrt((i_m[pre] ** 2).mean()) if n0 > 60 else np.median(np.abs(i_m)) / 0.67
    active = cyc_pk > max(WIN["act"] * noise, 0.02 * WIN["act"] * cyc_pk.max())
    # episodes = runs of active cycles separated by >= 3 quiet cycles
    idx = np.where(active)[0]; eps = []
    if len(idx):
        start = prev = idx[0]
        for c in idx[1:]:
            if c - prev > 3:
                eps.append((start, prev)); start = c
            prev = c
        eps.append((start, prev))
    return dict(n0=n0, t=t, e=e, i_m=i_m, v_m=v_m, dv_m=v_m - e, u0=u0, ground=bool(ground), p=p, q=q,
                active=active, episodes=eps, org=org, E=E, Vn=Vn, dI=dI, sign=int(s),
                loop=('2LG' if (ground and multiphase) else 'SLG') if ground else 'LL')
