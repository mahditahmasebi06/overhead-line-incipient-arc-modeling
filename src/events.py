"""Pre-processing of one field record for arc modelling.

For every record:
  * onset n0 from the superimposed-current tape,
  * pre-fault sinusoidal fits (50 Hz, plus harmonics 3 and 5 for currents) on the cycles before n0, extrapolated
    over the record -> source voltages e_p(t) [p.u.] and superimposed signals. The pre-fault data are used for
    nothing else,
  * fault loop: ground (the neutral current carries the event) or phase-to-phase,
  * measured fault current i_m(t) [A], measured loop voltage v_m(t) [p.u.], its superimposed part dv_m(t), and
    (ground loops) the neutral displacement u0(t) [p.u.],
  * ground loops: the slow component of the residual current (running median over half a cycle) is removed.
    After the arc has gone out the recorder still carries the free oscillation of the zero-sequence circuit and a
    slowly decaying unidirectional component; neither flows through the arc (the faulted-phase voltage is no
    longer held at the arc voltage). The same operator is applied to the model current (see `slow`),
  * arc intervals: the runs of samples in which the measured fault current exceeds the detection threshold.
    Their start and end are inputs of the model; only the samples inside them are used for estimation and scoring.
"""
import os
import numpy as np
from scipy.ndimage import median_filter

FS = 4096.0; F0 = 50.0; W0 = 2 * np.pi * F0; SPC = FS / F0   # 81.92 samples / cycle
# settings (defaults of the paper); override for the sensitivity study with NEARC_SET="kn=6,kr=0.1,gap=4,pre=2"
#   kn, kr : detection threshold = max(kn * sigma_prefault, kr * peak fault current)
#   gap    : above-threshold samples separated by at most `gap` samples belong to the same arc interval
#   minlen : shortest interval kept (samples);  pre : cycles used for the pre-fault fit
#   slow   : length (samples) of the running median that defines the slow component of a ground-loop current
SET = dict(kn=6.0, kr=0.1, gap=4, minlen=2, pre=2.0, slow=41, bgap=41)
for _kv in [x for x in os.environ.get("NEARC_SET", "").split(",") if x]:
    _k, _v = _kv.split("="); SET[_k] = type(SET[_k])(float(_v))
EPS = 1e-9
DIRN = os.environ.get("NEARC_DIRN", "1") == "1"      # 0: every phase-to-phase arc is taken to be on the monitored feeder


def _design(t, harmonics):
    cols = [np.ones_like(t)]
    for h in harmonics:
        cols += [np.cos(h * W0 * t), np.sin(h * W0 * t)]
    return np.stack(cols, 1)


def prefit(x, t, n0, harmonics=(1,)):
    """LS fit of DC + harmonics on the pre-onset window, extrapolated over t. x: (L,C)."""
    lo = max(0, n0 - int(SET["pre"] * SPC) - 4); hi = max(lo + 40, n0 - 4)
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


def slow(x):
    """Slow component: running median over SET['slow'] samples along the last axis (zero padding)."""
    n = int(SET["slow"])
    if n <= 1: return np.zeros_like(x)
    return median_filter(x, size=(1,) * (x.ndim - 1) + (n,), mode="constant", cval=0.0)


def arc_intervals(i_m, n0):
    """Runs of samples with |i_m| above the detection threshold -> list of (first, last) sample indices."""
    x = np.abs(i_m)
    pre = i_m[max(0, n0 - int(SPC)):max(1, n0 - 2)]
    sigma = 1.4826 * np.median(np.abs(pre - np.median(pre))) if len(pre) > 20 else np.median(x) / 0.67   # robust
    thr = max(SET["kn"] * sigma, SET["kr"] * x[max(0, n0 - 20):].max())
    on = np.where(x > thr)[0]; on = on[on >= n0 - 20]
    iv = []
    for k in on:
        if iv and k - iv[-1][1] <= SET["gap"] + 1: iv[-1][1] = int(k)
        else: iv.append([int(k), int(k)])
    return [(a, b) for a, b in iv if b - a + 1 >= SET["minlen"]], float(thr), float(sigma)


def extract(raw):
    """Two passes: the onset is moved back to the first arc sample when the arc starts before the detected onset,
    so that the pre-fault fits contain no arc samples."""
    n0 = max(onset(raw.astype(np.float64)[:, :4]), 45)   # some pre-fault data are needed for the fit
    ev = _extract(raw, n0)
    if ev["arcs"] and ev["arcs"][0][0] < n0 - 1 and ev["arcs"][0][0] >= 45:
        ev = _extract(raw, ev["arcs"][0][0])
    return ev


def _extract(raw, n0):
    x = raw.astype(np.float64); L = len(x); t = np.arange(L) / FS
    I, V = x[:, :4], x[:, 4:7]
    Vfit, cv = prefit(V, t, n0)
    amp = np.hypot(cv[1], cv[2])                         # fundamental peak per phase
    Vn = (V - cv[0]) / amp                               # measured phase voltages, p.u.
    E = (Vfit - cv[0]) / amp                             # extrapolated source voltages, p.u.
    Ifit, _ = prefit(I, t, n0, harmonics=(1, 3, 5))
    dI = I - Ifit                                        # superimposed currents (A)
    w = slice(n0, min(L, n0 + int(4 * SPC)))
    rms = np.sqrt((dI[w] ** 2).mean(0))
    ground = bool(rms[3] > 0.5 * rms[:3].max())
    if ground:
        c = [abs(np.dot(dI[w, k], dI[w, 3])) / (np.linalg.norm(dI[w, k]) * np.linalg.norm(dI[w, 3]) + EPS)
             * rms[k] for k in range(3)]
        p = int(np.argmax(c)); q = None
        e = E[:, p]; i_m = dI[:, 3].copy(); v_m = Vn[:, p]
        u0 = Vn.mean(1) - E.mean(1)                     # neutral displacement (superimposed), p.u.
    else:
        p, q = [int(k) for k in np.argsort(rms[:3])[::-1][:2]]
        e = E[:, p] - E[:, q]; i_m = 0.5 * (dI[:, p] - dI[:, q]); v_m = Vn[:, p] - Vn[:, q]
        u0 = None
    # sign convention: the fault current follows the loop voltage at the first strike
    k = n0 + int(np.argmax(np.abs(i_m[n0:n0 + 20])))
    s = np.sign(i_m[k]) * np.sign(e[n0] if abs(e[n0]) > 0.05 else e[k])
    if s < 0: i_m = -i_m
    i_raw = i_m.copy()
    if ground: i_m = i_m - slow(i_m)
    arcs, thr, sigma = arc_intervals(i_m, n0)
    mask = np.zeros(L, bool)
    for a, b in arcs: mask[a:b + 1] = True
    # direction of the superimposed energy at the recorder (phase quantities without the zero-sequence part, recorder
    # orientation): negative -> the arc is on the monitored feeder and the recorder current is the arc current;
    # positive -> the energy flows into the monitored feeder, the arc lies behind the recorder.
    dVa = (Vn - E); dVa = dVa - dVa.mean(1, keepdims=True); dIa = dI[:, :3] - dI[:, :3].mean(1, keepdims=True)
    den = np.linalg.norm(dVa[mask]) * np.linalg.norm(dIa[mask])
    dirn = float((dVa[mask] * dIa[mask]).sum() / den) if den > 0 else 0.0
    behind = bool((not ground) and dirn > 0 and DIRN)
    if behind and arcs:
        # The recorder current is the response of the monitored feeder, not the arc current: its above-threshold runs
        # mark the disturbance, not the conduction of the arc. Runs closer than half a cycle form one interval that
        # starts at the ignition; inside it the arc equation decides when conduction ends.
        if s < 0: i_m = -i_m; i_raw = -i_raw; s = 1.0      # recorder orientation: current into the monitored feeder
        mg = [list(arcs[0])]
        for a, b in arcs[1:]:
            if a - mg[-1][1] <= SET["bgap"] + 1: mg[-1][1] = b
            else: mg.append([a, b])
        arcs = [(a, b) for a, b in mg]; mask[:] = False
        for a, b in arcs: mask[max(0, a - 2):b + 1] = True     # the two samples in which the ignition may lie are scored
    return dict(n0=n0, t=t, e=e, i_m=i_m, v_m=v_m, dv_m=v_m - e, u0=u0, ground=ground, p=p, q=q, arcs=arcs, mask=mask, dirn=dirn, behind=behind,
                n_arc=int(mask.sum()), thr=thr, sigma=sigma, E=E, Vn=Vn, dI=dI, sign=int(s), i_raw=i_raw)
