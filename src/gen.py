"""Stochastic event generator for NE-HDA + distributional validation.

1. Parameter sets identified per record (one representative per duplicate cluster) are grouped by
   physical loop class: ground-isolated (kappa < 0.5), ground-compensated (kappa >= 0.5), phase-phase.
2. Marginals: for every parameter (in its search-space scale, log10 where applicable) the best of
   {normal, skew-normal, logistic, scaled beta on the bounds} by AIC.
3. Dependence: Gaussian copula on normal scores (rank correlation preserved).  'independent' = marginals only.
4. Synthetic events are simulated on the pre-fault voltage templates of real records of the same class.
5. Event-level statistics are computed identically for real and synthetic events; fidelity = KS distance,
   evaluated on held-out clusters (2-fold over clusters, repeated).
"""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scipy import stats
import events as E, model as M, fit as F

FAMILIES = ["norm", "skewnorm", "logistic", "beta"]


def fit_marginal(x, lo, hi):
    best = None
    for fam in FAMILIES:
        try:
            if fam == "beta":
                z = np.clip((x - lo) / (hi - lo), 1e-4, 1 - 1e-4)
                a, b, _, _ = stats.beta.fit(z, floc=0, fscale=1)
                ll = stats.beta.logpdf(z, a, b).sum() - len(x) * np.log(hi - lo); k = 2
                dist = ("beta", (a, b, lo, hi - lo))
            else:
                D = getattr(stats, fam); par = D.fit(x); ll = D.logpdf(x, *par).sum(); k = len(par)
                dist = (fam, par)
            aic = 2 * k - 2 * ll
            if np.isfinite(aic) and (best is None or aic < best[0]):
                best = (aic, dist)
        except Exception:
            pass
    return best[1]


def ppf(dist, u):
    fam, par = dist
    return getattr(stats, fam).ppf(u, *par)


class Generator:
    def __init__(self, Theta, bnds, copula=True):
        self.b = np.array(bnds); self.copula = copula
        self.marg = [fit_marginal(Theta[:, j], *self.b[j]) for j in range(Theta.shape[1])]
        # normal scores of the empirical ranks -> copula correlation
        U = (stats.rankdata(Theta, axis=0) - 0.5) / len(Theta)
        Z = stats.norm.ppf(U)
        Rm = np.corrcoef(Z.T) if len(Theta) > 2 else np.eye(Theta.shape[1])
        Rm = np.nan_to_num(Rm) + 1e-6 * np.eye(len(Rm))
        w, V = np.linalg.eigh(Rm); Rm = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T   # PSD repair
        d = np.sqrt(np.diag(Rm)); self.R = Rm / np.outer(d, d)

    def sample(self, n, rng):
        D = len(self.marg)
        Z = rng.multivariate_normal(np.zeros(D), self.R if self.copula else np.eye(D), size=n)
        U = np.clip(stats.norm.cdf(Z), 1e-4, 1 - 1e-4)
        X = np.column_stack([ppf(self.marg[j], U[:, j]) for j in range(D)])
        return np.clip(X, self.b[:, 0], self.b[:, 1])


def event_stats(i_obs, dv, u0, n0, ground, e):
    """Statistics of the FIRST episode (from onset to 4 cycles later), identical for real and synthetic."""
    w = slice(max(0, n0 - 10), min(len(i_obs), n0 + 4 * 82))
    x = i_obs[w]; pk = np.abs(x).max() + 1e-9
    cyc = np.abs(x[: len(x) // 82 * 82].reshape(-1, 82)).max(1)
    dur = int((cyc > 0.15 * pk).sum())
    above = np.abs(x) > 0.3 * pk
    pulses = int(np.sum(above[1:] & ~above[:-1]) + above[0])
    k = n0 - 10 + int(np.argmax(np.abs(x) > 0.5 * pk))
    pow_ = float(abs(e[min(max(k, 0), len(e) - 1)]))
    dvm = float(np.abs(dv[w]).max())
    out = dict(log_peak=float(np.log10(pk)), duration_cyc=dur, pulses=pulses, pow=pow_, dv_max=dvm)
    if ground:
        out["u0_end"] = float(np.abs(u0[min(len(u0) - 1, n0 + 4 * 82 - 1)]))
    return out


def real_stats(ev):
    return event_stats(ev["i_m"], ev["dv_m"], ev["u0"] if ev["ground"] else None, ev["n0"], ev["ground"], ev["e"])


def synth_stats(gen, templates, n_per, rng, ground, trigger_pool=()):
    """trigger_pool: list of trigger-offset sequences (samples after onset) observed in training records;
    breakdown instants after the first are a stochastic point process -> bootstrap whole sequences."""
    rows = []
    for ev in templates:
        th = gen.sample(n_per, rng)
        trig = ()
        if len(trigger_pool):
            seq = trigger_pool[rng.integers(len(trigger_pool))]
            trig = tuple(int(ev["n0"] + o) for o in seq if ev["n0"] + o < len(ev["e"]))
        io, dv, u0, _ = M.simulate(th, ground, ev["e"], ev["n_start"], ev["n0"], trig)
        for s in range(n_per):
            if not np.all(np.isfinite(io[s])):
                continue
            rows.append(event_stats(io[s], dv[s], u0[s] if ground else None, ev["n0"], ground, ev["e"]))
    return rows
