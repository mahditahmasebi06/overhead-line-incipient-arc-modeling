"""Table of the worked examples: parameter, physical significance, signature in the recorder signals, estimate, Delta J."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, model as M, fit as F
C = json.load(open("results/case.json")); PU = F.PU_KV * 1e3; OUT = os.environ.get("TABDIR", "tables")


def g3(x):
    a = abs(x)
    if a >= 100: return f"{x:.0f}"
    if a >= 10: return f"{x:.1f}"
    if a >= 1: return f"{x:.2f}"
    if a >= .01: return f"{x:.3f}"
    return f"{x:.4f}"


def phys(f):
    c = C[f]; g = len(c["names"]) == len(M.names(True)) and "C0" in c["names"]
    th = np.array(c["est"][str(c["best_seed"])]["theta"]); p = M.decode(th[None], g)
    o = dict(d_on=f"{p['d_on'][0]:.2f} samples", rho=f"{p['rho'][0]:.2f} ($R={p['R'][0] * PU:.1f}~\\Omega$)", L=f"{p['L'][0] * PU * 1e3:.1f} mH",
             Cp=f"{g3(p['Cp'][0] / PU * 1e6)} $\\mu$F", beta=f"{p['beta'][0]:.2f}", tau=f"{g3(p['tau'][0] * 1e3)} ms", P0=f"{g3(p['P0'][0] * PU / 1e3)} kW",
             tau_ct=f"{g3(p['tau_ct'][0] * 1e3)} ms", tau_vd=f"{g3(p['tau_vd'][0])} s")
    if g:
        o.update(C0=f"{g3(p['C0'][0] / PU * 1e6)} $\\mu$F", G=f"{g3(p['G'][0] / (M.W50 * p['C0'][0]))} ($G/\\omega_{{50}}C_0$)", alpha=f"{p['alpha'][0]:.2f}")
    return o


ROWS = [("tau", "$\\tau$", "thermal time constant of the arc", "whether the arc conducts through a current zero; decay of the conductance in short intervals"),
        ("P0", "$P_0$", "cooling power of the arc", "level of the gap voltage; weak effect on the recorder signals"),
        ("d_on", "$d_{on}$", "lead of the arc start on the first sample above threshold", "timing of the first current rise"),
        ("L", "$L$", "series inductance of the loop", "amplitude of the current; with $C_0$ or $C_p$, frequency of the oscillation"),
        ("rho", "$\\rho$", "resistance-to-reactance ratio of the loop", "damping and phase of the current"),
        ("beta", "$\\beta$", "share of the series impedance behind the recorder", "amplitude of the voltage disturbance at the recorder"),
        ("Cp", "$C_p$", "line capacitance near the fault", "fast charge exchange at the arc start"),
        ("C0", "$C_0$", "zero-sequence capacitance of the network", "step of $u_0$ per unit of transferred charge"),
        ("G", "$G$", "losses of the zero-sequence circuit", "decay of $u_0$ (mainly after the arc)"),
        ("alpha", "$\\alpha$", "share of $C_0$ between recorder and fault", "difference between recorder and fault current in ground loops"),
        ("tau_ct", "$\\tau_{ct}$", "time constant of the Rogowski-coil integrator", "droop of the recorded current in long intervals"),
        ("tau_vd", "$\\tau_{vd}$", "time constant of the capacitive divider", "droop of the recorded voltage")]
P = {f: phys(f) for f in C}; L = []
for key, sym, sig, eff in ROWS:
    cells = []
    for f in list(C):
        if key in P[f]:
            s = C[f]["sens"][key]; dm, dp = s["minus"], s["plus"]
            fmt = lambda x: "0.00" if abs(x) < .005 else f"{x:+.2f}".replace("-", "$-$")
            cells += [P[f][key], f"{fmt(dm)} / {fmt(dp)}"]
        else: cells += ["--", "--"]
    L.append(f"{sym} & {sig} & {eff} & " + " & ".join(cells) + "\\\\")
open(f"{OUT}/tab_case.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
for f in list(C):
    c = C[f]; fin = {s: h[-1] for s, h in c["hist"].items()}
    g01 = {s: next(i + 1 for i, v in enumerate(h) if v <= h[-1] + .01) for s, h in c["hist"].items()}
    print(f, "final J", {s: round(v, 4) for s, v in fin.items()}, "gen within 0.01", g01, "start", {s: round(h[0], 3) for s, h in c["hist"].items()})
