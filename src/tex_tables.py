"""LaTeX table bodies of the paper, generated from results/summary.json (written to tables/*.tex)."""
import sys, os, json
import numpy as np, pandas as pd
S = json.load(open("results/summary.json")); SO = S; OUT = "tables"; os.makedirs(OUT, exist_ok=True)
CL = [("phase_long", "P-F"), ("phase_short", "P-B"), ("ground", "G")]


def f2(x, n=2):
    if x is None or not np.isfinite(x): return "--"
    s = f"{x:.{n}f}"
    if float(s) == 0: s = s.lstrip("-")
    return "$-$" + s[1:] if s.startswith("-") else s


def sig(x):
    """Two to three significant digits for physical quantities."""
    if x is None or not np.isfinite(x): return "--"
    a = abs(x)
    if a >= 100: return f"{x:.0f}"
    if a >= 10: return f"{x:.0f}"
    if a >= 1: return f"{x:.1f}"
    if a >= 0.1: return f"{x:.2f}"
    return f"{x:.3f}"


def ci(v, n=None):
    if n is None: n = 3 if v and abs(v[0]) < 0.0995 else 2
    return f"{f2(v[0], n)} ({f2(v[1], n)}--{f2(v[2], n)})" if v else "--"


def save(name, lines):
    open(f"{OUT}/{name}.tex", "w").write("\n".join(lines) + "\n"); print(name); print("\n".join(lines))


# fit quality
L = []
for k, lab in CL:
    r = S["fit"][k]
    L.append(f"{lab} ({r['events']}) & {ci(r['EI_i'])} & {ci(r.get('EI_q'))} & {ci(r['EI_dv'])} & "
             f"{ci(r['EI_u0']) if 'EI_u0' in r else '--'}\\\\")
save("tab_fit", L)

# physical quantities
ROWS = [("L_mH", "$L$ (mH)"), ("R_ohm", "$R$ ($\\Omega$)"), ("Cp_uF", "$C_p$ ($\\mu$F)"), ("Cs_uF", "$C_s$ ($\\mu$F)"), ("beta", "$\\beta$"),
        ("C0_uF", "$C_0$ ($\\mu$F)"), ("zeta0", "$G/(\\omega_{50}C_0)$"), ("tau_ms", "$\\tau$ (ms)"), ("P0_kW", "$P_0$ (kW)"), ("tau_ct_ms", "$\\tau_{ct}$ (ms)"),
        ("tau_vd_ms", "$\\tau_{vd}$ (ms)"), ("Rl_ohm", "$R_l$ ($\\Omega$)"), ("tau_l_ms", "$L_l/R_l$ (ms)"), ("Cl_uF", "$C_l$ ($\\mu$F)"),
        ("u_arc_kv", "$|u_g|$ (kV)"), ("i_arc_pk", "peak $|i_a|$ (A)")]
L = []
for key, lab in ROWS:
    c = []
    for k, _ in CL:
        v = S["phys"][k].get(key)
        c.append(f"{sig(v[1])} ({sig(v[0])}--{sig(v[2])})" if v else "--")
    L.append(f"{lab} & " + " & ".join(c) + "\\\\")
L.append("\\midrule")
c1 = [f2(S["fit"][k]["EI_v"][0]) + " / " + f2(S["fit"][k]["EI_v0"][0]) for k, _ in CL]
L.append("$\\EI_v$ model / no fault & " + " & ".join(c1) + "\\\\")
L.append("$\\EI_{dv}$ noise floor & " + " & ".join(f2(S["noise_floor_dv"][k]) for k, _ in CL) + "\\\\")
L.append("peak bias (decades) & " + " & ".join(f2(S["fit"][k]["peak_bias"][0]) for k, _ in CL) + "\\\\")
L.append("range of $J$, five restarts & " + " & ".join(f2(S["fit"][k]["J_range"][0], 3 if S["fit"][k]["J_range"][0] < 0.1 else 2) for k, _ in CL) + "\\\\")
save("tab_phys", L)

# alternatives
NAMES = [("resistor", "Constant resistance", 1), ("cassie", "Cassie", 2), ("mayr", "Mayr", 2), ("mayr_g", "Mayr, growing cooling", 3), ("schavemaker", "Schavemaker", 3),
         ("kizilcay", "Kizilcay", 3), ("schwarz", "Schwarz type", 4), ("habedank", "Habedank", 4)]


def cell(v, short=False):
    if not v: return "-- & --" if short else "-- & -- & -- & --"
    p = v["p"]; ps = "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.001 else f"{p:.2f}" if p >= 0.095 else f"{p:.3f}")
    dj = f2(v['dJ'][0], 3 if abs(v['dJ'][0]) < 0.0995 else 2)
    if short: return f"{dj} & {v['better']}/{v['worse']}"
    return f"{dj} & {v['mean_rank']:.1f} & {ps} & {v['better']}/{v['worse']}"


def line(lab, e):
    return f"{lab} & " + cell(e.get("phase_long"), True) + " & " + cell(e.get("phase_short")) + " & " + cell(e.get("ground")) + "\\\\"


L = []
for key, lab, npar in NAMES:
    e = SO["equations"].get(key)
    if e: L.append(line(f"{lab} ({npar})", e))
L.append("\\midrule")
for key, lab in [("abl_nolocalcap", "Without $C_p$"), ("abl_src", "With $C_s$ at the recorder"), ("abl_novsensor", "Ideal divider"),
                 ("abl_noct", "Ideal current sensor"), ("abl_aa", "Anti-aliasing filter$^\\ast$"), ("abl_point", "Instantaneous sampling")]:
    e = S["ablation"].get(key)
    if e: L.append(line(lab, e))
save("tab_alt", L)

# prediction
if "predict" in SO:
    L = []
    for k, lab in CL + [("all", "All")]:
        r = SO["predict"].get(k)
        if not r: continue
        g = lambda c: f2(r.get(c, float("nan")))
        L.append(f"{lab} & {r['events']} & {g('tr_EI_q')} & {g('te_EI_q')} & {g('fu_EI_q')} & {g('tr_EI_dv')} & {g('te_EI_dv')} & {g('fu_EI_dv')}\\\\")
    save("tab_pred", L)

# settings
if SO.get("settings"):
    LAB = {"win_kr05": "relative threshold 0.05", "win_kr20": "relative threshold 0.2", "win_gap2": "merged gap 2 samples", "win_gap8": "merged gap 8 samples",
           "win_pre1": "pre-fault fit, 1 cycle", "win_pre3": "pre-fault fit, 3 cycles", "win_slow31": "slow component, 31 samples$^\\dagger$",
           "win_slow61": "slow component, 61 samples$^\\dagger$", "win_bgap20": "P-B merging gap 20 samples$^\\ddagger$",
           "win_bgap82": "P-B merging gap 82 samples$^\\ddagger$"}
    L = []
    for t, lab in LAB.items():
        r = SO["settings"].get(t)
        if not r: continue
        L.append(f"{lab} & {r['usable']} & {r['changed']} & {f2(r['mv_path'])} & {f2(r['mv_arc'])} & {f2(r['mv_return'])} & {f2(r['dEI_q'])} & {f2(r['dEI_dv'])}\\\\")
    r = SO.get("settings_ref_restarts")
    if r:
        L.append("\\midrule")
        L.append(f"seed-0 restart vs.\\ best of other four & {SO['data']['usable']} & -- & {f2(r['mv_path'])} & {f2(r['mv_arc'])} & {f2(r['mv_return'])} & {f2(r['dEI_q'])} & {f2(r['dEI_dv'])}\\\\")
    save("tab_set", L)
