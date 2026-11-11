"""Estimability: (a) spread of each parameter between restarts, (b) blind recovery from synthetic records."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, figstyle as S
import matplotlib.pyplot as plt
S.setup()
PAR = ["L", "rho", "Cp", "Cs", "beta", "d_on", "tau", "P0", "tauP", "C0", "G", "alpha", "tau_ct", "tau_vd"]
LAB = [r"$L$", r"$\rho$", r"$C_p$", r"$C_s$", r"$\beta$", r"$d_{on}$", r"$\tau$", r"$P_0$", r"$\tau_P$", r"$C_0$", r"$G$", r"$\alpha$", r"$\tau_{ct}$", r"$\tau_{vd}$"]
CL = ["phase_long", "phase_short", "ground"]; CLAB = ["P-F", "P-B", "G"]
sp = pd.read_csv("results/seed_spread.csv"); rc = pd.read_csv("results/recover_summary.csv") if os.path.exists("results/recover_summary.csv") else None
A = np.full((3, len(PAR)), np.nan); B = A.copy(); N = np.zeros(3, int)
for i, k in enumerate(CL):
    g = sp[sp.klass == k]
    for j, p in enumerate(PAR):
        if f"sp_{p}" in g and g[f"sp_{p}"].notna().any(): A[i, j] = np.nanmedian(g.groupby("grp")[f"sp_{p}"].median())
    if rc is not None:
        g = rc[rc.klass == k]; N[i] = len(g)
        for j, p in enumerate(PAR):
            if f"ok_{p}" in g and g[f"ok_{p}"].notna().any(): B[i, j] = g[f"ok_{p}"].dropna().astype(bool).mean()
fig, axs = plt.subplots(2, 1, figsize=(S.COL2, 2.5), gridspec_kw=dict(hspace=.75, left=.165, right=.93, top=.9, bottom=.1))
S.heat(axs[0], A, CLAB, LAB, cmap=S.SEQ, vmin=0, vmax=1, fmt="{:.2f}", cbar_label="spread / search range")
axs[0].set_title("(a) Range of the estimates over five restarts, relative to the search range (median over events)", fontsize=7.5)
S.heat(axs[1], B, [f"{c} ({n})" for c, n in zip(CLAB, N)], LAB, cmap=S.SEQ.reversed(), vmin=0, vmax=1, fmt="{:.2f}", cbar_label="share recovered")
axs[1].set_title("(b) Blind recovery: share of records with the parameter recovered (0.3 decades; 10% of the range for linear parameters)", fontsize=7.5)
S.save(fig, "fig_estim")
