"""Paper heat maps.
Fig. A: (a) cluster-level median indices per subtype; (b) paired change of J against NE-HDA for classical gap
        models and mechanism ablations, with the 5-seed optimizer range of NE-HDA as reference row.
Fig. B: (a) optimizer-free objective slices (local sensitivity); (b) blind recovery error; (c) generator KS."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import figstyle as S
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import model as M
S.setup()
PL = {"delta_ms": r"$\delta$", "rho": r"$R/X$", "L": r"$L$", "Cp": r"$C_p$", "C0": r"$C_0$", "G": r"$G$",
      "alpha": r"$\alpha$", "beta": r"$\beta$", "tau": r"$\tau$", "P0": r"$P_0$", "tauP": r"$\tau_P$", "Umin": r"$U_{\min}$",
      "dU": r"$\Delta U$", "tau_r": r"$\tau_r$", "tau_ct": r"$\tau_{ct}$", "tau_vd": r"$\tau_{vd}$"}

# ============================================================== figure A
ci = pd.read_csv("results/ci_subtype.csv")
idx = ["EI_i", "EI_h1", "EI_q", "EI_v", "EI_dv", "EI_u0"]; key = {"EI_h1": "EIh1"}
lab = [r"EI$_i$", r"EI$_{h1}$", r"EI$_q$", r"EI$_v$", r"EI$_{dv}$", r"EI$_{u0}$"]
ncl = ci[ci.idx == "EI_i"].set_index("sub").n_clu
A1 = np.array([[ci[(ci["sub"] == s) & (ci.idx == key.get(c, c))].med_clu.squeeze() if len(ci[(ci["sub"] == s) & (ci.idx == key.get(c, c))]) else np.nan
                for c in idx] for s in range(4)], float)
rows1 = [f"{'SIF' if s < 2 else 'MIF'} {s} ({ncl[s]} ev.)" for s in range(4)]
pr = pd.read_csv("results/paired.csv"); st = pd.read_csv("results/seed_stats.csv").set_index("file")
fo = sorted(st.index, key=lambda f: (st.loc[f, "sub"], f))
rord = ["Mayr", "Cassie", "Schwarz", "Kizilcay", "- network", "- network (J w/o u0)", "- voltage divider", "2LG equivalent", "- recovery", "- escalation",
        "- cooling growth", "- local Cp"]
rlab = ["Mayr gap", "Cassie gap", "Schwarz gap", "Kizilcay gap", r"$-$ network", r"$-$ network (no $u_0$ in $J$)", r"$-$ capacitive divider", "2LG equivalent",
        r"$-$ recovery", r"$-$ escalation", r"$-$ cooling growth", r"$-$ local $C_p$"]
D = np.full((len(rord), len(fo)), np.nan); O = np.zeros_like(D, bool)
for i, rw in enumerate(rord):
    for j, f in enumerate(fo):
        q = pr[(pr.row == rw) & (pr.file == f)]
        if len(q): D[i, j] = q.dJ.iloc[0]; O[i, j] = bool(q.outside.iloc[0])
SR = st.loc[fo, "J_range"].values[None]

fig = plt.figure(figsize=(S.COL2, 2.8))
axa = fig.add_axes([.085, .13, .25, .72]); axb = fig.add_axes([.505, .235, .44, .615]); axs = fig.add_axes([.505, .135, .44, .062])
S.heat(axa, A1, rows1, lab, vmin=0, vmax=1, fmt="{:.2f}", fsz=6.8, cbar_label="median EI over independent events")
axa.set_title("(a) Fit quality by subtype", loc="left", pad=4)
norm = TwoSlopeNorm(vmin=-1.2, vcenter=0, vmax=1.2)
cm = S.DIV.copy(); cm.set_bad("white")
im = axb.imshow(np.ma.masked_invalid(D), cmap=cm, norm=norm, aspect="auto", interpolation="nearest")
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        v = D[i, j]
        if np.isfinite(v):
            txt = f"{100 * v:.0f}".replace("-0", "0") if abs(100 * v) < .5 else f"{100 * v:.0f}".replace("-", "\u2212")
            sig = O[i, j] and abs(v) >= .02
            ax_c = "white" if abs(v) > .75 else S.INK
            axb.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=ax_c if sig else S.MUTED)
            if sig:
                axb.add_patch(plt.Rectangle((j - .44, i - .40), .88, .80, fill=False, ec=S.INK, lw=.7, zorder=4))
        else:
            axb.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", ec=S.GRID, hatch="////", lw=0))
axb.set_yticks(range(len(rlab))); axb.set_yticklabels(rlab, fontsize=6.8); axb.set_xticks([])
axb.tick_params(length=0, pad=2)
for s_ in axb.spines.values(): s_.set_visible(False)
axb.set_xticks(np.arange(-.5, len(fo)), minor=True); axb.set_yticks(np.arange(-.5, len(rord)), minor=True)
axb.grid(which="minor", color="white", lw=.8); axb.tick_params(which="minor", length=0)
axb.axhline(3.5, color=S.INK, lw=.6)
subs = [st.loc[f, "sub"] for f in fo]
for k in range(1, len(fo)):
    if subs[k] != subs[k - 1]:
        axb.axvline(k - .5, color=S.INK, lw=.6); axs.axvline(k - .5, color=S.INK, lw=.6)
for s_ in sorted(set(subs)):
    cols_s = [k for k, v in enumerate(subs) if v == s_]
    axb.text(np.mean(cols_s), -.75, f"subtype {s_}", ha="center", va="bottom", fontsize=6.8)
axb.set_title("(b) Paired change of $J$ against NE-HDA (positive: worse)", loc="left", pad=13)
axs.imshow(SR, cmap=plt.get_cmap("Greys"), vmin=0, vmax=1.5, aspect="auto")
for j, v in enumerate(SR[0]):
    axs.text(j, 0, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.4, color="white" if v > .8 else S.INK)
axs.set_yticks([0]); axs.set_yticklabels(["NE-HDA 5-seed range"], fontsize=6.8); axs.set_xticks(range(len(fo)))
axs.set_xticklabels([str(f) for f in fo], fontsize=6.5); axs.tick_params(length=0, pad=2)
for s_ in axs.spines.values(): s_.set_visible(False)
axs.set_xlabel("record", fontsize=7, labelpad=1)
cax = fig.add_axes([.955, .235, .011, .615]); cb = plt.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6.5, length=1.5)
cb.outline.set_linewidth(.4); cb.set_label(r"$\Delta J$ (cell text: $100\,\Delta J$)", fontsize=7)
S.save(fig, "fig_heat_a")

# ============================================================== figure B
sens = pd.read_csv("results/sens.csv"); idr = [json.loads(l) for l in open("results/ident.jsonl")]
pn = M.names(True)
med_s = sens.groupby("p").dJ10.median()
order = sorted(pn, key=lambda p: -med_s[p])
fo2 = sorted(set(sens.file), key=lambda f: (sens[sens.file == f]["sub"].iloc[0], f))
Sm = np.full((len(order), len(fo2)), np.nan)
for i, p in enumerate(order):
    for j, f in enumerate(fo2):
        q = sens[(sens.p == p) & (sens.file == f)]
        if len(q): Sm[i, j] = max(q.dJ10.iloc[0], 1e-3)
Er = np.full_like(Sm, np.nan)
for r in idr:
    j = fo2.index(r["file"])
    for k, nm in enumerate(r["names"]):
        lo, hi = [(s[1], s[2]) for s in M.spec(r["ground"]) if s[0] == nm][0]
        Er[order.index(nm), j] = abs(r["theta_est"][k] - r["theta_true"][k]) / (hi - lo)
gv = pd.read_csv("results/gen_validation.csv")
stt = ["pow", "duration_cyc", "pulses", "dv_max", "u0_end", "log_peak"]
stl = ["point on wave", "duration", "pulse count", r"max $|\Delta v|$", r"final $u_0$", "log peak $i$"]
modes = ["copula", "independent", "real-vs-real"]
A6 = np.array([[gv[(gv.stat == s) & (gv["mode"] == m)].ks.mean() for m in modes] for s in stt])
E6 = np.array([[gv[(gv.stat == s) & (gv["mode"] == m)].ks.std() for m in modes] for s in stt])

fig = plt.figure(figsize=(S.COL2, 2.75))
a0 = fig.add_axes([.085, .17, .265, .67]); a1 = fig.add_axes([.475, .17, .265, .67]); a2 = fig.add_axes([.875, .17, .118, .67])
c0 = fig.add_axes([.355, .17, .009, .67]); c1 = fig.add_axes([.745, .17, .009, .67])
subs2 = [sens[sens.file == f]["sub"].iloc[0] for f in fo2]
cmS = S.SEQ.copy(); cmS.set_bad("white")
im0 = a0.imshow(np.ma.masked_invalid(Sm), cmap=cmS, norm=LogNorm(1e-3, 3), aspect="auto", interpolation="nearest")
im1 = a1.imshow(np.ma.masked_invalid(Er), cmap=cmS, vmin=0, vmax=.5, aspect="auto", interpolation="nearest")
for a, A in ((a0, Sm), (a1, Er)):
    a.set_yticks(range(len(order))); a.set_xticks(range(len(fo2))); a.set_xticklabels([str(f) for f in fo2], rotation=90, fontsize=6.3)
    a.tick_params(length=0, pad=1.5)
    for s_ in a.spines.values(): s_.set_visible(False)
    a.set_xticks(np.arange(-.5, len(fo2)), minor=True); a.set_yticks(np.arange(-.5, len(order)), minor=True)
    a.grid(which="minor", color="white", lw=.7); a.tick_params(which="minor", length=0)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if not np.isfinite(A[i, j]):
                a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", ec=S.GRID, hatch="////", lw=0))
    for k in range(1, len(fo2)):
        if subs2[k] != subs2[k - 1]: a.axvline(k - .5, color=S.INK, lw=.6)
    for s_ in sorted(set(subs2)):
        cols_s = [k for k, v in enumerate(subs2) if v == s_]
        a.text(np.mean(cols_s), -.8, f"s{s_}", ha="center", va="bottom", fontsize=6.8)
    a.set_xlabel("record", fontsize=7, labelpad=1)
a0.set_yticklabels([f"{PL[p]}  ({med_s[p]:.2f})" if med_s[p] >= .01 else f"{PL[p]}  (<0.01)" for p in order], fontsize=7)
med_e = np.nanmedian(Er, 1)
rec_ok = [(int(np.nansum(Er[i] <= .1)), int(np.isfinite(Er[i]).sum())) for i in range(len(order))]
a1.set_yticklabels([f"{PL[p]}  ({k}/{n})" for p, (k, n) in zip(order, rec_ok)], fontsize=7)
a0.set_title(r"(a) $\Delta J$ for a $\pm$10% move of one parameter", loc="left", pad=12)
a0.text(-.02, 1.005, "median:", transform=a0.transAxes, ha="right", va="bottom", fontsize=6.5, color=S.MUTED)
a1.set_title("(b) Blind recovery: |error| / range", loc="left", pad=12)
a1.text(-.02, 1.005, "within 10%:", transform=a1.transAxes, ha="right", va="bottom", fontsize=6.5, color=S.MUTED)
cb = plt.colorbar(im0, cax=c0); cb.ax.tick_params(labelsize=6.5, length=1.5); cb.outline.set_linewidth(.4)
cb = plt.colorbar(im1, cax=c1); cb.ax.tick_params(labelsize=6.5, length=1.5); cb.outline.set_linewidth(.4)
a2.imshow(A6, cmap=cmS, vmin=0, vmax=.8, aspect="auto")
for i in range(A6.shape[0]):
    for j in range(A6.shape[1]):
        v = A6[i, j]; r_, g_, b_, _ = cmS(v / .8); lum = .2126 * r_ + .7152 * g_ + .0722 * b_
        a2.text(j, i - .12, f"{v:.2f}", ha="center", va="center", fontsize=6.4, color="white" if lum < .5 else S.INK)
        a2.text(j, i + .25, f"±{E6[i, j]:.2f}", ha="center", va="center", fontsize=5.2, color="white" if lum < .5 else S.MUTED)
a2.set_yticks(range(len(stl))); a2.set_yticklabels(stl, fontsize=6.8); a2.set_xticks(range(3))
a2.set_xticklabels(["copula", "indep.", "real\nhalves"], fontsize=6.5); a2.tick_params(length=0, pad=1.5)
for s_ in a2.spines.values(): s_.set_visible(False)
a2.set_xticks(np.arange(-.5, 3), minor=True); a2.set_yticks(np.arange(-.5, len(stl)), minor=True)
a2.grid(which="minor", color="white", lw=.8); a2.tick_params(which="minor", length=0)
a2.set_title("(c) Generator: KS", loc="left", pad=12)
S.save(fig, "fig_heat_b")
print("ok")
