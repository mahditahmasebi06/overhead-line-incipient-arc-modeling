"""Formation of incipient faults: cable cut-away, cross-section at an insulation defect, stages of the evolution,
and the overhead-line counterpart seen by a line-mounted recorder (schematic, not to scale)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, figstyle as S
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, Circle, Wedge, Polygon, FancyArrowPatch, FancyBboxPatch
S.setup()
CU, CUD, SC, XL, XLE, SH, TP = "#d9924a", "#a8662a", "#2e2e2e", "#f3ead2", "#c9bc95", "#4a4a4a", "#c27a3a"
CARB, ARC, ARCG = "#3b2a1e", "#ffb000", "#ffe9a8"
rng = np.random.default_rng(3)
fig = plt.figure(figsize=(S.COL2, 3.45))
axA = fig.add_axes([.005, .52, .40, .44]); axB = fig.add_axes([.40, .50, .20, .48]); axD = fig.add_axes([.61, .50, .385, .48])
axC = fig.add_axes([.005, .02, .99, .42])
for a in (axA, axB, axC, axD): a.set_axis_off()


def label(ax, xy, xyt, txt, ha="left", fs=6.6):
    ax.annotate(txt, xy=xy, xytext=xyt, fontsize=fs, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", lw=.45, color="#555555", shrinkA=0, shrinkB=0))


def spark(ax, p0, p1, n=7, amp=.06, lw=1.3, z=6):
    p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0; nn = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
    s = np.linspace(0, 1, n + 1); off = np.r_[0, rng.uniform(-1, 1, n - 1) * amp, 0]
    pts = p0[None] + s[:, None] * d[None] + off[:, None] * nn[None]
    ax.plot(pts[:, 0], pts[:, 1], color=ARCG, lw=lw * 3.2, solid_capstyle="round", zorder=z, alpha=.9)
    ax.plot(pts[:, 0], pts[:, 1], color=ARC, lw=lw, solid_capstyle="round", zorder=z + 1)


def tree(ax, p0, direction, length, depth, z=4, lw=.55, color="#6b5a46", clip=None):
    """Branching electrical tree (deterministic)."""
    if depth == 0 or length < .02: return
    ang = np.arctan2(direction[1], direction[0])
    p1 = (p0[0] + length * np.cos(ang), p0[1] + length * np.sin(ang))
    ln, = ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, zorder=z, solid_capstyle="round")
    if clip is not None: ln.set_clip_path(clip)
    for da in (rng.uniform(.25, .6), -rng.uniform(.25, .6)):
        tree(ax, p1, (np.cos(ang + da), np.sin(ang + da)), length * rng.uniform(.55, .75), depth - 1, z, lw * .8, color, clip)


# ------------------------------------------------------------------ (a) cable cut-away
L = [("conductor", 0.2, .50, CU), ("conductor screen", 1.15, .58, SC), ("XLPE insulation", 1.75, 1.10, XL),
     ("insulation screen", 4.0, 1.17, SC), ("copper-tape screen", 4.75, 1.26, TP), ("outer sheath", 5.6, 1.42, SH)]
yc = 2.0; xe = 9.6
for k, (name, x0, r, col) in enumerate(L):
    axA.add_patch(Rectangle((x0, yc - r), xe - x0, 2 * r, fc=col, ec="none", zorder=k))
    axA.add_patch(Ellipse((x0, yc), .32 * r / 1.42 + .08, 2 * r, fc=col, ec="#00000055", lw=.4, zorder=k + .5))
    if k > 0:
        ri, ci = L[k - 1][2], L[k - 1][3]
        axA.add_patch(Ellipse((x0, yc), (.32 * ri / 1.42 + .08) * .95, 2 * ri, fc=ci, ec="#00000040", lw=.3, zorder=k + .6))
for yy in np.linspace(yc - .42, yc + .42, 7):                      # strands of the conductor
    axA.plot([0.2, 1.15], [yy, yy], color=CUD, lw=.35, zorder=.4)
for xx in np.arange(4.85, 5.6, .14):                                   # copper tape helix
    axA.plot([xx, xx + .12], [yc - 1.26, yc + 1.26], color="#8f5420", lw=.45, zorder=4.3)
axA.add_patch(Rectangle((1.75, yc + .35), 2.25, .18, fc="white", alpha=.35, ec="none", zorder=2.6))   # highlight
axA.add_patch(Rectangle((5.6, yc + .9), 4.0, .14, fc="white", alpha=.12, ec="none", zorder=5.6))
# defect site on the insulation surface and magnifier toward (b)
axA.add_patch(Circle((3.25, yc + .55), .38, fc="none", ec=S.MODEL, lw=.9, zorder=8))
spark(axA, (3.12, yc + .7), (3.38, yc + .38), n=4, amp=.05, lw=.9, z=8)
axA.annotate("", xy=(10.55, 2.9), xytext=(3.6, yc + .75), arrowprops=dict(arrowstyle="-|>", lw=.7, color=S.MODEL, mutation_scale=7,
                                                                         connectionstyle="arc3,rad=-.25"), zorder=9)
LX = [(0.75, -.35), (1.3, -.95), (3.2, -.35), (4.3, -.95), (6.3, -.35), (7.9, -.95)]
for k, (name, x0, r, col) in enumerate(L):
    xx = (x0 + (L[k + 1][1] if k + 1 < len(L) else xe)) / 2
    if k == len(L) - 1: xx = 7.6
    label(axA, (xx, yc - r + .05), LX[k], name, ha="center")
axA.set_xlim(-.1, 10.6); axA.set_ylim(-1.15, 4.0); axA.set_aspect("equal")
axA.text(-.05, 3.85, "(a) medium-voltage XLPE cable", fontsize=7.6, weight="bold", ha="left", va="top")

# ------------------------------------------------------------------ (b) cross-section at the defect
R = [(2.55, SH), (2.32, TP), (2.17, SC), (2.06, XL), (1.0, SC), (.9, CU)]
for r, c in R: axB.add_patch(Circle((0, 0), r, fc=c, ec="#00000055", lw=.35))
for k in range(16):                                                    # copper-tape wires
    a = 2 * np.pi * k / 16; axB.add_patch(Circle((2.245 * np.cos(a), 2.245 * np.sin(a)), .05, fc="#8f5420", ec="none"))
for (x, y) in [(0, 0)] + [(.5 * np.cos(a), .5 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]:   # strands
    axB.add_patch(Circle((x, y), .24, fc=CU, ec=CUD, lw=.4))
th = np.deg2rad(62); ux, uy = np.cos(th), np.sin(th)
p_def = (2.02 * ux, 2.02 * uy)
axB.add_patch(Ellipse(p_def, .32, .16, angle=np.rad2deg(th) + 90, fc="white", ec="#555555", lw=.4, zorder=5))
tree(axB, (1.95 * ux, 1.95 * uy), (-ux + .15, -uy - .1), .35, 4, z=4)
tree(axB, (1.95 * ux, 1.95 * uy), (-ux - .2, -uy + .15), .3, 4, z=4)
tip = (1.38 * ux, 1.38 * uy)
axB.plot([1.97 * ux, tip[0]], [1.97 * uy, tip[1]], color=CARB, lw=2.4, solid_capstyle="round", zorder=5)
spark(axB, tip, (1.02 * ux, 1.02 * uy), n=5, amp=.07, lw=1.2, z=7)
axB.set_xlim(-2.7, 2.7); axB.set_ylim(-4.6, 3.35); axB.set_aspect("equal")
axB.add_patch(Circle((0, 0), 2.62, fc="none", ec=S.MODEL, lw=.9))
axB.text(-2.9, 3.33, "(b) cross-section at the defect", fontsize=7.6, weight="bold", ha="left", va="top")
for n, (pt, off) in enumerate([(p_def, (.42, .2)), ((1.68 * ux, 1.68 * uy), (.5, -.1)), ((1.15 * ux, 1.15 * uy), (.55, -.25))]):
    q = (pt[0] + off[0], pt[1] + off[1])
    axB.plot([pt[0], q[0]], [pt[1], q[1]], color="#222222", lw=.4, zorder=9)
    axB.add_patch(Circle(q, .2, fc="white", ec="#222222", lw=.5, zorder=10))
    axB.text(q[0], q[1], str(n + 1), fontsize=5.6, ha="center", va="center", zorder=11)
for n, t in enumerate(["defect at the screen (void, moisture)", "tree and carbonized channel", "arc across the residual insulation"]):
    axB.text(-2.6, -3.05 - .55 * n, f"{n + 1}  {t}", fontsize=6.4, ha="left", va="center")

# ------------------------------------------------------------------ (d) overhead line and recorder
axD.set_xlim(0, 10); axD.set_ylim(0, 7.2)
yl = 4.75; ya = 4.05                                                    # conductor and cross-arm heights
axD.plot([0, 10], [.4, .4], color="#7a6a52", lw=1.2)                    # ground
for xs in np.arange(.2, 10, .4): axD.plot([xs, xs - .2], [.4, .2], color="#7a6a52", lw=.4)
for xp in (1.3, 6.3):
    axD.add_patch(Rectangle((xp - .12, .4), .24, ya + .25 - .4, fc="#8a8a8a", ec="none", zorder=1))   # pole
    axD.add_patch(Rectangle((xp - 1.0, ya), 2.0, .16, fc="#6b6b6b", ec="none", zorder=2))           # cross-arm
    for k, yy in enumerate([ya + .26, ya + .40, ya + .54]):                                    # pin insulator
        axD.add_patch(Ellipse((xp + .7, yy), .46 - .08 * k, .12, fc="#b9c4cc", ec="#7d8890", lw=.4, zorder=3))
    axD.add_patch(Rectangle((xp + .66, ya + .16), .08, yl - ya - .2, fc="#9aa5ad", ec="none", zorder=2))
axD.plot([0, 10], [yl, yl], color="#202020", lw=1.2, zorder=4)                             # phase conductor
# insulator flashover on the right pole
axD.plot([6.85, 7.06, 6.93], [ya + .58, ya + .42, ya + .28], color="#333333", lw=.6, zorder=5)
spark(axD, (7.2, yl - .02), (7.25, ya + .17), n=4, amp=.07, lw=1.0, z=6)
label(axD, (7.12, ya + .35), (6.05, 3.2), "flashover across\na degraded insulator", ha="right", fs=6.4)
# tree contact
br = np.array([[9.5, .4], [9.4, 1.8], [9.2, 3.0], [8.95, 4.0], [8.75, yl - .05]])
axD.plot(br[:, 0], br[:, 1], color="#5c4632", lw=1.8, solid_capstyle="round")
axD.plot([9.2, 9.65], [3.0, 3.6], color="#5c4632", lw=1.0); axD.plot([8.95, 8.55], [4.0, 4.3], color="#5c4632", lw=.8)
for (x, y) in [(8.5, 4.35), (9.7, 3.65), (9.55, 2.1), (9.0, 2.9)]:
    axD.add_patch(Ellipse((x, y), .5, .28, angle=30, fc="#6c9a4b", ec="none", alpha=.85))
spark(axD, (8.75, yl - .05), (8.75, yl - .35), n=3, amp=.05, lw=.9, z=6)
axD.text(9.0, 1.2, "tree\ncontact", fontsize=6.4, ha="right", va="center")
# recorder on the left pole
axD.add_patch(Ellipse((2.45, yl), .2, .55, fc="none", ec=S.MODEL, lw=1.1, zorder=6))           # Rogowski coil
axD.add_patch(Rectangle((1.55, 2.25), .75, .8, fc="white", ec=S.MODEL, lw=.8, zorder=5))
axD.text(1.925, 2.65, "rec.", fontsize=6, ha="center", va="center", color=S.MODEL)
axD.plot([2.45, 2.45, 2.3], [yl - .28, 2.65, 2.65], color=S.MODEL, lw=.5)
axD.text(.1, 1.45, "line-mounted recorder (Rogowski\ncoil, capacitive divider)", fontsize=6.4, ha="left", va="center", color=S.MODEL)
axD.annotate("", xy=(7.2, yl + .7), xytext=(2.45, yl + .7), arrowprops=dict(arrowstyle="<->", lw=.6, color="#444444", mutation_scale=6))
axD.text(4.8, yl + .85, r"line between recorder and fault, $(1-\beta)Z$", fontsize=6.4, ha="center", va="bottom")
axD.text(.0, 6.6, "arc-suppression-coil grounded 10-kV network", fontsize=6.4, ha="left", va="top", color="#555555")
axD.text(.0, 7.15, "(c) overhead line (dataset of this paper)", fontsize=7.6, weight="bold", ha="left", va="top")

# ------------------------------------------------------------------ (c) evolution stages
axC.set_xlim(0, 100); axC.set_ylim(0, 30)
axC.text(.3, 29.6, "(d) evolution of a cable insulation defect into a permanent fault", fontsize=7.6, weight="bold", ha="left", va="top")
X0 = [1, 26, 51, 76]; W, Hh = 22, 14; y0 = 10.5
TT = ["defect and partial discharges", "treeing and carbonization", "incipient fault: arc across the\nresidual insulation, self-clearing",
      "permanent fault: channel bridges\nconductor and screen"]
for k, x0 in enumerate(X0):
    axC.add_patch(Rectangle((x0, y0 + Hh), W, 1.6, fc=SC, ec="none"))            # insulation screen
    axC.add_patch(Rectangle((x0, y0), W, Hh, fc=XL, ec="none"))                  # insulation
    axC.add_patch(Rectangle((x0, y0 - 2.6), W, 2.6, fc=CU, ec="none"))           # conductor (with screen)
    axC.add_patch(Rectangle((x0, y0 - .5), W, .5, fc=SC, ec="none"))
    xd = x0 + W / 2
    axC.add_patch(Ellipse((xd, y0 + Hh - .9), 2.6, 1.6, fc="white", ec="#555555", lw=.4, zorder=4))
    if k == 0:
        for dx in (-1.6, 0, 1.4): spark(axC, (xd + dx * .3, y0 + Hh - 1.6), (xd + dx, y0 + Hh - 3.6), n=3, amp=.25, lw=.6, z=5)
    if k >= 1:
        rng = np.random.default_rng(10 + k)
        depth = [0, .55, .8, 1.0][k]
        clipbox = Rectangle((x0, y0), W, Hh, transform=axC.transData)
        for dx in (-.6, .6):
            tree(axC, (xd, y0 + Hh - 1.4), (dx, -1), 3.0 + .8 * k, 5, z=3, lw=.5, clip=clipbox)
        axC.plot([xd, xd + .4], [y0 + Hh - 1.2, y0 + Hh - 1.2 - depth * (Hh - .9)], color=CARB, lw=[0, 1.6, 2.6, 3.4][k], solid_capstyle="round", zorder=4)
        if k == 1:
            for j in range(9): axC.add_patch(Circle((xd + rng.uniform(-2.5, 2.5), y0 + rng.uniform(5, 11)), .25, fc=CARB, ec="none", zorder=4))
        if k == 2:
            spark(axC, (xd + .35, y0 + Hh - 1.2 - .8 * (Hh - .9)), (xd + .45, y0 - .3), n=4, amp=.6, lw=1.4, z=6)
        if k == 3:
            spark(axC, (xd + .4, y0 + Hh - 1.2), (xd + .4, y0 - .3), n=7, amp=.5, lw=1.6, z=6)
    axC.text(xd, y0 - 4.2, TT[k], fontsize=6.6, ha="center", va="top")
    if k < 3:
        axC.add_patch(FancyArrowPatch((x0 + W + .6, y0 + Hh / 2), (X0[k + 1] - .6, y0 + Hh / 2), arrowstyle="-|>", mutation_scale=8, lw=.8, color="#444444"))
axC.text(X0[0] - .4, y0 + Hh + .8, "screen", fontsize=6, ha="right", va="center", color="#444444")
axC.text(X0[0] - .4, y0 + Hh / 2, "XLPE", fontsize=6, ha="right", va="center", color="#444444")
axC.text(X0[0] - .4, y0 - 1.3, "conductor", fontsize=6, ha="right", va="center", color="#444444")
axC.text(X0[2] + W / 2, y0 + Hh + 3.6, "recurs, at decreasing intervals, until the insulation fails", fontsize=6.4, ha="center", va="bottom", style="italic", color="#444444")
axC.set_xlim(-6, 100)
S.save(fig, "fig_mech")
