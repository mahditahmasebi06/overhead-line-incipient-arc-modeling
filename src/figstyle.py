"""Shared figure style for the TPWRD manuscript.

One visual system for every figure:
  * Times-like serif text (STIX) to match IEEEtran; 8 pt labels, >= 6.5 pt annotations at print size.
  * Neutral ink for measured data, ONE accent (blue) for the model, vermillion only for event markers.
  * Phase colours from the Okabe-Ito colour-blind-safe set.
  * Sequential map (light grey -> navy) for errors, diverging map (blue <- white -> vermillion) for signed changes.
Figures are written at final print width (3.5 in single column, 7.16 in double column) as vector PDF.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

COL1, COL2 = 3.5, 7.16                     # IEEE column widths (in)
INK = "#1a1a1a"                            # measured data, text
MODEL = "#0b5fa5"                          # the single accent: model output
MARK = "#d55e00"                           # event markers (triggers, onsets of interest)
GRID = "#d9d9d9"
SHADE = "#ececec"                          # evaluated cycles
MUTED = "#6b6b6b"
PHASE = {"a": "#e69f00", "b": "#009e73", "c": "#56b4e9"}   # Okabe-Ito orange / green / sky blue

SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f7f7", "#c6d7ea", "#6b9ac4", "#2b5d91", "#0b2545"])
DIV = LinearSegmentedColormap.from_list("div", ["#0b5fa5", "#9cc3e4", "#ffffff", "#f4b183", "#b5420a"])


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": .5, "lines.linewidth": .8, "xtick.major.width": .5,
        "ytick.major.width": .5, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.titlepad": 3, "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": .2,
        "pdf.fonttype": 42, "savefig.dpi": 300, "axes.titlelocation": "left",
    })


FIGDIR = os.environ.get("FIGDIR", "figs")


def save(fig, name, **kw):
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(f"{FIGDIR}/{name}.pdf", **kw)
    fig.savefig(f"{FIGDIR}/{name}.png", dpi=200, **kw)


def heat(ax, A, rows, cols, cmap=SEQ, vmin=0, vmax=1, fmt="{:.2f}", fsz=6.5, xrot=0, na="n/a", cbar=True,
         cbar_label="", hatch_nan=True):
    """Annotated heat map with readable cell text, hatched NaN cells and thin white cell borders."""
    Am = np.ma.masked_invalid(A)
    cm = cmap.copy() if hasattr(cmap, "copy") else plt.get_cmap(cmap).copy()
    cm.set_bad("white")
    im = ax.imshow(Am, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=xrot, ha="right" if xrot and xrot < 90 else "center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=.8); ax.tick_params(which="minor", length=0)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]
            if np.isfinite(v):
                r, g, b, _ = cm((v - vmin) / (vmax - vmin + 1e-12))
                lum = .2126 * r + .7152 * g + .0722 * b
                txt = fmt.format(v).replace("-0.0", "0.0") if fmt.endswith(".1f}") else fmt.format(v)
                if fmt == "{:.2f}" and 0 < abs(v) < .095: txt = f"{v:.3f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=fsz, color="white" if lum < .5 else INK)
            elif na:
                if hatch_nan:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", ec=GRID, hatch="////", lw=0))
                ax.text(j, i, na, ha="center", va="center", fontsize=fsz - .5, color=MUTED)
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=.05, pad=.02, aspect=18)
        cb.ax.tick_params(labelsize=6.5, length=1.5, width=.4); cb.outline.set_linewidth(.4)
        if cbar_label: cb.set_label(cbar_label, fontsize=7)
        return im, cb
    return im, None


def panel(ax, letter, title="", x=0.0, y=1.0, **kw):
    """Panel label '(a) title' at the top-left of an axes."""
    ax.set_title(f"({letter}) {title}" if title else f"({letter})", loc="left", **kw)
