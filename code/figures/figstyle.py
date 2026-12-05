"""Common style for the figures of the manuscript.

Every figure script imports this module. It fixes the paths, the font (TeX Gyre Pagella, the OpenType
version of the Palatino used by the MDPI class through mathpazo; GUST font licence, files in fonts/),
the colour-blind-safe palette (three categorical slots checked all-pairs with a palette validator:
worst colour-vision-deficiency Delta E 12.6, normal-vision Delta E 23.0; orange and aqua have contrast
below 3:1 against white, so every series also carries its own marker or line style and a label),
and the output routine (vector PDF + PNG at 300 dpi in manuscript/figures/).
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript", "figures")
sys.path.insert(0, CODE)

for f in ("texgyrepagella-regular.otf", "texgyrepagella-italic.otf", "texgyrepagella-bold.otf"):
    font_manager.fontManager.addfont(os.path.join(HERE, "fonts", f))

# text width of the MDPI article class: 394.35 pt = 5.457 in (measured with \the\textwidth)
TEXTWIDTH = 5.45

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GRAY, LIGHT, FAINT = "#191919", "#666666", "#b5b5b5", "#e6e6e6"
DARKBLUE, DARKORANGE = "#1757ac", "#b8501a"

plt.rcParams.update({
    "font.family": "TeX Gyre Pagella",
    "mathtext.fontset": "custom",
    "mathtext.rm": "TeX Gyre Pagella",
    "mathtext.it": "TeX Gyre Pagella:italic",
    "mathtext.bf": "TeX Gyre Pagella:bold",
    "mathtext.cal": "TeX Gyre Pagella:italic",
    "mathtext.sf": "TeX Gyre Pagella",
    "mathtext.tt": "DejaVu Sans Mono",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": INK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "text.color": INK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=FAINT, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def logx(ax, ticks):
    """Log x axis with plain-number major ticks at the given positions and no minor labels."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)


def load(name):
    """Rows of a results/*.jsonl file."""
    import json
    with open(os.path.join(RES, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".{pdf,png}"))
