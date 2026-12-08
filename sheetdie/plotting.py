"""Figure style shared by all notebooks: boxed axes, inward ticks, constrained layout."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt


def use_style():
    """Set the book's figure style: boxed axes, inward ticks, constrained layout."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "figure.constrained_layout.use": True,
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.linewidth": 1.0,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "mathtext.fontset": "dejavusans",
    })


def panel_label(ax, text, x=0.03, y=0.95, **kw):
    """Put '(a)', '(b)' inside the axes at a corner chosen by the caller."""
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top", fontweight="bold", **kw)


def figure(nrows=1, ncols=1, width=6.6, height=2.8, **kw):
    """Figure and axes in the book's size; refuses more than two panels in a row."""
    if ncols > 2:
        raise ValueError("never more than two panels in a row")
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)
