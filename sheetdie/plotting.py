"""Figure style shared by all notebooks: boxed axes, inward ticks, constrained layout,
and a 14-stop diverging palette adapted from Josey et al., Nature 636, 635-639 (2024).
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

# 14-stop diverging RGB palette adapted from Josey, S. A. et al., Nature 636, 635-639 (2024),
# https://doi.org/10.1038/s41586-024-08368-y (cool plum -> indigo -> blue -> neutral -> peach -> crimson).
JOSEY_RGB = (
    (128, 46, 128),   # 0  plum
    (89, 51, 115),    # 1  deep violet
    (77, 51, 153),    # 2  indigo
    (77, 102, 179),   # 3  cobalt blue
    (77, 153, 191),   # 4  cerulean
    (153, 204, 230),  # 5  sky blue
    (224, 236, 243),  # 6  pale ice
    (251, 229, 216),  # 7  pale peach
    (251, 204, 180),  # 8  soft apricot
    (245, 170, 137),  # 9  salmon peach
    (228, 128, 102),  # 10 warm coral
    (208, 85, 72),    # 11 vermilion
    (184, 37, 49),    # 12 crimson
    (153, 26, 38),    # 13 deep carmine
)

JOSEY_COLORS = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in JOSEY_RGB)

JOSEY_CMAP = LinearSegmentedColormap.from_list(
    "josey2024",
    [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in JOSEY_RGB],
    N=256,
)
if "josey2024" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP, name="josey2024")

COLORS = {
    "plum":      JOSEY_COLORS[0],
    "violet":    JOSEY_COLORS[1],
    "indigo":    JOSEY_COLORS[2],
    "cobalt":    JOSEY_COLORS[3],
    "cerulean":  JOSEY_COLORS[4],
    "sky":       JOSEY_COLORS[5],
    "ice":       JOSEY_COLORS[6],
    "peach":     JOSEY_COLORS[7],
    "apricot":   JOSEY_COLORS[8],
    "salmon":    JOSEY_COLORS[9],
    "coral":     JOSEY_COLORS[10],
    "vermilion": JOSEY_COLORS[11],
    "crimson":   JOSEY_COLORS[12],
    "carmine":   JOSEY_COLORS[13],
}

_ORDERED = {
    1: (COLORS["cobalt"],),
    2: (COLORS["cobalt"], COLORS["crimson"]),
    3: (COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]),
    4: (COLORS["indigo"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    5: (COLORS["plum"], COLORS["cobalt"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
}

__all__ = [
    "JOSEY_RGB",
    "JOSEY_COLORS",
    "JOSEY_CMAP",
    "COLORS",
    "palette",
    "use_style",
    "panel_label",
    "figure",
]


def palette(n: int) -> list[str]:
    """Return n high-contrast hex colors ordered cool-to-warm along the Josey 2024 colormap."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if n in _ORDERED:
        return list(_ORDERED[n])
    n_cool = n // 2
    n_warm = n - n_cool
    ts = np.concatenate([np.linspace(0.0, 0.35, n_cool), np.linspace(0.74, 1.0, n_warm)])
    return [mpl.colors.to_hex(JOSEY_CMAP(float(t))) for t in ts]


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
