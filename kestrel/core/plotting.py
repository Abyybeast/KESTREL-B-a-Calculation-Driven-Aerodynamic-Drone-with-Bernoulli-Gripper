"""MATLAB-style plotting.

White background, grid on, boxed axes with ticks on all four sides pointing in,
MATLAB's default line colour order and the parula colormap.  Every figure is
saved under ``outputs/plots/<module>/`` as PNG (and optionally PDF).
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import paths  # noqa: E402

# MATLAB R2014b+ default colour order
MATLAB_COLORS = [
    "#0072BD",  # blue
    "#D95319",  # orange
    "#EDB120",  # yellow
    "#7E2F8E",  # purple
    "#77AC30",  # green
    "#4DBEEE",  # light blue
    "#A2142F",  # dark red
]

# parula, sampled at 10 points (close approximation of MATLAB's map)
_PARULA_ANCHORS = [
    (0.2422, 0.1504, 0.6603),
    (0.2803, 0.2782, 0.9221),
    (0.2440, 0.4358, 0.9988),
    (0.1540, 0.5902, 0.9218),
    (0.0297, 0.7082, 0.8163),
    (0.1938, 0.7758, 0.6251),
    (0.5044, 0.7993, 0.3480),
    (0.8634, 0.7406, 0.1596),
    (0.9892, 0.8136, 0.1885),
    (0.9769, 0.9839, 0.0805),
]
PARULA = LinearSegmentedColormap.from_list("parula", _PARULA_ANCHORS, N=256)
try:  # register once
    matplotlib.colormaps.register(PARULA)
except ValueError:
    pass

MATLAB_RC = {
    "figure.facecolor": "white",
    "figure.edgecolor": "white",
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#262626",
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "axes.grid.which": "major",
    "axes.axisbelow": True,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": "#262626",
    "axes.prop_cycle": matplotlib.cycler(color=MATLAB_COLORS),
    "axes.spines.top": True,
    "axes.spines.right": True,
    "grid.color": "#262626",
    "grid.alpha": 0.15,
    "grid.linestyle": "-",
    "grid.linewidth": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.minor.visible": False,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "legend.frameon": True,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "#262626",
    "legend.fancybox": False,
    "legend.fontsize": 9,
    "image.cmap": "parula",
    "mathtext.fontset": "dejavusans",
}


def matlab_style() -> None:
    """Apply MATLAB look to all following figures."""
    plt.rcParams.update(MATLAB_RC)


matlab_style()


def figure(nrows: int = 1, ncols: int = 1, size=(6.4, 4.2), **kw):
    """Create a MATLAB-style figure; returns (fig, ax or axes)."""
    matlab_style()
    fig, ax = plt.subplots(nrows, ncols, figsize=size, constrained_layout=True, **kw)
    return fig, ax


def _savefig(fig, path: Path, tries: int = 6, wait_s: float = 0.5) -> None:
    """fig.savefig, tried again while the file is locked: on Windows a virus scanner or the search
    indexer can hold a freshly written PNG for a moment, and opening it then fails with EINVAL / EACCES."""
    for k in range(tries):
        try:
            fig.savefig(path)
            return
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(wait_s * (k + 1))


def save(fig, name: str, module: str, pdf: bool = False) -> Path:
    """Save a figure as outputs/plots/<module>/<name>.png and close it."""
    out = paths.PLOTS / module
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{name}.png"
    _savefig(fig, png)
    if pdf:
        _savefig(fig, out / f"{name}.pdf")
    plt.close(fig)
    return png


def color(i: int) -> str:
    return MATLAB_COLORS[i % len(MATLAB_COLORS)]
