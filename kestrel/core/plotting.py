"""MATLAB-style plotting.

White background, grid on, boxed axes with ticks on all four sides pointing in,
MATLAB's default line colour order and the parula colormap.  Every figure is
saved under ``outputs/plots/<module>/`` as PNG (and optionally PDF).
"""

from __future__ import annotations

import logging
import re
import time
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import paths  # noqa: E402

log = logging.getLogger(__name__)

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


_MATH = re.compile(r"\$[^$]*\$")


def stray_underscores(fig) -> list[str]:
    """Visible texts of a figure that show a raw underscore, i.e. one outside a $...$ mathtext span.

    Plot text is for people: a symbol is typeset as mathtext ("$V_{mp}$"), a part is named by its
    maker and model, and a word is spelled out.  A raw "m_auw" or "tm_mn3508_kv580" is a code name
    that leaked onto the figure."""
    bad = []
    for t in fig.findobj(match=lambda a: hasattr(a, "get_text") and hasattr(a, "get_visible")):
        s = t.get_text()
        if isinstance(s, str) and s and t.get_visible() and "_" in _MATH.sub("", s):
            bad.append(s)
    return sorted(set(bad))


@lru_cache(maxsize=None)
def _part_names(directory: str) -> dict[str, str]:
    from .io import CATALOG_FILES, load_catalog  # local import: io imports pandas

    names = {}
    for cat in CATALOG_FILES:
        try:
            df = load_catalog(cat, Path(directory))
        except (FileNotFoundError, ValueError):
            continue
        maker = "manufacturer" if "manufacturer" in df.columns else "supplier" if "supplier" in df.columns else None
        for _, r in df.iterrows():
            parts = [str(r[c]).strip() for c in (maker, "model") if c and c in df.columns and str(r[c]) != "nan"]
            if parts:
                names[str(r["id"])] = " ".join(parts)
    return names


_ACRONYMS = {"esc", "pcb", "pdb", "fc", "bec", "cg", "auw", "cfd", "fea"}


def words(key: str) -> str:
    """A state or table key spelled out for a plot label: "arm_blade" -> "arm blade",
    "plate_base_plate" -> "base plate" (a leading group word that comes back later is dropped)."""
    w = [x for x in str(key).split("_") if x]
    if len(w) > 1 and w[0] in w[1:]:
        w = w[1:]
    return " ".join(x.upper() if x in _ACRONYMS else x for x in w)


def part_name(part_id: str, catalog_dir: Path | None = None) -> str:
    """Display name of a catalog part ("T-Motor MN3508 KV580") for plot text; the id itself
    (tm_mn3508_kv580) stays in design_state.json and the reports' data tables."""
    names = _part_names(str(catalog_dir or paths.CATALOG))
    return names.get(str(part_id), str(part_id).replace("_", " "))


def _data_boxes(ax, renderer) -> list:
    """Display-space points of the plotted lines (densified so a segment that crosses a box is caught)
    and the extents of bars / filled areas in one axes."""
    pts, boxes = [], []
    for ln in ax.get_lines():
        if not ln.get_visible():
            continue
        xy = np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if len(xy) < 1:
            continue
        d = ln.get_transform().transform(xy)
        if len(d) > 1:  # 8 samples per segment
            t = np.linspace(0, 1, 8, endpoint=False)[None, :, None]
            d = (d[:-1, None, :] + t * (d[1:, None, :] - d[:-1, None, :])).reshape(-1, 2)
        pts.append(d)
    for patch in ax.patches:
        if patch.get_visible() and patch.get_alpha() != 0:
            boxes.append(patch.get_window_extent(renderer))
    for coll in ax.collections:
        if coll.get_visible():
            off = coll.get_offsets()
            if len(off):
                pts.append(coll.get_offset_transform().transform(off))
    return [np.vstack(pts) if pts else np.empty((0, 2)), boxes]


def _covered(ax, renderer) -> int:
    """How many data points or bars the axes legend sits on (axis-spanning lines such as axhline count
    only where they pass under the box, which is unavoidable for a full-width line and so ignored)."""
    leg = ax.get_legend()
    if leg is None or not leg.get_visible():
        return 0
    bb = leg.get_window_extent(renderer)
    pts, boxes = _data_boxes(ax, renderer)
    ax_bb = ax.get_window_extent(renderer)
    span = [ln for ln in ax.get_lines() if len(ln.get_xdata()) == 2 and (
        np.allclose(ln.get_xdata(), [0, 1]) or np.allclose(ln.get_ydata(), [0, 1]))]
    n = 0
    if len(pts):
        inside = (pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)
        n += int(inside.sum())
    for b in boxes:
        if b.width >= ax_bb.width * 0.98 or b.height >= ax_bb.height * 0.98:
            continue  # axvspan / axhspan bands
        if b.overlaps(bb):
            n += 1
    if span:  # axhline / axvline points were counted above; take them back out
        for ln in span:
            d = ln.get_transform().transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
            t = np.linspace(0, 1, 8, endpoint=False)[:, None]
            d = d[0] + t * (d[1] - d[0])
            n -= int(((d[:, 0] > bb.x0) & (d[:, 0] < bb.x1) & (d[:, 1] > bb.y0) & (d[:, 1] < bb.y1)).sum())
    return max(n, 0)


def unclutter_legends(fig) -> list[str]:
    """Move every axes legend that covers plotted data: first to matplotlib's 'best' spot, and when that
    still covers data, outside the axes on the right.  Returns what was moved, for the log."""
    moved = []
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None or _covered(ax, r) == 0:
            continue
        handles, labels = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
        fs = leg.get_texts()[0].get_fontsize() if leg.get_texts() else None
        ncol = getattr(leg, "_ncols", 1)
        ax.legend(handles, labels, loc="best", fontsize=fs, ncol=ncol)
        fig.canvas.draw()
        if _covered(ax, r) == 0:
            moved.append(f"{ax.get_title() or ax.get_ylabel()}: legend to 'best'")
            continue
        leg = ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, fontsize=fs,
                        ncol=1)
        fig.canvas.draw()
        # widen the figure by the legend so the axes keep their size (and a centred title stays on the sheet)
        w_in, h_in = fig.get_size_inches()
        fig.set_size_inches(w_in + leg.get_window_extent(r).width / fig.dpi + 0.1, h_in)
        fig.canvas.draw()
        moved.append(f"{ax.get_title() or ax.get_ylabel()}: legend outside right")
    return moved


def save(fig, name: str, module: str, pdf: bool = False) -> Path:
    """Save a figure as outputs/plots/<module>/<name>.png and close it.  Legends that cover data are
    moved first, and plot text with a raw underscore is logged."""
    for m in unclutter_legends(fig):
        log.info("%s/%s: %s", module, name, m)
    for s in stray_underscores(fig):
        log.warning("%s/%s: raw underscore in plot text %r (use mathtext or plain words)", module, name, s)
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
