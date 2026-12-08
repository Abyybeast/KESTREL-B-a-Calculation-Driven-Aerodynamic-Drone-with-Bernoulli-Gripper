"""Plot a delivered drawing DXF to PDF and PNG at 1:1 on its sheet.

Used when the live AutoCAD session cannot plot (COM page-setup errors): the
plot is made from the delivered ``drawing.dxf`` itself, so the PDF shows exactly
the file that was measured. The sheet frame is drawn in model space from the
origin, so the plot window is the sheet: (0, 0) to (width, height) in mm.

    python scripts/drawings/plot_sheet.py outputs/drawings/base_top_plate --sheet A3

Needs ``ezdxf`` (not a pipeline dependency): ``pip install ezdxf``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ISO 216 sheet sizes, landscape, mm.
SHEETS = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "A2": (594.0, 420.0)}
MM_PER_INCH = 25.4


def plot(folder: Path, sheet: str, dpi: int) -> dict:
    import ezdxf
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import (BackgroundPolicy, ColorPolicy,
                                             Configuration, LineweightPolicy)
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

    dxf = folder / "drawing.dxf"
    doc = ezdxf.readfile(dxf)
    w, h = SHEETS[sheet]
    fig = plt.figure(figsize=(w / MM_PER_INCH, h / MM_PER_INCH))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    cfg = Configuration(background_policy=BackgroundPolicy.WHITE,
                        color_policy=ColorPolicy.BLACK,
                        lineweight_policy=LineweightPolicy.ABSOLUTE)
    Frontend(RenderContext(doc), MatplotlibBackend(ax), config=cfg).draw_layout(
        doc.modelspace(), finalize=True)
    # 1:1 on the sheet: the axes span the sheet and the data window is the frame.
    ax.set_xlim(0.0, w)
    ax.set_ylim(0.0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    out = {}
    for ext, kw in (("pdf", {}), ("png", {"dpi": dpi})):
        path = folder / ("drawing.pdf" if ext == "pdf" else "preview.png")
        fig.savefig(path, facecolor="white", **kw)
        out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    out["source_dxf_sha256"] = hashlib.sha256(dxf.read_bytes()).hexdigest()
    out["sheet"] = f"{sheet} {w:g} x {h:g} mm, scale 1:1"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--sheet", default="A3", choices=sorted(SHEETS))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    res = plot(a.folder, a.sheet, a.dpi)
    (a.folder / "plot.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
