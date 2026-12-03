"""Sheet layout (A3, 1:1, first-angle) for the base/top plate drawing, from the FreeCAD section.

Run after ``freecadcmd scripts/drawings/plate_extract.py``:  python scripts/drawings/plate_layout.py
Writes outputs/drawings/work/plate_layout.json: the outline, hole centres and view lines in sheet
coordinates, and the requirement set (outputs/drawings/base_top_plate_requirements.json is the copy used
for the AutoCAD MCP delivery: targets rounded to 1e-9 mm, selection regions to 1e-4 mm).

Main view: plan (looking down -z), body +x to the right, body +y up, body origin O at OX, OY.
Edge view below it (seen from +y): x extent x thickness.  Side view to its right (seen from -x):
thickness x y extent.  All values come from plate_section.json (FreeCAD solid) - nothing typed in.
"""
import json
import math
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parents[2] / "outputs" / "drawings" / "work"
sec = json.loads((S / "plate_section.json").read_text())
par = sec["params"]
base, top = sec["base_plate"], sec["top_plate"]
assert base["n_solids"] == 1 and top["n_solids"] == 1
# both plates have the same outline (top = base translated in z)
xb, yb = np.array(base["wires"][0]["pts"]), np.array(top["wires"][0]["pts"])
# the slice wires start at different points: compare as point sets (nearest vertex distance)
d_top = np.min(np.linalg.norm(yb[:, None, :] - xb[None, :, :], axis=2), axis=1)
seg = np.max(np.linalg.norm(np.diff(xb, axis=0), axis=1))
assert d_top.max() < seg and np.allclose(base["bbox"][:2] + base["bbox"][3:5], top["bbox"][:2] + top["bbox"][3:5],
                                         atol=1e-6), "top and base plate outlines differ"

OX, OY = 185.0, 205.0            # sheet position of the body origin O
EDGE_Y = 130.0                   # top line of the edge view
SIDE_X = 290.0                   # left line of the side view

bb = base["bbox"]                # optimal bbox of the solid, mm
xmin, ymin, zmin, xmax, ymax, zmax = bb
L, W, T = xmax - xmin, ymax - ymin, par["plate_t"]
assert abs((zmax - zmin) - T) < 1e-6, "solid thickness differs from plate_t"
pts = xb
outline = [[OX + x, OY + y] for x, y in pts]
i_xmin, i_xmax = int(np.argmin(pts[:, 0])), int(np.argmax(pts[:, 0]))
i_ymin, i_ymax = int(np.argmin(pts[:, 1])), int(np.argmax(pts[:, 1]))
holes = [w["circle"] for w in base["wires"][1:]]
assert len(holes) == 4 and all(h is not None for h in holes)
r_hole = holes[0]["r"]


def hole_at(ang):
    """hole whose centre lies on the body axis at angle ang (deg)."""
    a = math.radians(ang)
    best = max(holes, key=lambda h: h["c"][0] * math.cos(a) + h["c"][1] * math.sin(a))
    return [OX + best["c"][0], OY + best["c"][1]]


H = {k: hole_at(a) for k, a in (("px", 0), ("py", 90), ("nx", 180), ("ny", 270))}
r_pat = math.hypot(H["px"][0] - OX, H["px"][1] - OY)

edge = {  # rectangle of the edge view, sheet coordinates
    "top": [[OX + xmin, EDGE_Y], [OX + xmax, EDGE_Y]],
    "bot": [[OX + xmin, EDGE_Y - T], [OX + xmax, EDGE_Y - T]],
    "left": [[OX + xmin, EDGE_Y - T], [OX + xmin, EDGE_Y]],
    "right": [[OX + xmax, EDGE_Y - T], [OX + xmax, EDGE_Y]],
}
side = {
    "left": [[SIDE_X, OY + ymin], [SIDE_X, OY + ymax]],
    "right": [[SIDE_X + T, OY + ymin], [SIDE_X + T, OY + ymax]],
    "bot": [[SIDE_X, OY + ymin], [SIDE_X + T, OY + ymin]],
    "top": [[SIDE_X, OY + ymax], [SIDE_X + T, OY + ymax]],
}
eps = 0.5


def region(seg, pad=eps):
    (x1, y1), (x2, y2) = seg
    return [min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad]


def line_sel(seg, length):
    return {"kind": "predicate", "type": "line", "region": region(seg),
            "length_min": length - 0.01, "length_max": length + 0.01}


def circ_sel(c):
    return {"kind": "predicate", "type": "circle", "region": [c[0] - 3, c[1] - 3, c[0] + 3, c[1] + 3],
            "radius_min": r_hole - 0.01, "radius_max": r_hole + 0.01}


src = "outputs/cad/kestrel_b.FCStd"
req = {"units": "mm", "part_type": "plate", "tolerance_policy": "none", "items": [
    {"id": "L1", "quantity": "distance", "target": {"nominal": L, "unit": "mm"},
     "features": [line_sel(edge["left"], T), line_sel(edge["right"], T)], "provenance": "explicit",
     "source": {"document": src, "label": "base_plate solid, optimal bounding box, x extent"}},
    {"id": "W1", "quantity": "distance", "target": {"nominal": W, "unit": "mm"},
     "features": [line_sel(side["bot"], T), line_sel(side["top"], T)], "provenance": "explicit",
     "source": {"document": src, "label": "base_plate solid, optimal bounding box, y extent"}},
    {"id": "T1", "quantity": "distance", "target": {"nominal": par["plate_t"], "unit": "mm"},
     "features": [line_sel(edge["top"], L), line_sel(edge["bot"], L)], "provenance": "explicit",
     "source": {"document": "outputs/cad/cad_params.json", "label": "plate_t (M4 plate sizing)"}},
    {"id": "D1", "quantity": "diameter", "target": {"nominal": par["stack_hole_d"], "unit": "mm"},
     "features": [circ_sel(H["px"])], "provenance": "explicit",
     "source": {"document": "outputs/cad/cad_params.json", "label": "stack_hole_d (M9 board stack, M3 clearance)"}},
    {"id": "N1", "quantity": "count", "target": {"exact": 4},
     "features": [{"kind": "predicate", "type": "circle", "radius_min": r_hole - 0.01, "radius_max": r_hole + 0.01}],
     "provenance": "explicit", "source": {"document": "kestrel/m7_cad/templates/kestrel_b.FCMacro.j2",
                                          "label": "stack_holes(): four holes of the board stack"}},
    {"id": "P1", "quantity": "distance", "target": {"nominal": par["stack_pattern"], "unit": "mm"},
     "features": [circ_sel(H["px"]), circ_sel(H["py"])], "provenance": "explicit",
     "source": {"document": "outputs/cad/cad_params.json", "label": "stack_pattern (square side, M9)"}},
    {"id": "P2", "quantity": "distance", "target": {"nominal": 2 * r_pat, "unit": "mm"},
     "features": [circ_sel(H["px"]), circ_sel(H["nx"])], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json",
                "label": "stack_pattern * sqrt(2): diagonal of the square turned by pcb_yaw = 225 deg"}},
    {"id": "P3", "quantity": "distance", "target": {"nominal": 2 * r_pat, "unit": "mm"},
     "features": [circ_sel(H["py"]), circ_sel(H["ny"])], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json", "label": "stack_pattern * sqrt(2)"}},
]}
out = {"OX": OX, "OY": OY, "L": L, "W": W, "T": T, "r_hole": r_hole, "r_pattern": r_pat,
       "x_nose_to_hole": xmax - (H["px"][0] - OX), "outline": outline, "n_outline": len(outline),
       "p_xmin": outline[i_xmin], "p_xmax": outline[i_xmax], "p_ymin": outline[i_ymin], "p_ymax": outline[i_ymax],
       "holes": H, "edge": edge, "side": side, "requirements": req, "params": par, "bbox": bb}
(S / "plate_layout.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k not in ("outline", "requirements", "edge", "side")}, indent=1))
