"""Sheet layout (A3, 1:1, first-angle) for the base/top plate drawing, from the FreeCAD section.

Run after ``freecadcmd scripts/drawings/plate_extract.py``:  python scripts/drawings/plate_layout.py
Writes outputs/drawings/work/plate_layout.json: the outline, hole centres and view lines in sheet
coordinates, and the requirement set (outputs/drawings/base_top_plate_requirements.json is the copy used
for the AutoCAD MCP delivery: targets rounded to 1e-9 mm, selection regions to 1e-4 mm).

Main view: plan (looking down -z), body +x to the right, body +y up, body origin O at OX, OY.
Edge view below it (seen from +y): x extent x thickness.  Side view to its right (seen from -x):
thickness x y extent.  All geometry comes from plate_section.json (FreeCAD solid) - nothing typed in.
The sheet placement (OX, OY, VIEW_GAP) is presentation only: the view positions follow from the plate's
bounding box, so a bigger or smaller plate still fits the same sheet.

Holes: the four board-stack holes and the socket bolts (two per arm, on the arm axis at r_root + bolt_x1 and
r_root + bolt_x2 from O); every bolt hole must sit where the Params values put it, or the script stops.

When the section is made of straight edges only (the octagon of kestrel.m1_mass.layout.plate_outline),
the outline is written as exact line segments and every pair of parallel opposite edges gets an
across-flats requirement, compared with the Params values that define it (2 plate_half_side across the
edges that face the arms, 2 plate_r_clip across the clipped corners).
"""
import json
import math
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parents[2] / "outputs" / "drawings" / "work"
sec = json.loads((S / "plate_section.json").read_text(encoding="utf-8"))
if "error" in sec:
    raise SystemExit("plate_extract.py failed:\n" + sec["error"])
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

OX, OY = 160.0, 190.0            # sheet position of the body origin O (A3 drawing area, left of the title block)
VIEW_GAP = 30.0                  # sheet gap between the plan and the edge / side views (room for dimensions)

bb = base["bbox"]                # optimal bbox of the solid, mm
xmin, ymin, zmin, xmax, ymax, zmax = bb
L, W, T = xmax - xmin, ymax - ymin, par["plate_t"]
assert abs((zmax - zmin) - T) < 1e-6, "solid thickness differs from plate_t"
EDGE_Y = OY + ymin - VIEW_GAP    # top line of the edge view
SIDE_X = OX + xmax + VIEW_GAP    # left line of the side view

pts = xb
outline = [[OX + x, OY + y] for x, y in pts]
i_xmin, i_xmax = int(np.argmin(pts[:, 0])), int(np.argmax(pts[:, 0]))
i_ymin, i_ymax = int(np.argmin(pts[:, 1])), int(np.argmax(pts[:, 1]))
holes_all = [w["circle"] for w in base["wires"][1:]]
assert all(h is not None for h in holes_all), "a hole of the plate section is not a circle"
# socket bolts: two per arm on the arm axis at r_root + bolt_x1 / bolt_x2 (Params); the rest are the stack holes
N_ARM = int(round(par["n_rotors"]))
ARM_DEG = [par["arm_psi0"] + 360.0 * k / N_ARM for k in range(N_ARM)]
bolts = {}
for k, a in enumerate(ARM_DEG):
    for j, bx in ((1, "bolt_x1"), (2, "bolt_x2")):
        r = par["r_root"] + par[bx]
        c = (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
        h = min(holes_all, key=lambda h: math.hypot(h["c"][0] - c[0], h["c"][1] - c[1]))
        assert math.hypot(h["c"][0] - c[0], h["c"][1] - c[1]) < 1e-6, ("socket bolt hole is not where Params put it",
                                                                         k, j)
        bolts[(k, j)] = h
holes = [h for h in holes_all if not any(h is b for b in bolts.values())]
assert len(holes) == 4, "expected the four board-stack holes besides the socket bolts"
r_hole = holes[0]["r"]
r_bolt = bolts[(0, 1)]["r"]
B = {f"{k}_{j}": [OX + h["c"][0], OY + h["c"][1]] for (k, j), h in bolts.items()}


def hole_at(ang):
    """hole whose centre lies farthest along the body direction at angle ang (deg)."""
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


def circ_sel(c, r=None):
    r = r_hole if r is None else r
    return {"kind": "predicate", "type": "circle", "region": [c[0] - 3, c[1] - 3, c[0] + 3, c[1] + 3],
            "radius_min": r - 0.01, "radius_max": r + 0.01}


# straight-edged outline: exact segments, and the across-flats distance of each pair of opposite edges
segs = base["wires"][0].get("lines")
lines_sheet, flats = None, []
if segs:
    lines_sheet = [[[OX + a[0], OY + a[1]], [OX + b[0], OY + b[1]]] for a, b in segs]
    info = []
    for (a, b) in segs:
        a, b = np.array(a), np.array(b)
        t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([t[1], -t[0]])
        d = float(np.dot(a, nrm))
        if d < 0:                        # outward normal (O is inside the plate)
            nrm, d = -nrm, -d
        info.append({"normal_deg": math.degrees(math.atan2(nrm[1], nrm[0])) % 360.0, "d": d,
                     "length": float(np.linalg.norm(b - a))})
    used = set()
    for i, ei in enumerate(info):
        if i in used:
            continue
        for j, ej in enumerate(info):
            if j <= i or j in used:
                continue
            if abs(((ei["normal_deg"] - ej["normal_deg"]) % 360.0) - 180.0) < 1e-6:
                used |= {i, j}
                flats.append({"edges": [i, j], "normal_deg": ei["normal_deg"] % 180.0, "across": ei["d"] + ej["d"],
                              "length": ei["length"]})
    # the edges that face the arms are normal to the arm directions, the clip edges to the bisectors
    arms = [(par["arm_psi0"] + 360.0 * k / par["n_rotors"]) % 180.0 for k in range(int(round(par["n_rotors"])))]
    for f in flats:
        on_arm = any(abs(((f["normal_deg"] - a + 90.0) % 180.0) - 90.0) < 1e-6 for a in arms)
        f["kind"] = "arm_face" if on_arm else "clip"
        f["params_value"] = 2.0 * (par["plate_half_side"] if on_arm else par["plate_r_clip"])
        f["params_label"] = "2 x plate_half_side" if on_arm else "2 x plate_r_clip"
        assert abs(f["across"] - f["params_value"]) < 1e-6, ("section across-flats differs from Params", f)

src = "outputs/cad/kestrel_b.FCStd"
items = [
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
    {"id": "D2", "quantity": "diameter", "target": {"nominal": par["bolt_hole_d"], "unit": "mm"},
     "features": [circ_sel(B["0_1"], r_bolt)], "provenance": "explicit",
     "source": {"document": "outputs/cad/cad_params.json", "label": "bolt_hole_d (M4 socket bolts, M3 clearance)"}},
    {"id": "B1", "quantity": "distance", "target": {"nominal": abs(par["bolt_x1"] - par["bolt_x2"]), "unit": "mm"},
     "features": [circ_sel(B["0_1"], r_bolt), circ_sel(B["0_2"], r_bolt)], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json",
                "label": "|bolt_x1 - bolt_x2|: the two socket bolts of one arm (bolt_pitch x bolt_d)"}},
    {"id": "B2", "quantity": "distance", "target": {"nominal": 2 * (par["r_root"] + par["bolt_x1"]), "unit": "mm"},
     "features": [circ_sel(B["0_1"], r_bolt), circ_sel(B[f"{N_ARM // 2}_1"], r_bolt)], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json",
                "label": f"2 (r_root + bolt_x1): outer socket bolts of opposite arms ({ARM_DEG[0]:g} / "
                         f"{ARM_DEG[N_ARM // 2]:g} deg)"}},
    {"id": "B3", "quantity": "distance", "target": {"nominal": 2 * (par["r_root"] + par["bolt_x2"]), "unit": "mm"},
     "features": [circ_sel(B["0_2"], r_bolt), circ_sel(B[f"{N_ARM // 2}_2"], r_bolt)], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json",
                "label": "2 (r_root + bolt_x2): inner socket bolts of opposite arms"}},
    {"id": "B4", "quantity": "distance", "target": {"nominal": 2 * (par["r_root"] + par["bolt_x1"]), "unit": "mm"},
     "features": [circ_sel(B["1_1"], r_bolt), circ_sel(B[f"{1 + N_ARM // 2}_1"], r_bolt)], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json",
                "label": f"2 (r_root + bolt_x1): outer socket bolts of the other pair of arms ({ARM_DEG[1]:g} / "
                         f"{ARM_DEG[1 + N_ARM // 2]:g} deg)"}},
    {"id": "P1", "quantity": "distance", "target": {"nominal": par["stack_pattern"], "unit": "mm"},
     "features": [circ_sel(H["px"]), circ_sel(H["py"])], "provenance": "explicit",
     "source": {"document": "outputs/cad/cad_params.json", "label": "stack_pattern (square side, M9)"}},
    {"id": "P2", "quantity": "distance", "target": {"nominal": 2 * r_pat, "unit": "mm"},
     "features": [circ_sel(H["px"]), circ_sel(H["nx"])], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json",
                "label": f"stack_pattern * sqrt(2): diagonal of the square turned by pcb_yaw = {par['pcb_yaw']:g} deg"}},
    {"id": "P3", "quantity": "distance", "target": {"nominal": 2 * r_pat, "unit": "mm"},
     "features": [circ_sel(H["py"]), circ_sel(H["ny"])], "provenance": "derived",
     "source": {"document": "outputs/cad/cad_params.json", "label": "stack_pattern * sqrt(2)"}},
]
counts = {}
for r, what in ((r_hole, "4 board-stack holes (stack_holes() in the macro)"),
                (r_bolt, f"{2 * N_ARM} socket bolt holes (2 per arm, socket_bolts() in the macro)")):
    key = round(r, 6)
    n0, w0 = counts.get(key, (0, []))
    counts[key] = (n0 + (4 if "stack" in what else 2 * N_ARM), w0 + [what])
for i, (key, (n_h, what)) in enumerate(sorted(counts.items()), 1):
    items.append({"id": f"N{i}", "quantity": "count", "target": {"exact": n_h},
                  "features": [{"kind": "predicate", "type": "circle", "radius_min": key - 0.01,
                                "radius_max": key + 0.01}],
                  "provenance": "explicit", "source": {"document": "kestrel/m7_cad/templates/kestrel_b.FCMacro.j2",
                                                       "label": " + ".join(what)}})
for k, f in enumerate(sorted((f for f in flats if f["kind"] == "arm_face"), key=lambda f: f["normal_deg"]), 1):
    i, j = f["edges"]
    items.append({"id": f"F{k}", "quantity": "distance", "target": {"nominal": f["across"], "unit": "mm"},
                  "features": [line_sel(lines_sheet[i], f["length"]), line_sel(lines_sheet[j], f["length"])],
                  "provenance": "explicit",
                  "source": {"document": "outputs/cad/cad_params.json",
                             "label": f"{f['params_label']}: across the edges normal to the arms "
                                      f"(edge normal {f['normal_deg']:g} deg)"}})
req = {"units": "mm", "part_type": "plate", "tolerance_policy": "none", "items": items}
out = {"OX": OX, "OY": OY, "EDGE_Y": EDGE_Y, "SIDE_X": SIDE_X, "L": L, "W": W, "T": T, "r_hole": r_hole,
       "r_pattern": r_pat, "outline": outline, "n_outline": len(outline), "lines": lines_sheet, "flats": flats,
       "p_xmin": outline[i_xmin], "p_xmax": outline[i_xmax], "p_ymin": outline[i_ymin], "p_ymax": outline[i_ymax],
       "holes": H, "r_bolt": r_bolt, "socket_bolts": B, "edge": edge, "side": side, "requirements": req,
       "params": par, "bbox": bb}
(S / "plate_layout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k not in ("outline", "requirements", "edge", "side", "lines")},
                 indent=1))
