# Run with FreeCAD (from the repository root):  freecadcmd scripts/drawings/plate_extract.py
# Section of the FreeCAD base / top plate solids -> outputs/drawings/work/plate_section.json (mm, body frame).
# Reads the built document outputs/cad/kestrel_b.FCStd; nothing here is typed in by hand.
import json
import os
import traceback

import FreeCAD
import Part

ROOT = os.environ.get("KESTREL_ROOT", os.getcwd())
OUT = os.path.join(ROOT, "outputs", "drawings", "work", "plate_section.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
res = {}
try:
    doc = FreeCAD.openDocument(os.path.join(ROOT, "outputs", "cad", "kestrel_b.FCStd"))
    sheet = doc.getObject("Params")
    res["params"] = {k: float(sheet.get(k)) for k in
                     ("plate_t", "plate_z_top", "top_plate_z_bot", "stack_pattern", "stack_hole_d", "pcb_yaw",
                      "plate_half_side", "plate_r_clip", "arm_psi0", "n_rotors", "r_root", "bolt_x1", "bolt_x2",
                      "bolt_hole_d")}
    for name in ("base_plate", "top_plate"):
        o = doc.getObject(name)
        if o is None:
            continue
        shp = o.Shape
        # optimal (tight) bounding box: the default BoundBox is loose on B-spline faces
        bb = shp.optimalBoundingBox(False, False)
        wires = shp.slice(FreeCAD.Vector(0, 0, 1), 0.5 * (bb.ZMin + bb.ZMax))
        outs = []
        for w in wires:
            circ = None
            if len(w.Edges) == 1 and isinstance(w.Edges[0].Curve, Part.Circle):
                c = w.Edges[0].Curve
                circ = {"c": [c.Center.x, c.Center.y], "r": c.Radius}
            # straight edges as exact segments (end vertices of the section), in wire order
            lines = [[[e.Vertexes[0].Point.x, e.Vertexes[0].Point.y], [e.Vertexes[-1].Point.x, e.Vertexes[-1].Point.y]]
                     for e in Part.__sortEdges__(w.Edges) if isinstance(e.Curve, Part.Line)]
            outs.append({"area": Part.Face(w).Area, "n_edges": len(w.Edges),
                         "pts": [[p.x, p.y] for p in w.discretize(Deflection=0.01)], "circle": circ,
                         "lines": lines if len(lines) == len(w.Edges) else None})
        outs.sort(key=lambda d: -d["area"])
        res[name] = {"bbox": [bb.XMin, bb.YMin, bb.ZMin, bb.XMax, bb.YMax, bb.ZMax],
                     "volume": shp.Volume, "n_solids": len(shp.Solids), "wires": outs}
except Exception:  # noqa: BLE001
    res["error"] = traceback.format_exc()
with open(OUT, "w") as fh:
    json.dump(res, fh)
