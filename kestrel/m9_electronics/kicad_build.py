"""Build the KiCad projects of the M9 boards (driven by scripts/build_pcb.py).

Stage 1 (this module, project Python): schematic from ``boards.py``, netlist export with
kicad-cli and a pin-by-pin comparison against the intended connectivity, placement, zones
and a layout spec (JSON).  Stage 2 (scripts/kicad_board.py, KiCad's own Python with pcbnew)
turns the spec into the .kicad_pcb and .kicad_pro.  Then ERC / DRC (with schematic parity)
and the exports run through kicad-cli.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import equations as eq
from . import kicad_lib as kl
from . import kicad_sch, placement, sexp
from .boards import Board, expand_hidden

KICAD_CLI = os.environ.get("KICAD_CLI", "kicad-cli")
KICAD_PYTHON = os.environ.get("KICAD_PYTHON", "/usr/bin/python3")
ORIGIN = (100.0, 100.0)    # [mm] board centre on the KiCad page


def tools_available() -> tuple[bool, str]:
    if not kl.available():
        return False, "KiCad symbol/footprint libraries not found (KICAD9_SYMBOL_DIR / KICAD9_FOOTPRINT_DIR)"
    if shutil.which(KICAD_CLI) is None:
        return False, f"{KICAD_CLI} not on PATH"
    r = subprocess.run([KICAD_PYTHON, "-c", "import pcbnew"], capture_output=True, text=True)
    if r.returncode:
        return False, f"{KICAD_PYTHON} cannot import pcbnew (set KICAD_PYTHON)"
    return True, ""


def _run(args: list[str], cwd: Path | None = None, timeout: float | None = None,
         tries: int = 1) -> subprocess.CompletedProcess:
    for k in range(tries):
        try:
            r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd,
                               timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            if k == tries - 1:
                raise RuntimeError(f"{' '.join(args)} did not finish in {timeout:.0f} s ({tries} tries)")
    if r.returncode not in (0, 5):          # kicad-cli exits 5 when ERC/DRC found violations
        raise RuntimeError(f"{' '.join(args)} failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    return r


# pcbnew run from a script can deadlock on Windows (seen in WriteDRCReport: no CPU for 20 min, while the same
# board passed on the run before): every pcbnew stage is killed after this long and run again from its inputs
PCBNEW_TIMEOUT_S = 900.0
PCBNEW_TRIES = 3


def run_pcbnew(args: list[str]) -> subprocess.CompletedProcess:
    """A script under KiCad's Python (pcbnew), with the watchdog above; every stage rewrites its own outputs."""
    return _run([KICAD_PYTHON] + args, timeout=PCBNEW_TIMEOUT_S, tries=PCBNEW_TRIES)


# ------------------------------------------------------------------------------ netlist
def export_netlist(sch: Path) -> dict[tuple[str, str], str]:
    """(ref, pin) -> net name, from kicad-cli's netlist of the schematic."""
    net_file = sch.with_suffix(".net")
    _run([KICAD_CLI, "sch", "export", "netlist", "--format", "kicadsexpr", "-o", str(net_file), str(sch)])
    tree = sexp.parse(net_file.read_text(encoding="utf-8"))
    out = {}
    for net in sexp.find_all(sexp.find(tree, "nets"), "net"):
        name = str(sexp.find(net, "name")[1])
        for node in sexp.find_all(net, "node"):
            out[(str(sexp.find(node, "ref")[1]), str(sexp.find(node, "pin")[1]))] = name
    net_file.unlink()
    return out


def verify_netlist(b: Board, netlist: dict[tuple[str, str], str]) -> list[str]:
    """Every pin's net in the exported netlist must match boards.py (no-connects: unconnected-*)."""
    errors = []
    for c in b.comps:
        for pin, net in expand_hidden(c).items():
            got = netlist.get((c.ref, pin))
            if net is None:
                if got is not None and not got.startswith("unconnected-"):
                    errors.append(f"{c.ref}.{pin}: expected no-connect, netlist has {got}")
            elif got != "/" + net:
                errors.append(f"{c.ref}.{pin}: expected /{net}, netlist has {got}")
    for (ref, pin), got in netlist.items():
        if ref.startswith("#"):
            continue
        c = next((c for c in b.comps if c.ref == ref), None)
        if c is None:
            errors.append(f"netlist has unknown part {ref}")
    return errors


# ------------------------------------------------------------------------------ zones
def _hull(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def _pad_corners(it: placement.Item, pad: kl.Pad, grow: float = 0.0) -> list[tuple[float, float]]:
    out = []
    a = math.radians(pad.angle)
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        lx, ly = sx * (pad.w / 2 + grow), sy * (pad.h / 2 + grow)
        lx, ly = pad.x + lx * math.cos(a) + ly * math.sin(a), pad.y - lx * math.sin(a) + ly * math.cos(a)
        dx, dy = placement.rotate(lx, ly, it.rot, it.side)
        out.append((it.x + dx, it.y + dy))
    return out


def _point_in(poly: list[tuple[float, float]], x: float, y: float) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def zones(b: Board, res: placement.Result, netlist: dict, margin: float = 0.6) -> tuple[list[dict], list[str]]:
    """Zone outlines [mm, board coordinates].  ``board`` zones cover the outline; ``net`` zones the
    convex hull of the net's pads on that layer, dropped when the hull would cut off a pad that
    depends on the board-wide pour of the same layer."""
    h = res.side / 2
    items = {it.ref: it for it in res.items}
    pad_net = {}
    for (ref, pin), net in netlist.items():
        pad_net[(ref, pin)] = net
    board_pour = {z["layer"]: "/" + z["net"] for z in b.zones if z["region"] == "board"}
    out, notes = [], []
    for z in b.zones:
        layer, net = z["layer"], "/" + z["net"]
        if z["region"] == "board":
            poly = [(-h, -h), (h, -h), (h, h), (-h, h)]
        else:
            side = layer[0]
            pts = []
            for c in b.comps:
                it = items[c.ref]
                if it.side != side:
                    continue
                for pad in kl.pads(c.footprint):
                    if pad.copper and pad_net.get((c.ref, pad.number)) == net:
                        pts += _pad_corners(it, pad, margin)
            poly = _hull(pts)
            main = board_pour.get(layer)
            cut = []
            for c in b.comps:
                it = items[c.ref]
                if it.side != side:
                    continue
                for pad in kl.pads(c.footprint):
                    if pad.copper and main and pad_net.get((c.ref, pad.number)) == main:
                        cx, cy = _pad_corners(it, pad)[0]
                        mid = [sum(v) / 4 for v in zip(*_pad_corners(it, pad))]
                        if _point_in(poly, mid[0], mid[1]):
                            cut.append(f"{c.ref}.{pad.number}")
            if len(poly) < 3 or cut:
                notes.append(f"{z['net']} zone on {layer} dropped (would isolate {', '.join(cut) or 'nothing'}); "
                             "left to routing")
                continue
        out.append({"net": net, "layer": layer, "priority": z["priority"],
                    "polygon": [[round(x + ORIGIN[0], 4), round(y + ORIGIN[1], 4)] for x, y in poly]})
    return out, notes


# ------------------------------------------------------------------------------ pour links
def pour_only_nets(b: Board, netlist: dict) -> set[str]:
    """Nets ("/NAME") of the classes whose track is wider than every pad of the class: these are carried
    by copper pours and never routed (the rule scripts/pcb_route.pour_only_classes applies to the
    Freerouting job, here from the library footprints)."""
    widest: dict[str, float] = {}
    cls_of = {"/" + n: name for name, nc in b.netclasses.items() for n in nc["nets"]}
    for c in b.comps:
        for pad in kl.pads(c.footprint):
            cls = cls_of.get(netlist.get((c.ref, pad.number)))
            if pad.copper and cls:
                widest[cls] = max(widest.get(cls, 0.0), min(pad.w, pad.h))
    return {n for n, cls in cls_of.items() if 0 < widest.get(cls, 0.0) < b.netclasses[cls]["track"] * 1e3}


def pour_links(b: Board, res: placement.Result, netlist: dict, zs: list[dict], p: dict) -> tuple[list[dict], list[str]]:
    """Layer-change vias of the pour-only nets.

    A pour-only net reaches a pad only through a pour.  An SMD pad whose layer has no pour of its net
    (the PDB: GND pads on the top layer, where the battery net is poured; battery-net pads on the
    bottom, where ground is poured) is joined to the net's pour on another layer by vias from the pad.
    Via count: the pad's current (Comp.pad_current, from M9; sense and signal pads: one via) over the
    current of one via (M9 ``I_via``: IPC-2221 on the plated barrel).  Each via has its own stub from
    the pad, IPC-2221 wide for its share of the current on the outer layer, at least the fab minimum
    track.  The sites are found on the placed board (scripts/kicad_route.add_pour_links).
    """
    cond, fab = p["power"]["conductors"], p["boards"]["fab"]
    t_cu = cond["t_cu_pdb"] if "pdb" in b.name else cond["t_cu_fc"]
    nets = pour_only_nets(b, netlist)
    items = {it.ref: it for it in res.items}
    area = {id(z): abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(z["polygon"], z["polygon"][1:] + z["polygon"][:1])))
            for z in zs}
    links, notes = [], []
    for c in b.comps:
        it = items[c.ref]
        fpads = kl.pads(c.footprint)
        through = {q.number for q in fpads if q.kind in ("thru_hole", "np_thru_hole")}   # own vias / PTH
        done = set()
        for pad in fpads:
            net = netlist.get((c.ref, pad.number))
            if net not in nets or not pad.copper or pad.number in through or pad.number in done:
                continue
            done.add(pad.number)
            layer = f"{it.side}.Cu"
            dx, dy = placement.rotate(pad.x, pad.y, it.rot, it.side)
            x, y = it.x + dx + ORIGIN[0], it.y + dy + ORIGIN[1]
            mine = [z for z in zs if z["net"] == net]
            if any(z["layer"] == layer and _point_in([tuple(q) for q in z["polygon"]], x, y) for z in mine):
                continue
            other = [z for z in mine if z["layer"] != layer]
            if not other:
                notes.append(f"{c.ref}.{pad.number} ({net[1:]}) on {layer}: its net has no pour to reach")
                continue
            to = max(other, key=lambda z: area[id(z)])["layer"]
            i = float(c.pad_current.get(pad.number, 0.0))
            n = eq.via_count(i, cond["I_via"])
            w = max(fab["track"], eq.ipc2221_width(i / n, cond["dT"], cond["k_ext"], t_cu)) if i > 0 else fab["track"]
            links.append({"ref": c.ref, "pad": pad.number, "net": net, "layer": layer, "to": to,
                          "current": round(i, 4), "vias": n, "stub_w": round(w * 1e3, 4)})
    return links, notes


# ------------------------------------------------------------------------------ spec
def _author() -> str:
    """Designer from config/requirements.yaml, for the board title block."""
    try:
        from kestrel.core.io import load_requirements

        return load_requirements().author
    except Exception:  # pragma: no cover - config not readable
        return ""


def layout_spec(b: Board, res: placement.Result, paths: dict, netlist: dict, p: dict, rev: str) -> dict:
    fab = p["boards"]["fab"]
    zs, notes = zones(b, res, netlist)
    links, link_notes = pour_links(b, res, netlist, zs, p)
    notes = notes + link_notes
    cond = p["power"]["conductors"]
    items = {it.ref: it for it in res.items}
    fps = []
    for c in b.comps:
        it = items[c.ref]
        lib, name = c.footprint.split(":", 1)
        pads = {pin: net for (ref, pin), net in netlist.items() if ref == c.ref}
        expect = {}
        for pad in kl.pads(c.footprint):
            if pad.number:      # several pads may share a number (thermal vias, mounting tabs)
                dx, dy = placement.rotate(pad.x, pad.y, it.rot, it.side)
                expect.setdefault(pad.number, []).append([round(it.x + dx + ORIGIN[0], 4),
                                                          round(it.y + dy + ORIGIN[1], 4)])
        fps.append({"ref": c.ref, "lib": lib, "name": name, "value": c.value, "side": c.side,
                    "x": round(it.x + ORIGIN[0], 4), "y": round(it.y + ORIGIN[1], 4), "rot": it.rot,
                    "path": "/" + paths[c.ref], "pads": pads, "expect": expect,
                    "label_value": c.symbol == "Connector:Conn_01x01_Pin" or c.ref.startswith("J") and
                    c.symbol.startswith("Connector:Conn_01x0"),
                    "fields": {k: v for k, v in c.fields.items() if v}})
    classes = []
    for name, nc in b.netclasses.items():
        classes.append({"name": name, "track": nc["track"] * 1e3, "clearance": nc["clearance"] * 1e3,
                        "via_d": nc["via_d"] * 1e3, "via_drill": nc["via_drill"] * 1e3,
                        "patterns": ["/" + n for n in nc["nets"]]})
    h = res.side / 2
    return {
        "name": b.name, "title": b.title, "rev": rev, "layers": b.layers, "side_mm": res.side,
        "author": _author(),
        "origin_mm": list(ORIGIN), "thickness_mm": fab["thickness"] * 1e3,
        "rules": {"min_track": fab["track"] * 1e3, "min_clearance": fab["clearance"] * 1e3,
                  "via_drill": fab["via_drill"] * 1e3, "via_pad": fab["via_pad"] * 1e3,
                  "copper_edge": p["boards"]["edge_margin"] * 1e3},
        "netclasses": classes, "nets": sorted(set(netlist.values())), "zones": zs, "zone_notes": notes,
        # layer-change vias of the pour-only nets: the fab via (M9), sites searched within a quarter of
        # the board side on a lattice of the fab minimum track width (the finest feature on the board)
        "pour_links": links, "link_via": {"d": cond["via_pad"] * 1e3, "drill": cond["via_drill"] * 1e3,
                                          "reach": res.side / 4, "step": fab["track"] * 1e3},
        "footprints": fps,
        "texts": [{"text": f"{b.name.upper()} {rev}", "layer": "F.Fab", "x": ORIGIN[0], "y": ORIGIN[1] - h + 1.2,
                   "size": 0.9}],
    }


# ------------------------------------------------------------------------------ orchestration
def build(b: Board, p: dict, out_dir: Path, rev: str, comments: tuple[str, ...] = ()) -> dict:
    """Write <out_dir>/<name>.kicad_sch/.kicad_pcb/.kicad_pro, run ERC and DRC; return a report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    side = p["boards"][f"{'pdb' if 'pdb' in b.name else 'fc'}_side"] * 1e3
    res = placement.place(b, side, side, p["boards"]["edge_margin"] * 1e3, p["boards"]["courtyard_gap"] * 1e3)
    if res.unplaced:
        raise RuntimeError(f"{b.name}: parts do not fit the {side:.1f} mm outline: {res.unplaced}")
    sch = out_dir / f"{b.name}.kicad_sch"
    text, paths = kicad_sch.build(b, rev=rev, comments=comments)
    sch.write_text(text, encoding="utf-8")
    netlist = export_netlist(sch)
    errors = verify_netlist(b, netlist)
    if errors:
        raise RuntimeError(f"{b.name}: schematic connectivity differs from boards.py:\n  " + "\n  ".join(errors[:20]))
    spec = layout_spec(b, res, paths, netlist, p, rev)
    spec_file = out_dir / f"{b.name}.layout.json"
    spec_file.write_text(json.dumps(spec, indent=1))
    script = Path(__file__).resolve().parents[2] / "scripts" / "kicad_board.py"
    r = run_pcbnew([str(script), str(spec_file), str(out_dir / f"{b.name}.kicad_pcb")])
    board_report = json.loads(r.stdout.strip().splitlines()[-1])
    report = {"board": b.name, "side_mm": res.side, "parts": len(b.comps), "nets": len(spec["nets"]),
              "netlist_check": "schematic netlist matches boards.py pin for pin", "zone_notes": spec["zone_notes"],
              "pcbnew": board_report}
    report["erc"] = erc(sch, b.erc_accepted)
    report["drc"] = drc(out_dir / f"{b.name}.kicad_pcb")
    return report


_ERC_PIN = re.compile(r"Symbol (\S+) Pin (\S+)")


def _erc_report(sch: Path, rpt: Path) -> tuple[dict, list]:
    _run([KICAD_CLI, "sch", "erc", "--format", "json", "--severity-all", "-o", str(rpt), str(sch)])
    d = json.loads(rpt.read_text(encoding="utf-8"))
    return d, [dict(v, sheet=s.get("uuid_path", "")) for s in d.get("sheets", []) for v in s.get("violations", [])]


def _erc_pins(v: dict) -> set:
    return {m.groups() for it in v.get("items", []) for m in [_ERC_PIN.match(it.get("description", ""))] if m}


def erc_exclusion_key(v: dict) -> str:
    """KiCad 9 ERC exclusion key of a violation in kicad-cli's JSON report (SCH_MARKER::SerializeToString):
    type|x|y|main item|aux item|sheet path|main item sheet path|aux item sheet path.  The report gives positions
    in units of 100 mm; the key holds schematic internal units (100 nm), so x_key = 1e6 x_report."""
    items = v["items"]
    x, y = (int(round(items[0]["pos"][k] * 1e6)) for k in ("x", "y"))
    main = items[0].get("uuid", "")
    aux = items[1].get("uuid", "") if len(items) > 1 else "00000000-0000-0000-0000-000000000000"
    p = v.get("sheet", "")
    return f"{v['type']}|{x}|{y}|{main}|{aux}|{p}|{p}|{p}"


def erc(sch: Path, accepted: list[dict] | tuple = ()) -> dict:
    """ERC by kicad-cli.  ``accepted``: the board model's reviewed violations (Board.erc_accepted: type, the
    [ref, pin] pairs it joins, reason).  Each one the ERC finds is written to the .kicad_pro as a KiCad ERC
    exclusion carrying its reason, and the ERC is run again.  kicad-cli leaves excluded items out of its
    report, so they are listed here under "excluded"; an accepted item still reported after that stays an
    error (its exclusion did not match)."""
    rpt = sch.with_name(sch.stem + "_erc.json")
    d, items = _erc_report(sch, rpt)
    found = []
    for a in accepted:
        want = {(str(r), str(n)) for r, n in a["pins"]}
        found += [(v, a) for v in items if v.get("type") == a["type"] and _erc_pins(v) == want]
    pro = sch.with_suffix(".kicad_pro")
    if pro.exists():
        pj = json.loads(pro.read_text(encoding="utf-8"))
        old = pj.get("erc", {}).get("erc_exclusions")
        new = [[erc_exclusion_key(v), a["reason"]] for v, a in found]
        if new or old:
            pj.setdefault("erc", {})["erc_exclusions"] = new
            pro.write_text(json.dumps(pj, indent=2), encoding="utf-8")
        if new:
            d, items = _erc_report(sch, rpt)
    still = {erc_exclusion_key(v) for v in items}
    excluded = [{"type": v["type"], "items": [it.get("description", "") for it in v["items"]], "reason": a["reason"],
                 "key": erc_exclusion_key(v)} for v, a in found if erc_exclusion_key(v) not in still]
    for v in items:
        v.pop("sheet", None)
    s = _summary(items, rpt)
    s["excluded"] = excluded
    return s


def drc(pcb: Path) -> dict:
    rpt = pcb.with_name(pcb.stem + "_drc.json")
    _run([KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "--schematic-parity", "-o", str(rpt),
          str(pcb)])
    d = json.loads(rpt.read_text(encoding="utf-8"))
    s = _summary(d.get("violations", []), rpt)
    s["unconnected"] = len(d.get("unconnected_items", []))
    s["parity"] = _summary(d.get("schematic_parity", []), rpt)["by_type"]
    return s


def _summary(items: list, rpt: Path) -> dict:
    by: dict[str, dict] = {}
    for v in items:
        k = v.get("type", "?")
        e = by.setdefault(k, {"n": 0, "severity": v.get("severity", ""), "example": v.get("description", "")})
        e["n"] += 1
    return {"report": rpt.name, "errors": sum(v.get("severity") == "error" for v in items),
            "warnings": sum(v.get("severity") == "warning" for v in items), "by_type": by}


def exports(name: str, out_dir: Path) -> dict:
    """Schematic PDF/SVG, board SVG (top / bottom), 3D renders and STEP for the FreeCAD assembly."""
    sch, pcb = out_dir / f"{name}.kicad_sch", out_dir / f"{name}.kicad_pcb"
    files = {}
    _run([KICAD_CLI, "sch", "export", "pdf", "-o", str(out_dir / f"{name}_schematic.pdf"), str(sch)])
    files["schematic_pdf"] = f"{name}_schematic.pdf"
    svg_dir = out_dir / "svg"
    _run([KICAD_CLI, "sch", "export", "svg", "-o", str(svg_dir), str(sch)])
    for side, layers in (("top", "F.Cu,F.SilkS,F.Mask,Edge.Cuts"), ("bottom", "B.Cu,B.SilkS,B.Mask,Edge.Cuts")):
        f = out_dir / f"{name}_{side}.svg"
        args = [KICAD_CLI, "pcb", "export", "svg", "--layers", layers, "--page-size-mode", "2", "--exclude-drawing-sheet",
                "-o", str(f), str(pcb)]
        if side == "bottom":
            args.insert(-3, "--mirror")
        _run(args)
        files[f"svg_{side}"] = f.name
    for side in ("top", "bottom"):
        f = out_dir / f"{name}_render_{side}.png"
        r = subprocess.run([KICAD_CLI, "pcb", "render", "--side", side, "--width", "1400", "--height", "1400",
                            "--quality", "high", "--background", "opaque", "-o", str(f), str(pcb)],
                           capture_output=True, text=True)
        if r.returncode == 0 and f.exists():
            files[f"render_{side}"] = f.name
    step = out_dir / f"{name}.step"
    r = subprocess.run([KICAD_CLI, "pcb", "export", "step", "--force", "--no-dnp", "--subst-models", "-o", str(step),
                        str(pcb)], capture_output=True, text=True)
    if r.returncode == 0 and step.exists():
        files["step"] = step.name
    return files
