"""Write a KiCad 9 schematic (.kicad_sch) from a ``boards.Board``.

One flat sheet.  Each symbol sits at rotation 0 on the 2.54 mm grid; every connected pin gets a
2.54 mm wire stub and a local net label pointing away from the body, unused pins a no-connect
flag.  Nets that feed power inputs but have no power output get a PWR_FLAG, so ERC checks the
real drivers.  UUIDs are derived from the board name and references, so a regenerated file only
differs where the design changed.
"""

from __future__ import annotations

import datetime as _dt
import uuid as _uuid
from dataclasses import dataclass

from . import kicad_lib as kl
from . import sexp
from .boards import Board, Comp, expand_hidden
from .sexp import Q

GRID = 2.54
STUB = 2.54
CHAR_W = 1.1          # [mm] average glyph advance of the 1.27 mm font (layout estimate only)
FONT = ["font", ["size", 1.27, 1.27]]
PAPERS = [("A4", 297.0, 210.0), ("A3", 420.0, 297.0), ("A2", 594.0, 420.0), ("A1", 841.0, 594.0),
          ("A0", 1189.0, 841.0)]
MARGIN, TITLE_H, GAP = 15.24, 40.64, 5.08
BLOCK_TITLES = {
    "battery": "Battery input, reverse-surge TVS, battery current and voltage sense",
    "bec": "5 V buck converter (BEC) and power LED",
    "grip": "Gripper channel: fuse, current sense, high-side load switch",
    "conn": "Connectors to the flight controller",
    "holes": "Mounting holes (30.5 mm stack)",
    "mcu": "STM32H743 MCU", "mcu_dec": "MCU decoupling, reset and boot",
    "xtal": "8 MHz HSE crystal", "imu": "IMU (BMI088, SPI1) and sensor supply",
    "baro": "Barometer (MS5611, I2C2)", "i2c": "I2C pull-ups", "power": "5 V OR-ing and 3.3 V regulator",
    "usb": "USB device port (JST-GH 4)", "sd": "microSD (SDMMC1, 4-bit)", "adc": "Battery / gripper sense anti-alias filters",
    "ui": "Status LEDs and boot button", "pwr_flags": "ERC power flags",
}


def _uid(*parts: str) -> str:
    return str(_uuid.uuid5(_uuid.NAMESPACE_URL, "kestrel-b/" + "/".join(parts)))


def _g(v: float) -> float:
    return round(round(v / GRID) * GRID, 4)


@dataclass
class _Placed:
    comp: Comp
    x: float = 0.0           # symbol origin, sheet coordinates (y down) [mm]
    y: float = 0.0
    ext: tuple = (0.0, 0.0, 0.0, 0.0)   # extents relative to the origin incl. labels and texts


def _pin_nets(c: Comp) -> list[tuple[kl.Pin, str | None]]:
    """Visible pins with their net (None = no-connect).  Raises on an unmapped pin."""
    out = []
    for p in kl.pins(c.symbol):
        if p.hidden:
            continue
        if p.number in c.pins:
            out.append((p, c.pins[p.number]))
        elif p.etype == "no_connect":
            continue
        elif c.nc_rest:
            out.append((p, None))
        else:
            raise ValueError(f"{c.ref} ({c.symbol}): pin {p.number} {p.name} has no net in boards.py")
    unknown = set(c.pins) - {p.number for p in kl.pins(c.symbol)}
    if unknown:
        raise ValueError(f"{c.ref} ({c.symbol}): pins {sorted(unknown)} do not exist in the symbol")
    return out


def _extents(c: Comp) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = kl.body_bbox(c.symbol)
    xs, ys = [x0 - 2.54, x1 + 2.54], [-y1 - 2.54, -y0 + 2.54]
    for p, net in (_pin_nets(c) if kl.pins(c.symbol) else []):
        px, py = p.x, -p.y
        xs.append(px)
        ys.append(py)
        if net is not None:
            dx, dy = p.outward()
            L = STUB + len(net) * CHAR_W + 1.5
            xs.append(px + dx * L)
            ys.append(py + dy * L)
    return min(xs) - 1.27, min(ys) - 5.08, max(xs) + 1.27, max(ys) + 5.08   # room for Reference / Value


def power_flags(b: Board) -> list[Comp]:
    """PWR_FLAG for each net that has a power input pin and no power output pin."""
    kinds: dict[str, set[str]] = {}
    for c in b.comps:
        if not c.symbol:
            continue
        et = {p.number: p.etype for p in kl.pins(c.symbol)}
        for num, net in expand_hidden(c).items():
            if net:
                kinds.setdefault(net, set()).add(et.get(num, ""))
    nets = sorted(n for n, k in kinds.items() if "power_in" in k and "power_out" not in k)
    return [Comp(f"#FLG{k + 1:02d}", "power:PWR_FLAG", "", "PWR_FLAG", {"1": n}, block="pwr_flags")
            for k, n in enumerate(nets)]


def _layout(b: Board, comps: list[Comp]) -> tuple[list[_Placed], list[tuple], tuple[str, float, float]]:
    """Shelf packing: components in rows inside their block, blocks in rows on the sheet."""
    blocks: dict[str, list[_Placed]] = {}
    for c in comps:
        blocks.setdefault(c.block or "misc", []).append(_Placed(c, ext=_extents(c)))
    # block boxes (relative layout)
    boxes = []
    for name, items in blocks.items():
        notes = b.block_notes.get(name, [])
        width_max = max([130.0] + [p.ext[2] - p.ext[0] for p in items] + [len(t) * CHAR_W for t in notes])
        x = y = row_h = 0.0
        w_used = 0.0
        for p in items:
            w, h = p.ext[2] - p.ext[0], p.ext[3] - p.ext[1]
            if x > 0 and x + w > width_max:
                x, y, row_h = 0.0, y + row_h + GAP, 0.0
            p.x, p.y = x - p.ext[0], y - p.ext[1]
            x += w + GAP
            row_h = max(row_h, h)
            w_used = max(w_used, x - GAP)
        w_used = max([w_used] + [len(t) * CHAR_W for t in notes])
        boxes.append((name, items, w_used, y + row_h + 2.0 * len(notes) + (1.27 if notes else 0.0)))
    for paper, W, H in PAPERS:
        usable_w, usable_h = W - 2 * MARGIN, H - MARGIN - TITLE_H
        x = y = row_h = 0.0
        pos = []
        ok = True
        for name, items, w, h in boxes:
            bw, bh = w + 2 * GAP, h + 2 * GAP + 5.08
            if x > 0 and x + bw > usable_w:
                x, y, row_h = 0.0, y + row_h + GAP, 0.0
            if bw > usable_w or y + bh > usable_h:
                ok = False
                break
            pos.append((name, items, x, y, bw, bh))
            x += bw + GAP
            row_h = max(row_h, bh)
        if ok:
            break
    else:
        raise ValueError(f"{b.name}: schematic does not fit on A0")
    placed, frames = [], []
    for name, items, bx, by, bw, bh in pos:
        ox, oy = MARGIN + bx, MARGIN + by
        frames.append((name, ox, oy, bw, bh))
        for p in items:
            p.x, p.y = _g(ox + GAP + p.x), _g(oy + GAP + 5.08 + p.y)
            placed.append(p)
    return placed, frames, (paper, W, H)


def _label(net: str, x: float, y: float, dx: int, dy: int, key: str) -> list:
    ang, just = {(1, 0): (0, "left"), (-1, 0): (180, "right"), (0, -1): (90, "left"), (0, 1): (270, "right")}[(dx, dy)]
    return ["label", Q(net), ["at", x, y, ang], ["fields_autoplaced", "yes"],
            ["effects", FONT, ["justify", just, "bottom"]], ["uuid", Q(_uid(key, "label"))]]


def _symbol_instance(b: Board, p: _Placed, root: str) -> list:
    c = p.comp
    lib = kl.symbol(c.symbol)
    flags = {k: (sexp.find(lib, k) or [k, "yes"])[1] for k in ("in_bom", "on_board", "exclude_from_sim")}
    if c.footprint and "exclude_from_bom" in kl.fp_attrs(c.footprint):
        flags["in_bom"] = "no"           # bare pads (wire pads, holes) are not bought parts
    x0, y0, x1, y1 = p.ext
    ds = c.fields.get("Datasheet") or kl.property_value(c.symbol, "Datasheet") or "~"
    props = [("Reference", c.ref, p.x + x0 + 1.27, p.y + y0 + 2.54, False),
             ("Value", c.value, p.x + x0 + 1.27, p.y + y1 - 1.27, False),
             ("Footprint", c.footprint, p.x, p.y, True),
             ("Datasheet", ds, p.x, p.y, True),
             ("Description", kl.property_value(c.symbol, "Description"), p.x, p.y, True)]
    props += [(k, v, p.x, p.y, True) for k, v in c.fields.items() if k != "Datasheet" and v]
    if c.ref.startswith("#"):
        props[0] = ("Reference", c.ref, p.x, p.y, True)
    out = ["symbol", ["lib_id", Q(c.symbol)], ["at", p.x, p.y, 0], ["unit", 1],
           ["exclude_from_sim", flags["exclude_from_sim"]], ["in_bom", flags["in_bom"]],
           ["on_board", flags["on_board"]], ["dnp", "no"], ["uuid", Q(_uid(b.name, c.ref))]]
    for k, v, x, y, hide in props:
        eff = ["effects", FONT, ["justify", "left"]] + ([["hide", "yes"]] if hide else [])
        out.append(["property", Q(k), Q(str(v)), ["at", round(x, 4), round(y, 4), 0], eff])
    for pin in kl.pins(c.symbol):
        out.append(["pin", Q(pin.number), ["uuid", Q(_uid(b.name, c.ref, "pin", pin.number))]])
    out.append(["instances", ["project", Q(b.name), ["path", Q("/" + root), ["reference", Q(c.ref)], ["unit", 1]]]])
    return out


def build(b: Board, rev: str = "", comments: tuple[str, ...] = ()) -> tuple[str, dict]:
    """Return the schematic text and a map ``ref -> symbol uuid`` (footprint paths on the board)."""
    comps = list(b.comps) + power_flags(b)
    placed, frames, (paper, W, H) = _layout(b, comps)
    root = _uid(b.name, "root")
    used = []
    for c in comps:
        if c.symbol not in used:
            used.append(c.symbol)
    tb = ["title_block", ["title", Q(b.title)], ["date", Q(_dt.date.today().isoformat())], ["rev", Q(rev)],
          ["company", Q("KESTREL-B")]]
    for k, txt in enumerate(comments[:9], 1):
        tb.append(["comment", k, Q(txt)])
    doc = ["kicad_sch", ["version", 20250114], ["generator", Q("kestrel_m9")], ["generator_version", Q("9.0")],
           ["uuid", Q(root)], ["paper", Q(paper)], tb, ["lib_symbols"] + [kl.symbol(s) for s in used]]
    for name, x, y, w, h in frames:
        doc.append(["rectangle", ["start", round(x, 2), round(y, 2)], ["end", round(x + w, 2), round(y + h, 2)],
                    ["stroke", ["width", 0], ["type", "dash"]], ["fill", ["type", "none"]],
                    ["uuid", Q(_uid(b.name, "frame", name))]])
        title = BLOCK_TITLES.get(name, name.replace("_", " "))
        doc.append(["text", Q(title), ["exclude_from_sim", "no"], ["at", round(x + 1.27, 2), round(y + 3.81, 2), 0],
                    ["effects", ["font", ["size", 1.8, 1.8], ["bold", "yes"]], ["justify", "left", "bottom"]],
                    ["uuid", Q(_uid(b.name, "title", name))]])
        for k, line in enumerate(b.block_notes.get(name, [])):
            doc.append(["text", Q(line), ["exclude_from_sim", "no"],
                        ["at", round(x + 1.27, 2), round(y + h - 1.27 - 2.0 * (len(b.block_notes[name]) - 1 - k), 2), 0],
                        ["effects", ["font", ["size", 1.27, 1.27], ["italic", "yes"]], ["justify", "left", "bottom"]],
                        ["uuid", Q(_uid(b.name, "note", name, str(k)))]])
    for p in placed:
        c = p.comp
        if c.symbol and kl.pins(c.symbol):
            for pin, net in _pin_nets(c):
                px, py = round(p.x + pin.x, 4), round(p.y - pin.y, 4)
                key = f"{b.name}/{c.ref}/{pin.number}"
                if net is None:
                    doc.append(["no_connect", ["at", px, py], ["uuid", Q(_uid(key, "nc"))]])
                    continue
                dx, dy = pin.outward()
                ex, ey = round(px + dx * STUB, 4), round(py + dy * STUB, 4)
                doc.append(["wire", ["pts", ["xy", px, py], ["xy", ex, ey]], ["stroke", ["width", 0], ["type", "default"]],
                            ["uuid", Q(_uid(key, "wire"))]])
                doc.append(_label(net, ex, ey, dx, dy, key))
        doc.append(_symbol_instance(b, p, root))
    doc += [["sheet_instances", ["path", Q("/"), ["page", Q("1")]]], ["embedded_fonts", "no"]]
    paths = {p.comp.ref: _uid(b.name, p.comp.ref) for p in placed}
    return sexp.dumps(doc) + "\n", paths
