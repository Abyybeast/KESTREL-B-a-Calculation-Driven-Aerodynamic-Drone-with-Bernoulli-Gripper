"""Read KiCad library data: flattened symbols, pin positions, footprint courtyards.

Library folders come from KICAD9_SYMBOL_DIR / KICAD9_FOOTPRINT_DIR (KiCad's own variables)
or the Linux package defaults.
"""

from __future__ import annotations

import copy
import functools
import math
import os
from dataclasses import dataclass
from pathlib import Path

from . import sexp
from .sexp import Q


def symbol_dir() -> Path:
    return Path(os.environ.get("KICAD9_SYMBOL_DIR", "/usr/share/kicad/symbols"))


def footprint_dir() -> Path:
    return Path(os.environ.get("KICAD9_FOOTPRINT_DIR", "/usr/share/kicad/footprints"))


def available() -> bool:
    return symbol_dir().is_dir() and footprint_dir().is_dir()


@functools.lru_cache(maxsize=None)
def _library(lib: str) -> dict[str, list]:
    tree = sexp.parse((symbol_dir() / f"{lib}.kicad_sym").read_text(encoding="utf-8"))
    return {str(s[1]): s for s in sexp.find_all(tree, "symbol")}


def _flatten(lib: str, name: str) -> list:
    syms = _library(lib)
    if name not in syms:
        raise KeyError(f"symbol {lib}:{name} not found")
    own = copy.deepcopy(syms[name])
    ext = sexp.find(own, "extends")
    if ext is None:
        return own
    parent = _flatten(lib, str(ext[1]))
    pname = str(parent[1])
    out = [x for x in parent if not (isinstance(x, list) and x and x[0] in ("property",))]
    out[1] = Q(name)
    for x in out:
        if isinstance(x, list) and x and x[0] == "symbol":
            x[1] = Q(str(x[1]).replace(pname, name, 1))
    props = {str(p[1]): p for p in sexp.find_all(parent, "property")}
    props.update({str(p[1]): p for p in sexp.find_all(own, "property")})
    idx = next(i for i, x in enumerate(out) if isinstance(x, list) and x and x[0] == "symbol")
    for p in reversed(list(props.values())):
        out.insert(idx, p)
    return out


@functools.lru_cache(maxsize=None)
def symbol(lib_id: str) -> list:
    """Flattened library symbol, named ``Lib:Name`` as a schematic's lib_symbols section wants it."""
    lib, name = lib_id.split(":", 1)
    s = _flatten(lib, name)
    s[1] = Q(lib_id)
    return s


@dataclass(frozen=True)
class Pin:
    number: str
    name: str
    etype: str
    x: float          # connection point, symbol coordinates (y up) [mm]
    y: float
    angle: float      # direction from the connection point into the body
    length: float
    hidden: bool
    unit: int
    alternates: tuple[str, ...]

    def outward(self) -> tuple[float, float]:
        """Unit vector away from the body, schematic coordinates (y down)."""
        a = math.radians(self.angle + 180.0)
        return round(math.cos(a)), -round(math.sin(a))


@functools.lru_cache(maxsize=None)
def pins(lib_id: str) -> tuple[Pin, ...]:
    out = []
    for sub in sexp.find_all(symbol(lib_id), "symbol"):
        parts = str(sub[1]).rsplit("_", 2)
        unit = int(parts[-2]) if len(parts) >= 3 and parts[-2].isdigit() else 0
        if len(parts) >= 3 and parts[-1] == "2":
            continue  # De Morgan alternate body
        for p in sexp.find_all(sub, "pin"):
            at = sexp.find(p, "at")
            hide = sexp.find(p, "hide")
            hidden = "hide" in p[1:3] or (hide is not None and (len(hide) < 2 or hide[1] == "yes"))
            out.append(Pin(number=str(sexp.find(p, "number")[1]), name=str(sexp.find(p, "name")[1]),
                           etype=str(p[1]), x=float(at[1]), y=float(at[2]), angle=float(at[3]) if len(at) > 3 else 0.0,
                           length=float(sexp.find(p, "length")[1]), hidden=hidden, unit=unit,
                           alternates=tuple(str(a[1]) for a in sexp.find_all(p, "alternate"))))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def body_bbox(lib_id: str) -> tuple[float, float, float, float]:
    """(xmin, ymin, xmax, ymax) of graphics and pins in symbol coordinates (y up)."""
    xs, ys = [], []
    for e in sexp.walk(symbol(lib_id)):
        if e and e[0] in ("start", "end", "xy", "center", "mid") and len(e) >= 3:
            try:
                xs.append(float(e[1]))
                ys.append(float(e[2]))
            except ValueError:
                pass
    for p in pins(lib_id):
        xs.append(p.x)
        ys.append(p.y)
    return min(xs), min(ys), max(xs), max(ys)


def property_value(lib_id: str, key: str) -> str:
    p = next((p for p in sexp.find_all(symbol(lib_id), "property") if str(p[1]) == key), None)
    return str(p[2]) if p is not None else ""


# ------------------------------------------------------------------------- footprints
@functools.lru_cache(maxsize=None)
def footprint_tree(fp_id: str) -> list:
    lib, name = fp_id.split(":", 1)
    return sexp.parse((footprint_dir() / f"{lib}.pretty" / f"{name}.kicad_mod").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def courtyard(fp_id: str) -> tuple[float, float, float, float]:
    """(xmin, ymin, xmax, ymax) of the front courtyard [mm], footprint coordinates; falls back to the pads."""
    xs, ys = [], []
    tree = footprint_tree(fp_id)
    for g in tree:
        if not (isinstance(g, list) and g and str(g[0]).startswith("fp_")):
            continue
        layer = sexp.find(g, "layer")
        if layer is None or str(layer[1]) not in ("F.CrtYd", "B.CrtYd"):
            continue
        if g[0] == "fp_circle":
            c, e = sexp.find(g, "center"), sexp.find(g, "end")
            r = math.hypot(float(e[1]) - float(c[1]), float(e[2]) - float(c[2]))
            xs += [float(c[1]) - r, float(c[1]) + r]
            ys += [float(c[2]) - r, float(c[2]) + r]
            continue
        for e in sexp.walk(g):
            if e and e[0] in ("start", "end", "xy", "mid") and len(e) >= 3:
                xs.append(float(e[1]))
                ys.append(float(e[2]))
    if not xs:
        for p in sexp.find_all(tree, "pad"):
            at, size = sexp.find(p, "at"), sexp.find(p, "size")
            x, y, w, h = float(at[1]), float(at[2]), float(size[1]), float(size[2])
            xs += [x - w / 2, x + w / 2]
            ys += [y - h / 2, y + h / 2]
    return min(xs), min(ys), max(xs), max(ys)


def courtyard_area(fp_id: str) -> float:
    x0, y0, x1, y1 = courtyard(fp_id)
    return (x1 - x0) * (y1 - y0) * 1e-6  # [m^2]


@functools.lru_cache(maxsize=None)
def is_through_hole(fp_id: str) -> bool:
    """Footprint attribute through_hole (thermal vias inside an SMD pad do not count)."""
    attr = sexp.find(footprint_tree(fp_id), "attr")
    return attr is not None and "through_hole" in attr


@dataclass(frozen=True)
class Pad:
    number: str
    kind: str          # smd, thru_hole, np_thru_hole, connect
    x: float           # footprint coordinates (y down) [mm]
    y: float
    w: float
    h: float
    angle: float
    layers: tuple[str, ...]

    @property
    def copper(self) -> bool:
        return any(l.endswith(".Cu") for l in self.layers)


@functools.lru_cache(maxsize=None)
def pads(fp_id: str) -> tuple[Pad, ...]:
    out = []
    for p in sexp.find_all(footprint_tree(fp_id), "pad"):
        at, size, layers = sexp.find(p, "at"), sexp.find(p, "size"), sexp.find(p, "layers")
        out.append(Pad(number=str(p[1]), kind=str(p[2]), x=float(at[1]), y=float(at[2]),
                       angle=float(at[3]) if len(at) > 3 else 0.0, w=float(size[1]), h=float(size[2]),
                       layers=tuple(str(l) for l in layers[1:]) if layers else ()))
    return tuple(out)


def both_sides(fp_id: str) -> bool:
    """True when the footprint occupies both board sides (holes, through-hole or shell pins)."""
    return any(p.kind in ("thru_hole", "np_thru_hole") for p in pads(fp_id))


def fp_attrs(fp_id: str) -> set[str]:
    """Tokens of the footprint's (attr ...) list: smd, through_hole, exclude_from_bom, board_only ..."""
    attr = sexp.find(footprint_tree(fp_id), "attr")
    return set(str(a) for a in attr[1:]) if attr is not None else set()
