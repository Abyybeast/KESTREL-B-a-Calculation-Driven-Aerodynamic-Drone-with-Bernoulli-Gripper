"""Greedy placement of the board footprints (pure Python + numpy, no KiCad needed).

Board coordinates: origin at the board centre, x right, y down, millimetres (KiCad convention).
Each footprint is reduced to its courtyard rectangle inflated by half the courtyard gap; a
position is valid when the rectangle lies inside the board less the edge margin and overlaps
no rectangle already placed on the same side (through-hole parts and holes block both sides).

Order: fixed parts (stack holes), edge parts (connectors, wire pads; each edge slot holds what
fits between two stack holes), free parts by courtyard area, then parts anchored to a pad of a
placed part (decoupling next to its pin).  Each part
takes the free grid position closest to its anchor over four rotations; of rotations that place
it equally well, a part with an ``orient`` hint takes the one that puts its named pad nearest
the pad it connects to (a series power part with its source side towards the source).  When a part does not
fit, the board grows in steps up to ``side_max`` and placement restarts; parts that still do
not fit are reported, never squeezed.

Rotation follows KiCad: for a bottom-side part the footprint is first mirrored in y (what
pcbnew's left-right flip followed by SetOrientation gives), then rotated counter-clockwise on
screen by ``rot`` degrees: (x, y) -> (x cos + y sin, -x sin + y cos).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import kicad_lib as kl
from .boards import Board

EDGE_NORMAL = {"top": (0.0, -1.0), "bottom": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}


def rotate(x: float, y: float, rot: float, side: str = "F") -> tuple[float, float]:
    if side == "B":
        y = -y
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    return x * c + y * s, -x * s + y * c


def rect_at(cy: tuple, rot: float, side: str) -> tuple[float, float, float, float]:
    pts = [rotate(x, y, rot, side) for x in (cy[0], cy[2]) for y in (cy[1], cy[3])]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


@dataclass
class Item:
    ref: str
    footprint: str
    side: str
    anchor: tuple
    block: str
    fixed_xy: Optional[tuple]
    courtyard: tuple                 # footprint coordinates [mm]
    pads: dict                       # number -> (x, y) footprint coordinates [mm]
    both: bool
    single_pad_long_axis: Optional[float] = None   # rotation [deg] that puts a lone pad's long side along x
    orient: tuple = ()               # (own pad, ref, pad): tie-break between equally good rotations
    x: float = 0.0
    y: float = 0.0
    rot: float = 0.0
    placed: bool = False

    def pad_world(self, num: str) -> tuple[float, float]:
        px, py = self.pads[num]
        dx, dy = rotate(px, py, self.rot, self.side)
        return self.x + dx, self.y + dy


@dataclass
class Result:
    side: float                      # board side [mm]
    items: list[Item]
    unplaced: list[str] = field(default_factory=list)
    grew: int = 0


def items_from(b: Board) -> list[Item]:
    out = []
    for c in b.comps:
        ps = kl.pads(c.footprint)
        cop = [p for p in ps if p.copper and p.number]
        lone = None
        if len(cop) == 1:
            p = cop[0]
            lone = 0.0 if p.w >= p.h else 90.0
        fx = None if c.fixed_xy is None else (c.fixed_xy[0] * 1e3, c.fixed_xy[1] * 1e3)
        out.append(Item(c.ref, c.footprint, c.side, c.anchor, c.block, fx, kl.courtyard(c.footprint),
                        {p.number: (p.x, p.y) for p in ps if p.number}, kl.both_sides(c.footprint), lone,
                        tuple(c.orient)))
    return out


def _edge_rotation(it: Item, edge: str) -> float:
    """Rotation that points the part's mating side (or a lone pad's long axis) along the edge normal."""
    nx, ny = EDGE_NORMAL[edge]
    if it.single_pad_long_axis is not None:
        return (it.single_pad_long_axis + (0.0 if nx != 0 else 90.0)) % 180.0
    num = [v for k, v in it.pads.items() if k.isdigit() or k[:1] in "AB" and k[1:].isdigit()]
    if not num:
        return 0.0
    pcx, pcy = sum(p[0] for p in num) / len(num), sum(p[1] for p in num) / len(num)
    cx, cy = (it.courtyard[0] + it.courtyard[2]) / 2, (it.courtyard[1] + it.courtyard[3]) / 2
    best, err = 0.0, 1e9
    for rot in (0.0, 90.0, 180.0, 270.0):
        vx, vy = rotate(cx - pcx, cy - pcy, rot, it.side)
        n = math.hypot(vx, vy) or 1.0
        e = -(vx * nx + vy * ny) / n
        if e < err - 1e-9:
            best, err = rot, e
    return best


def _orient_distance(it: Item, by_ref: dict, x: float, y: float, rot: float) -> float:
    """Distance from the part's ``orient`` pad (at x, y, rot) to the pad it should face; 0 without a hint."""
    if not it.orient:
        return 0.0
    own, ref, num = it.orient
    tgt = by_ref.get(ref)
    if tgt is None or not tgt.placed or own not in it.pads or num not in tgt.pads:
        return 0.0
    dx, dy = rotate(*it.pads[own], rot, it.side)
    tx, ty = tgt.pad_world(num)
    return math.hypot(x + dx - tx, y + dy - ty)


def place(b: Board, side0: float, side_max: float, edge_margin: float, gap: float, step: float = 0.25,
          grow: float = 1.0) -> Result:
    """Place all parts of ``b``; sides in mm."""
    base = items_from(b)
    side = side0
    grew = 0
    while True:
        res = _attempt(base, side, edge_margin, gap, step)
        if not res or side + 1e-9 >= side_max:
            items = [it for it in base]
            unplaced = [it.ref for it in items if not it.placed]
            return Result(side, items, unplaced, grew)
        side = min(side_max, side + grow)
        grew += 1


def _attempt(items: list[Item], side: float, margin: float, gap: float, step: float,
             big_area: float = math.inf) -> list[str]:
    for it in items:
        it.placed = False
    h = side / 2.0
    lim = h - margin
    g = np.arange(-lim, lim + 1e-9, step)
    GX, GY = np.meshgrid(g, g)
    GX, GY = GX.ravel(), GY.ravel()
    occ = {"F": [], "B": []}

    def free_mask(r):
        x0, y0, x1, y1 = r[0] - gap / 2, r[1] - gap / 2, r[2] + gap / 2, r[3] + gap / 2
        ok = (GX + x0 >= -lim) & (GX + x1 <= lim) & (GY + y0 >= -lim) & (GY + y1 <= lim)
        for s in sides:
            if occ[s]:
                o = np.asarray(occ[s])
                ov = ((GX[:, None] + x0 < o[None, :, 2]) & (GX[:, None] + x1 > o[None, :, 0]) &
                      (GY[:, None] + y0 < o[None, :, 3]) & (GY[:, None] + y1 > o[None, :, 1]))
                ok &= ~ov.any(axis=1)
        return ok

    def commit(it, x, y, rot):
        it.x, it.y, it.rot, it.placed = float(x), float(y), float(rot), True
        r = rect_at(it.courtyard, rot, it.side)
        rr = (x + r[0] - gap / 2, y + r[1] - gap / 2, x + r[2] + gap / 2, y + r[3] + gap / 2)
        for s in (("F", "B") if it.both else (it.side,)):
            occ[s].append(rr)

    by_ref = {it.ref: it for it in items}

    def order(it):
        a = it.anchor[0]
        area = (it.courtyard[2] - it.courtyard[0]) * (it.courtyard[3] - it.courtyard[1])
        if it.fixed_xy is not None:
            rank = 0
        elif a == "xy" and area >= big_area:
            rank = 1                                   # the large ICs claim their spot first
        else:
            rank = {"edge": 2, "xy": 3}.get(a, 4)
        return (rank, -area)

    failed = []
    for it in sorted(items, key=order):
        if it.fixed_xy is not None:
            commit(it, it.fixed_xy[0], it.fixed_xy[1], 0.0)
            continue
        kind = it.anchor[0]
        sides = ("F", "B") if it.both else (it.side,)
        if kind == "edge":
            nx, ny = EDGE_NORMAL[it.anchor[1]]
            rots = [_edge_rotation(it, it.anchor[1])]
            off = it.anchor[2] * h if len(it.anchor) > 2 else 0.0
            tx, ty = nx * h + (off if nx == 0 else 0.0), ny * h + (off if ny == 0 else 0.0)
            cost = lambda X, Y: np.abs((X - tx) * ny - (Y - ty) * nx) + 4.0 * np.abs((X - tx) * nx + (Y - ty) * ny)  # noqa: E731
        else:
            if kind == "pad":
                ref, num = it.anchor[1], it.anchor[2]
                tgt = by_ref[ref]
                tx, ty = tgt.pad_world(num) if tgt.placed and num in tgt.pads else (tgt.x, tgt.y)
            else:
                tx, ty = it.anchor[1] * h, it.anchor[2] * h
            rots = [0.0, 90.0, 180.0, 270.0]
            cost = lambda X, Y: np.hypot(X - tx, Y - ty)  # noqa: E731
        best = None
        for rot in rots:
            r = rect_at(it.courtyard, rot, it.side)
            m = free_mask(r)
            if not m.any():
                continue
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            c = np.where(m, cost(GX + cx, GY + cy), np.inf)
            k = int(np.argmin(c))
            tie = _orient_distance(it, by_ref, GX[k], GY[k], rot)
            if best is None or c[k] < best[0] - 1e-9 or (c[k] <= best[0] + 1e-9 and tie < best[4] - 1e-9):
                best = (c[k], GX[k], GY[k], rot, tie)
        if best is None:
            failed.append(it.ref)
            continue
        commit(it, best[1], best[2], best[3])
    return failed
