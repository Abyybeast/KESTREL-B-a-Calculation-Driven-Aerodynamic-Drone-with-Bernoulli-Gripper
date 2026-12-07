"""Segment-by-segment aerodynamics of an arm (PLAN 3a): the blade arm is cut into straight segments, each a
slender body of its local section.

Every segment is a slender body in cross-flow (independence principle): only the velocity component
normal to its axis loads it,

    V_n = V - (V . a) a,        dD/ds = 1/2 rho |V_n|^2 c_dl(alpha)   along V_n,

where a is the segment axis and c_dl the drag area per unit length [m] of its section at the angle alpha
between the section's deep direction and V_n:

    rod      c_dl = 1.1 d                                    (subcritical cylinder; the iteration-1 seed arm)
    airfoil  c_dl = c (c_d0 cos^2 alpha + 1.2 sin^2 alpha)   (c_d0 = 2 C_f (1 + 2 t/c + 60 (t/c)^4), Hoerner;
                                                              1.2 broadside, as fairing.CD_FAIRING_CROSSFLOW)

In a vertical stream this is the classic cross-flow law: the download per length is
1/2 rho V^2 sin^3(phi) c_dl for a segment at phi to the vertical.

Download: each segment is cut again into pieces; a piece sees the slipstream of the rotor above it,
V(rho, z) = v_i(rho) (1 + z / sqrt(z^2 + R^2)), rho = distance from the rotor axis (no slipstream outside
rho > R), z = depth below the disk.

Deep direction (how the section is turned): the projection of the vertical onto the plane normal to the
segment, so a blade points its chord into the rotor stream.  A vertical segment uses the arm's x axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kestrel.m3_aero import fairing as fr


@dataclass(frozen=True)
class Section:
    """Aerodynamic section of a segment: 'deep' along the vertical-ish direction normal to the segment axis
    (blade chord), 'thin' across it; for a rod both are the diameter."""
    kind: str        # "rod" or "airfoil"
    A: float         # area [m^2] (for the record)
    I_min: float     # weakest second moment [m^4] (for the record)
    deep: float      # [m]
    thin: float      # [m]
    label: str


CD_ROD = fr.CD_TUBE
CD_AIRFOIL_90 = fr.CD_FAIRING_CROSSFLOW


def deep_direction(axis: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0]),
                   fallback: np.ndarray = np.array([1.0, 0.0, 0.0])) -> np.ndarray:
    """Unit vector normal to the member axis, as close to 'up' as possible."""
    a = axis / np.linalg.norm(axis)
    d = up - np.dot(up, a) * a
    n = np.linalg.norm(d)
    if n < 1e-9:
        d = fallback - np.dot(fallback, a) * a
        n = np.linalg.norm(d)
    return d / n


def section_cdl(sec: Section, cos_alpha: float, V_n: float, nu: float) -> float:
    """Drag area per unit length [m] at angle alpha between the deep direction and the normal flow."""
    ca = min(abs(cos_alpha), 1.0)
    sa = math.sqrt(max(0.0, 1.0 - ca * ca))
    if sec.kind == "rod":
        return CD_ROD * sec.deep
    if sec.kind == "airfoil":
        c, tc = sec.deep, sec.thin / sec.deep
        cd0 = fr.naca_cd_thickness(tc, max(V_n, 0.1), c, nu) * tc   # on chord
        return c * (cd0 * ca * ca + CD_AIRFOIL_90 * sa * sa)
    raise ValueError(sec.kind)


def member_force(p0: np.ndarray, p1: np.ndarray, sec: Section, V: np.ndarray, rho: float, nu: float,
                 deep: np.ndarray | None = None) -> np.ndarray:
    """Aerodynamic force [N] on a straight member in a uniform stream V (vector, m/s)."""
    d = p1 - p0
    L = float(np.linalg.norm(d))
    a = d / L
    Vn = V - np.dot(V, a) * a
    vn = float(np.linalg.norm(Vn))
    if vn < 1e-12:
        return np.zeros(3)
    dp = deep_direction(a) if deep is None else deep
    cdl = section_cdl(sec, float(np.dot(dp, Vn) / vn), vn, nu)
    return 0.5 * rho * vn * cdl * L * Vn


def slipstream_speed(rho_r: np.ndarray, z_below: np.ndarray, R: float, r_vi: np.ndarray, v_i: np.ndarray) -> np.ndarray:
    """Downwash speed at radius rho_r from the rotor axis, z_below under the disk (0 outside the disk)."""
    rho_r = np.asarray(rho_r, float)
    z = np.maximum(np.asarray(z_below, float), 0.0)
    # no stream inside the first BEMT station (hub and motor wake) or outside the disk
    v = np.interp(rho_r, r_vi, v_i, left=0.0, right=0.0) * (1.0 + z / np.sqrt(z * z + R * R))
    return np.where(rho_r <= R, v, 0.0)


def blade_segments(x: np.ndarray, c: np.ndarray, tc: float) -> tuple[np.ndarray, np.ndarray, list[Section]]:
    """A blade arm (chord c(x) vertical, leading edge at z = 0) as straight segments: nodes on the mid-chord
    line (x, 0, -c/2), one segment per interval with the airfoil section at its mid-length."""
    x = np.asarray(x, float)
    c = np.asarray(c, float)
    nodes = np.column_stack([x, np.zeros_like(x), -c / 2])
    members = np.column_stack([np.arange(len(x) - 1), np.arange(1, len(x))])
    cm = 0.5 * (c[1:] + c[:-1])
    secs = [Section("airfoil", 0.0, 0.0, float(ck), float(tc * ck), f"NACA 00{round(tc * 100):02d} c{ck * 1e3:.0f}")
            for ck in cm]
    return nodes, members, secs


def download(nodes: np.ndarray, members: np.ndarray, secs: list[Section], rotor_xy: tuple[float, float],
             z_disk: float, R: float, r_vi: np.ndarray, v_i: np.ndarray, rho: float, nu: float,
             n_seg: int = 24) -> tuple[float, np.ndarray]:
    """Total download [N] of one arm under its rotor, and per segment.  nodes in the arm frame (x along the
    arm, z up); the rotor axis is vertical through rotor_xy; the disk is at height z_disk."""
    per = np.zeros(len(members))
    s = (np.arange(n_seg) + 0.5) / n_seg
    for i, (ia, ib) in enumerate(members):
        p0, p1 = nodes[ia], nodes[ib]
        pts = p0 + np.outer(s, p1 - p0)
        rr = np.hypot(pts[:, 0] - rotor_xy[0], pts[:, 1] - rotor_xy[1])
        V = slipstream_speed(rr, z_disk - pts[:, 2], R, r_vi, v_i)
        L = float(np.linalg.norm(p1 - p0))
        a = (p1 - p0) / L
        dp = deep_direction(a)
        f = 0.0
        for Vk in V:
            if Vk <= 0.0:
                continue
            Vvec = np.array([0.0, 0.0, -Vk])
            Vn = Vvec - np.dot(Vvec, a) * a
            vn = float(np.linalg.norm(Vn))
            if vn < 1e-12:
                continue
            cdl = section_cdl(secs[i], float(np.dot(dp, Vn) / vn), vn, nu)
            f += -0.5 * rho * vn * cdl * (L / n_seg) * Vn[2]   # downward force counted positive
        per[i] = f
    return float(per.sum()), per


def exposed_fraction(x0: float, x1: float, x_min: float) -> float:
    """Share of a straight member from x0 to x1 (arm axis) that lies at x >= x_min."""
    lo, hi = min(x0, x1), max(x0, x1)
    if lo >= x_min:
        return 1.0
    if hi <= x_min:
        return 0.0
    return (hi - x_min) / (hi - lo)


def drag_area(nodes: np.ndarray, members: np.ndarray, secs: list[Section], u: np.ndarray, rho: float, nu: float,
              V: float, x_min: float = -math.inf) -> float:
    """Drag area D/q [m^2] of one arm in a uniform stream of speed V along the unit vector u (arm frame);
    only the length outboard of x_min counts (a body in front of the root shields the rest)."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    Vvec = V * u
    D = 0.0
    for i, (ia, ib) in enumerate(members):
        f = exposed_fraction(float(nodes[ia][0]), float(nodes[ib][0]), x_min)
        if f > 0.0:
            D += f * float(np.dot(member_force(nodes[ia], nodes[ib], secs[i], Vvec, rho, nu), u))
    return D / (0.5 * rho * V * V)


def forward_drag_area(nodes: np.ndarray, members: np.ndarray, secs: list[Section], psi: float, rho: float,
                      nu: float, V: float, x_min: float = -math.inf) -> float:
    """Drag area D/q [m^2] of one arm in a horizontal stream at angle psi to the arm axis (in plan)."""
    return drag_area(nodes, members, secs, np.array([math.cos(psi), math.sin(psi), 0.0]), rho, nu, V, x_min)
