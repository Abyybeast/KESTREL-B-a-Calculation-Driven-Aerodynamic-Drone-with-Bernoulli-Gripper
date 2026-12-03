"""Canopy shape (PLAN 3b): lens dome, an oblate spheroid about the vertical axis.

Plan view: a circle of radius R on the hub axis.  The X frame is symmetric, so the dome is too, and its
drag is the same for flight in every direction.  Side view in any vertical plane through the axis: an
ellipse with semi-axes R (horizontal) and c (half-height), centred at z_center.  Every vertical cut
parallel to the flow is a similar ellipse with the same thickness ratio tau = c / R, so in every flight
direction the dome is a symmetric elliptic section of thickness ratio tau.

    volume       V   = 4/3 pi R^2 c
    wetted area  S   = 2 pi R^2 [1 + (1 - e^2)/e artanh e],  e^2 = 1 - c^2/R^2   (c < R, oblate)
                     = 2 pi R^2 [1 + c/(R e) arcsin e],      e^2 = 1 - R^2/c^2   (c > R)
                     = 4 pi R^2                                                  (c = R)
    frontal      A   = pi R c   (edgewise, any flight direction)
    plan         A_p = pi R^2

Drag in edgewise flow: Hoerner's streamlined-body relation on the frontal area, with the flow length
l = 2R and the equivalent diameter d = sqrt(4 A / pi) = 2 sqrt(R c):

    C_D = C_f [1 + 1.5 (d/l)^1.5 + 7 (d/l)^3] S / A,   C_f = 0.455 / (log10 Re_l)^2.58.

The dome sits level on the frame.  In forward flight the frame pitches by theta, so the dome meets the
flow at -theta; its lift (down-force) and induced drag are not in this zero-incidence relation.  The CFD
case canopy_arms_cruise (at theta_cruise) measures the whole force.

The contents (battery, hub box girder) are prisms.  A prism fits when its farthest plan corner, at its
highest or lowest level, lies inside the inner surface (semi-axes R - t, c - t) with the clearance added
to both coordinates.  The ellipse condition rises with both the plan radius and the height, so this
corner is the worst point of the prism.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

SHAPE = "lens_dome"


@dataclass
class Canopy:
    R: float                 # plan radius (equator) [m]
    c: float                 # half-height [m]
    t_shell: float = 1.2e-3
    z_center: float = 0.0    # body-frame z of the equator plane
    x_center: float = 0.0    # the dome is on the hub axis

    @classmethod
    def from_params(cls, p: dict) -> "Canopy":
        return cls(R=float(p["R"]), c=float(p["c"]), t_shell=float(p.get("t_shell", 1.2e-3)),
                   z_center=float(p.get("z_center", 0.0)), x_center=float(p.get("x_center", 0.0)))

    # --- overall sizes (the same names as the earlier body-of-revolution canopy) ---
    @property
    def L(self) -> float:
        return 2.0 * self.R

    @property
    def W(self) -> float:
        return 2.0 * self.R

    @property
    def H(self) -> float:
        return 2.0 * self.c

    @property
    def tau(self) -> float:
        """Thickness ratio of every vertical section parallel to the flow."""
        return self.c / self.R

    # --- shape ---------------------------------------------------------------
    def f(self, s):
        """Section scale along a horizontal line through the axis, s from the front (0..2R): the vertical
        cut there is an ellipse with semi-axes R f and c f."""
        u = 1.0 - np.asarray(s, dtype=float) / self.R
        return np.sqrt(np.clip(1.0 - u**2, 0.0, 1.0))

    def x_of_s(self, s):
        return self.x_center + self.R - np.asarray(s)

    def half_width_at_x(self, x):
        u = (np.asarray(x, dtype=float) - self.x_center) / self.R
        return self.R * np.sqrt(np.clip(1.0 - u**2, 0.0, 1.0))

    def radius_at_z(self, z):
        """Plan radius of the outer surface at body-frame height z (0 above and below the dome)."""
        v = (np.asarray(z, dtype=float) - self.z_center) / self.c
        return self.R * np.sqrt(np.clip(1.0 - v**2, 0.0, 1.0))

    def wall_radius(self, z0: float = 0.0, angle: float = 0.0) -> float:
        """Distance from the hub axis to the dome wall at height z0 (the same in every plan direction)."""
        return float(self.radius_at_z(z0))

    # --- meridian (pole to pole), for ring ribs -------------------------------
    def _meridian(self, n: int = 2001):
        phi = np.linspace(0.0, math.pi, n)          # 0 at the top pole, pi at the bottom pole
        r, z = self.R * np.sin(phi), self.c * np.cos(phi)
        ds = np.hypot(np.diff(r), np.diff(z))
        return phi, np.concatenate([[0.0], np.cumsum(ds)])

    @property
    def meridian_length(self) -> float:
        """Arc length pole to pole = half the perimeter of the R x c ellipse."""
        return float(self._meridian()[1][-1])

    def ring_at_arc(self, s):
        """(plan radius, z - z_center) of the outer surface at arc length s from the top pole."""
        phi, arc = self._meridian()
        p = np.interp(np.asarray(s, dtype=float), arc, phi)
        return self.R * np.sin(p), self.c * np.cos(p)

    def inner_radius_at(self, z_rel: float) -> float:
        """Plan radius of the inner skin surface (semi-axes R - t, c - t) at z_rel above the equator."""
        a, b = self.R - self.t_shell, self.c - self.t_shell
        return a * math.sqrt(max(1.0 - (z_rel / b) ** 2, 0.0)) if b > 0 else 0.0

    def rib_rings(self, spacing: float, n_ribs: int, depth: float) -> list[list[float]]:
        """Latitude ring ribs at arc k spacing from the top pole: [z above the equator, outer radius, inner
        radius] of each flat ring; the outer edge lies on the inner skin, the ring is depth wide."""
        out = []
        for k in range(1, int(n_ribs) + 1):
            z = float(self.ring_at_arc(k * spacing)[1])
            ro = self.inner_radius_at(z)
            out.append([z, ro, ro - depth])
        return out

    # --- areas, volume, drag ---------------------------------------------------
    @property
    def d_eq(self) -> float:
        return 2.0 * math.sqrt(self.R * self.c)

    @property
    def fineness(self) -> float:
        """Flow length / equivalent diameter = sqrt(R / c)."""
        return self.L / self.d_eq

    @property
    def A_front(self) -> float:
        return math.pi * self.R * self.c

    @property
    def A_plan(self) -> float:
        return math.pi * self.R**2

    @property
    def S_wet(self) -> float:
        R, c = self.R, self.c
        if abs(c - R) <= 1e-9 * R:
            return 4.0 * math.pi * R**2
        if c < R:
            e = math.sqrt(1.0 - (c / R) ** 2)
            return 2.0 * math.pi * R**2 * (1.0 + (1.0 - e**2) / e * math.atanh(e))
        e = math.sqrt(1.0 - (R / c) ** 2)
        return 2.0 * math.pi * R**2 * (1.0 + c / (R * e) * math.asin(e))

    @property
    def volume(self) -> float:
        return 4.0 / 3.0 * math.pi * self.R**2 * self.c

    @property
    def shell_volume(self) -> float:
        return self.S_wet * self.t_shell

    def cd_front(self, V: float, rho: float, mu: float) -> float:
        """Hoerner: C_D on the frontal area, turbulent C_f at Re on the flow length 2R."""
        re = rho * V * self.L / mu
        cf = 0.455 / math.log10(max(re, 1e3)) ** 2.58
        fr = self.fineness
        return cf * (1 + 1.5 / fr**1.5 + 7 / fr**3) * self.S_wet / self.A_front

    def drag(self, V: float, rho: float, mu: float) -> float:
        return 0.5 * rho * V**2 * self.cd_front(V, rho, mu) * self.A_front

    def params(self) -> dict:
        return {"shape": SHAPE, "R": self.R, "c": self.c, "L": self.L, "W": self.W, "H": self.H,
                "t_shell": self.t_shell, "x_center": self.x_center, "z_center": self.z_center}


def from_params(p: dict) -> Canopy:
    return Canopy.from_params(p)


# ---------------------------------------------------------------------------
# contents and clearances
# ---------------------------------------------------------------------------

def _parts(box: dict) -> list[dict]:
    return box.get("parts") or [{"hx": box["L"] / 2, "hy": box["W"] / 2, "hd": math.inf,
                                 "z_lo": -box["H"] / 2, "z_hi": box["H"] / 2}]


def plan_radius(pt: dict) -> float:
    """Farthest plan point of the prism |x| <= hx, |y| <= hy, |x| + |y| <= hd from the axis."""
    hx, hy, hd = pt["hx"], pt["hy"], pt["hd"]
    if hd >= hx + hy:
        return math.hypot(hx, hy)
    # corners of the cut: (hx, hd - hx) and (hd - hy, hy), where they exist
    out = 0.0
    if hd > hx:
        out = max(out, math.hypot(hx, hd - hx))
    else:
        out = max(out, hd)
    if hd > hy:
        out = max(out, math.hypot(hd - hy, hy))
    else:
        out = max(out, hd)
    return out


def box_fits(c: Canopy, box: dict, clearance: float) -> float:
    """Min over the parts of 1 - ((rho + clr)/(R - t))^2 - ((|z| + clr)/(c - t))^2 (>= 0: everything fits).

    Part heights z_lo, z_hi are measured from box["z_center"]; the dome equator is at c.z_center."""
    a, b = c.R - c.t_shell, c.c - c.t_shell
    if a <= 0 or b <= 0:
        return -1.0
    dz = c.z_center - box.get("z_center", 0.0)
    worst = math.inf
    for pt in _parts(box):
        zz = max(abs(pt["z_lo"] - dz), abs(pt["z_hi"] - dz))
        v = 1.0 - ((plan_radius(pt) + clearance) / a) ** 2 - ((zz + clearance) / b) ** 2
        worst = min(worst, v)
    return worst


def disk_clearance(c: Canopy, L_wb: float, R: float, gap: float) -> float:
    """Plan gap between the dome circle and the nearest prop disk (centres on the diagonals at L_wb / 2),
    minus the required gap."""
    return L_wb / 2.0 - R - c.R - gap


def max_radius(L_wb: float, R_prop: float, gap: float) -> float:
    return L_wb / 2.0 - R_prop - gap


def _half_height(R: float, box: dict, clearance: float, t_shell: float) -> tuple[float, float]:
    """Smallest half-height c and its equator offset dz (from the box centre) that hold the contents in a
    dome of radius R; (inf, 0) when a part is wider than the dome."""
    a = R - t_shell
    rows = []
    for pt in _parts(box):
        u = (plan_radius(pt) + clearance) / a
        if u >= 1.0:
            return math.inf, 0.0
        rows.append((pt["z_lo"], pt["z_hi"], math.sqrt(1.0 - u * u)))

    def need(dz):   # half-height of the inner surface needed with the equator dz above the box centre
        return max((max(abs(lo - dz), abs(hi - dz)) + clearance) / k for lo, hi, k in rows)

    lo = min(r[0] for r in rows)
    hi = max(r[1] for r in rows)
    # need(dz) is a max of convex functions: one minimum
    res = minimize_scalar(need, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    return float(need(res.x)) + t_shell, float(res.x)


def lens_for_radius(R: float, box: dict, clearance: float, t_shell: float) -> Canopy | None:
    c, dz = _half_height(R, box, clearance, t_shell)
    if not math.isfinite(c):
        return None
    return Canopy(R=R, c=c, t_shell=t_shell, z_center=box.get("z_center", 0.0) + dz)


def optimise(box: dict, L_wb: float, R_prop: float, V: float, rho: float, mu: float, t_shell: float, rho_shell: float,
             w_per_kg: float, clearance: float, disk_gap: float, n_starts: int = 300, **_):
    """Lens domes that hold the contents between the prop disks, best first.

    For a dome radius R the smallest half-height (and the equator height) that holds every part follows
    from the fit condition, so the search is one-dimensional: R from the widest part to the disk limit.
    Objective = cruise drag power + hover power cost of the shell mass (w_per_kg = 1.5 P_hover / m_AUW,
    the marginal hover power per kilogram).  Returns the distinct local minima of J(R) on a grid of
    n_starts radii, each refined, plus the flattest dome the disks allow (largest R) for comparison."""
    R_hi = max_radius(L_wb, R_prop, disk_gap)
    R_lo = max(plan_radius(pt) for pt in _parts(box)) + clearance + t_shell
    if R_hi <= R_lo:
        return []

    def J_of(lens: Canopy) -> float:
        return lens.drag(V, rho, mu) * V + w_per_kg * lens.shell_volume * rho_shell

    def J_R(R: float) -> float:
        lens = lens_for_radius(R, box, clearance, t_shell)
        return math.inf if lens is None else J_of(lens)

    Rs = R_lo + (R_hi - R_lo) * np.linspace(0.0, 1.0, max(int(n_starts), 20) + 1)[1:]
    Js = np.array([J_R(R) for R in Rs])
    picks = []
    for i in range(len(Rs)):
        left = Js[i - 1] if i > 0 else math.inf
        right = Js[i + 1] if i + 1 < len(Rs) else math.inf
        if np.isfinite(Js[i]) and Js[i] <= left and Js[i] <= right:
            a, b = Rs[max(i - 1, 0)], Rs[min(i + 1, len(Rs) - 1)]
            if b > a:
                r = minimize_scalar(J_R, bounds=(a, b), method="bounded", options={"xatol": 1e-6})
                picks.append(float(r.x) if r.fun <= Js[i] else float(Rs[i]))
            else:
                picks.append(float(Rs[i]))
    finite = np.where(np.isfinite(Js))[0]
    if len(finite):
        picks.append(float(Rs[finite[-1]]))     # the flattest dome the disks allow
    out: list[tuple[float, Canopy]] = []
    for R in picks:
        lens = lens_for_radius(R, box, clearance, t_shell)
        if lens is None or box_fits(lens, box, clearance) < -1e-9 or disk_clearance(lens, L_wb, R_prop, disk_gap) < -1e-9:
            continue
        if all(abs(lens.R - o.R) > 0.002 for _, o in out):
            out.append((J_of(lens), lens))
    out.sort(key=lambda t: t[0])
    return out
