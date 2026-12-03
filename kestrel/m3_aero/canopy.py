"""Canopy shape (PLAN 3b): body of revolution with elliptical sections.

Parameters: length L, max width W, max height H, position of max thickness
x_max_frac (fraction of L from the nose), nose and tail exponents.  The local
scale factor along the axis is

    nose (s < x_m):  f = (1 - ((x_m - s)/x_m)^n_nose)^(1/n_nose)   (rounded nose)
    tail (s > x_m):  f = 1 - ((s - x_m)/(L - x_m))^n_tail           (pointed tail,
                     closure half-angle atan(n_tail r_max / L_tail))

with s measured from the nose, and the section at s is an ellipse with
semi-axes W/2 f and H/2 f.  Drag uses Hoerner's streamlined-body relation

    C_D,body = C_f [1 + 1.5/(L/d)^1.5 + 7/(L/d)^3] S_wet / A_front.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class Canopy:
    L: float
    W: float
    H: float
    x_max_frac: float
    n_nose: float
    n_tail: float
    t_shell: float = 1.2e-3
    x_center: float = 0.0  # body-frame x of the max-thickness station
    z_center: float = 0.0
    incidence_deg: float = 0.0

    # --- shape ---------------------------------------------------------------
    def f(self, s):
        s = np.asarray(s, dtype=float)
        xm = self.x_max_frac * self.L
        out = np.zeros_like(s)
        nose = (s >= 0) & (s < xm)
        tail = (s >= xm) & (s <= self.L)
        out[nose] = (1 - np.clip((xm - s[nose]) / xm, 0, 1) ** self.n_nose) ** (1 / self.n_nose)
        out[tail] = 1 - np.clip((s[tail] - xm) / (self.L - xm), 0, 1) ** self.n_tail
        return out

    def x_of_s(self, s):
        """Body-frame x of axial station s (nose at the front, +x)."""
        return self.x_center + self.x_max_frac * self.L - np.asarray(s)

    def half_width_at_x(self, x):
        s = self.x_center + self.x_max_frac * self.L - np.asarray(x, dtype=float)
        return 0.5 * self.W * self.f(s)

    @property
    def d_eq(self) -> float:
        return math.sqrt(self.W * self.H)

    @property
    def fineness(self) -> float:
        return self.L / self.d_eq

    @property
    def A_front(self) -> float:
        return math.pi * self.W * self.H / 4.0

    def _stations(self, n: int = 400):
        s = np.linspace(0.0, self.L, n)
        return s, self.f(s)

    @property
    def S_wet(self) -> float:
        s, f = self._stations()
        a, b = 0.5 * self.W * f, 0.5 * self.H * f
        h = ((a - b) / np.maximum(a + b, 1e-12)) ** 2
        per = math.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))  # Ramanujan
        # slope correction: d(area)/ds of a surface of revolution-like body
        dr = np.gradient(0.5 * (a + b), s)
        return float(np.trapezoid(per * np.sqrt(1 + dr**2), s))

    @property
    def volume(self) -> float:
        s, f = self._stations()
        return float(np.trapezoid(math.pi * 0.25 * self.W * self.H * f**2, s))

    @property
    def shell_volume(self) -> float:
        return self.S_wet * self.t_shell

    def max_tail_angle_deg(self) -> float:
        s, f = self._stations(800)
        xm = self.x_max_frac * self.L
        tail = s > xm
        slope = np.abs(np.gradient(0.5 * max(self.W, self.H) * f, s))[tail]
        keep = s[tail] < self.L * 0.995
        return float(np.rad2deg(np.arctan(np.max(slope[keep])))) if np.any(keep) else 0.0

    def cd_front(self, V: float, rho: float, mu: float) -> float:
        """Hoerner: C_D based on frontal area, turbulent C_f at Re_L."""
        re = rho * V * self.L / mu
        cf = 0.455 / math.log10(max(re, 1e3)) ** 2.58
        fr = self.fineness
        return cf * (1 + 1.5 / fr**1.5 + 7 / fr**3) * self.S_wet / self.A_front

    def drag(self, V: float, rho: float, mu: float) -> float:
        return 0.5 * rho * V**2 * self.cd_front(V, rho, mu) * self.A_front

    def params(self) -> dict:
        return {"L": self.L, "W": self.W, "H": self.H, "x_max_frac": self.x_max_frac, "n_nose": self.n_nose,
                "n_tail": self.n_tail, "t_shell": self.t_shell, "x_center": self.x_center,
                "z_center": self.z_center, "incidence_deg": self.incidence_deg}


def box_fits(c: Canopy, box: dict, clearance: float) -> float:
    """Min of 1 - ((|y| + clr)/a)^2 - ((|z| + clr)/b)^2 over the corners of the contents (>= 0: it fits).

    Without "parts", the contents are one rectangular box L x W x H centred on the canopy.  With "parts",
    each part is a prism in plan |x| <= hx, |y| <= hy, |x| + |y| <= hd (hd = inf for a plain box, a diamond
    or an octagon otherwise), between z_lo and z_hi measured from box["z_center"]; its half-width at
    axial offset u is min(hy, hd - |u|)."""
    xm = c.x_max_frac * c.L
    parts = box.get("parts") or [{"hx": box["L"] / 2, "hy": box["W"] / 2, "hd": math.inf,
                                   "z_lo": -box["H"] / 2, "z_hi": box["H"] / 2}]
    worst = math.inf
    for pt in parts:
        u = np.linspace(-pt["hx"], pt["hx"], 25)
        s = xm - u
        if s.min() < 0 or s.max() > c.L:
            return -1.0
        f = c.f(s)
        a = np.maximum(0.5 * c.W * f - c.t_shell, 1e-6)
        b = np.maximum(0.5 * c.H * f - c.t_shell, 1e-6)
        hw = np.minimum(pt["hy"], pt["hd"] - np.abs(u))
        zz = max(abs(pt["z_lo"]), abs(pt["z_hi"]))
        v = 1 - ((hw + clearance) / a) ** 2 - ((zz + clearance) / b) ** 2
        worst = min(worst, float(np.min(v)))
    return worst


def disk_clearance(c: Canopy, L_wb: float, R: float, gap: float) -> float:
    """Min plan-view distance from any canopy outline point to a prop disk edge minus gap."""
    s = np.linspace(0, c.L, 200)
    x = c.x_of_s(s)
    y = 0.5 * c.W * c.f(s)
    mx = my = L_wb / 2 * math.sqrt(0.5)
    # front (x = +mx) and rear (x = -mx) disks; the outline is symmetric in y
    d_f = np.sqrt((x - mx) ** 2 + (y - my) ** 2)
    d_r = np.sqrt((x + mx) ** 2 + (y - my) ** 2)
    return float(min(d_f.min(), d_r.min()) - R - gap)


BOUNDS = {
    "L": (0.12, 0.45),
    "W": (0.04, 0.20),
    "H": (0.04, 0.20),
    "x_max_frac": (0.25, 0.55),
    "n_nose": (1.5, 3.0),
    "n_tail": (1.2, 2.5),
}
KEYS = list(BOUNDS)


def optimise(box: dict, L_wb: float, R_prop: float, V: float, rho: float, mu: float, t_shell: float, rho_shell: float,
             w_per_kg: float, clearance: float, disk_gap: float, tail_max_deg: float, n_starts: int = 14, seed: int = 1):
    """Multi-start SLSQP; returns the distinct local optima sorted by objective.

    Objective = cruise drag power + hover power cost of the shell mass
    (w_per_kg = 1.5 P_hover / m_AUW, the marginal hover power per kilogram).
    """
    rng = np.random.default_rng(seed)
    lo = np.array([BOUNDS[k][0] for k in KEYS])
    hi = np.array([BOUNDS[k][1] for k in KEYS])
    # smallest ellipse holding a w x h rectangle has semi-axes w/sqrt2, h/sqrt2
    pad = 2 * (clearance + t_shell)
    W0 = math.sqrt(2) * (box["W"] + pad) * 1.15
    H0 = math.sqrt(2) * (box["H"] + pad) * 1.15
    x_base = np.array([max(2.2 * box["L"], 3.2 * math.sqrt(W0 * H0)), W0, H0, 0.42, 2.0, 1.5])

    def make(x):
        return Canopy(*x, t_shell=t_shell)

    def obj(x):
        c = make(x)
        return c.drag(V, rho, mu) * V + w_per_kg * c.shell_volume * rho_shell

    cons = [
        {"type": "ineq", "fun": lambda x: box_fits(make(x), box, clearance)},
        {"type": "ineq", "fun": lambda x: disk_clearance(make(x), L_wb, R_prop, disk_gap) * 10},
        {"type": "ineq", "fun": lambda x: (tail_max_deg - make(x).max_tail_angle_deg()) / 10},
    ]
    results = []
    for i in range(n_starts):
        # first start: a shape that holds the box; others: perturbations of it
        x0 = x_base * (1 + (0.0 if i == 0 else 0.25) * (rng.random(len(KEYS)) - 0.5))
        x0 = np.clip(x0, lo, hi)
        try:
            r = minimize(obj, x0, method="SLSQP", bounds=list(zip(lo, hi)), constraints=cons,
                         options={"maxiter": 200, "ftol": 1e-7})
        except Exception:
            continue
        ok = all(cn["fun"](r.x) >= -1e-4 for cn in cons)
        if ok:
            results.append((float(obj(r.x)), r.x.copy()))
    results.sort(key=lambda t: t[0])
    distinct: list[tuple[float, np.ndarray]] = []
    for J, x in results:
        if all(np.max(np.abs((x - y) / (hi - lo))) > 0.03 for _, y in distinct):
            distinct.append((J, x))
    return [(J, make(x)) for J, x in distinct]
