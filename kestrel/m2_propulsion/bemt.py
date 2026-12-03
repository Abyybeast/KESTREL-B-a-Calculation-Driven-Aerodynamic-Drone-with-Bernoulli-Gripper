"""Momentum theory and blade element momentum theory (BEMT).

* ``ideal_hover_power`` — PLAN §5 step 1 (lower bound).
* ``Prop`` — blade geometry (chord and twist vs radius).  Without measured
  blades or UIUC geometry files the chord follows a typical multirotor
  planform and the twist follows the nominal geometric pitch,
  beta(r) = atan(P / (2 pi r)).
* ``bemt_axial`` — hover/climb BEMT with Prandtl tip loss, solved element by
  element (momentum dT = 4 pi r rho (V + v_i) v_i F dr equals the blade
  element dT).
* ``bemt_edgewise`` — blade element in forward flight with Glauert uniform
  inflow, integrated over azimuth; returns thrust, H-force and torque, used
  by M3 for the rotor drag term and forward-flight power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from .airfoil import Polar, make_polar


# ---------------------------------------------------------------------------
# momentum theory
# ---------------------------------------------------------------------------
def disk_area(D: float) -> float:
    return math.pi * D**2 / 4.0


def ideal_hover_power(T: float, D: float, rho: float) -> float:
    """P_ideal = T^1.5 / sqrt(2 rho A) for one rotor [W]."""
    return T**1.5 / math.sqrt(2.0 * rho * disk_area(D))


def induced_velocity_hover(T: float, D: float, rho: float) -> float:
    """v_i = sqrt(T / (2 rho A)) [m/s]."""
    return math.sqrt(T / (2.0 * rho * disk_area(D)))


def hover_power_momentum(m: float, g: float, n: int, D: float, rho: float, fm: float, eta_motor: float, eta_esc: float) -> float:
    """P_hover = n P_ideal / (FM eta_motor eta_ESC) (electrical, all rotors)."""
    T = m * g / n
    return n * ideal_hover_power(T, D, rho) / (fm * eta_motor * eta_esc)


# ---------------------------------------------------------------------------
# blade geometry
# ---------------------------------------------------------------------------
# Typical multirotor planform (c/R vs r/R), close to the UIUC-measured APC
# slow-flyer blades.  Replace with measured or UIUC geometry when available
# (PLAN §5 step 2).
_CHORD_X = np.array([0.12, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00])
_CHORD_C = np.array([0.120, 0.150, 0.165, 0.165, 0.150, 0.125, 0.090, 0.045])
HUB_RATIO = 0.12


@dataclass
class Prop:
    D: float
    pitch: float
    blades: int = 2
    airfoil: str = "4410"
    n_elem: int = 36
    polar: Polar | None = field(default=None, repr=False)
    use_neuralfoil: bool = True

    def __post_init__(self):
        self.R = self.D / 2.0
        self.r_hub = HUB_RATIO * self.R
        # cosine spacing towards the tip where loading changes fastest
        s = np.linspace(0.0, 1.0, self.n_elem + 1)
        edges = self.r_hub + (self.R - self.r_hub) * (1.0 - np.cos(s * math.pi / 2.0))
        self.r = 0.5 * (edges[1:] + edges[:-1])
        self.dr = np.diff(edges)
        self.chord = PchipInterpolator(_CHORD_X, _CHORD_C)(self.r / self.R) * self.R
        self.beta = np.arctan(self.pitch / (2.0 * math.pi * self.r))
        if self.polar is None:
            self.polar = make_polar(self.airfoil, use_neuralfoil=self.use_neuralfoil)

    @property
    def area(self) -> float:
        return disk_area(self.D)

    @property
    def solidity(self) -> float:
        return float(self.blades * np.sum(self.chord * self.dr) / (math.pi * (self.R**2 - self.r_hub**2)))


def _prandtl(B: int, r, R: float, phi):
    f = B * (R - r) / (2.0 * r * np.maximum(np.abs(np.sin(phi)), 1e-6))
    return np.clip((2.0 / math.pi) * np.arccos(np.clip(np.exp(-f), 0.0, 1.0)), 1e-3, 1.0)


@dataclass
class AxialResult:
    T: float
    Q: float
    P: float
    omega: float
    CT: float
    CP: float
    FM: float
    r: np.ndarray
    v_i: np.ndarray
    alpha: np.ndarray
    dT: np.ndarray


def bemt_axial(prop: Prop, omega: float, rho: float, mu: float, V: float = 0.0, iters: int = 60) -> AxialResult:
    """Axial-flight BEMT (V = 0 for hover).  Vectorised fixed-point on v_i with damping."""
    r, c, beta, dr, B, R = prop.r, prop.chord, prop.beta, prop.dr, prop.blades, prop.R
    Ut = omega * r
    # start from the linear-lift closed form (Leishman eq. 3.131 with F = 1)
    sigma_l = B * c / (math.pi * r)
    lam = (sigma_l * 5.7 / 16.0) * (np.sqrt(1.0 + 32.0 * np.maximum(beta, 0.0) * 1.0 / (sigma_l * 5.7)) - 1.0) * r / R
    v_i = np.maximum(lam * omega * R, 0.1)
    for _ in range(iters):
        Up = V + v_i
        phi = np.arctan2(Up, Ut)
        W2 = Ut**2 + Up**2
        re = rho * np.sqrt(W2) * c / mu
        cl, cd = prop.polar(beta - phi, re)
        dT_be = 0.5 * rho * W2 * c * B * (cl * np.cos(phi) - cd * np.sin(phi))
        F = _prandtl(B, r, R, phi)
        # momentum: dT = 4 pi r rho (V + v_i) v_i F  -> solve quadratic for v_i
        k = np.maximum(dT_be, 0.0) / (4.0 * math.pi * r * rho * F)
        v_new = -V / 2.0 + np.sqrt((V / 2.0) ** 2 + k)
        if np.max(np.abs(v_new - v_i)) < 1e-6:
            v_i = v_new
            break
        v_i = 0.5 * v_i + 0.5 * v_new
    Up = V + v_i
    phi = np.arctan2(Up, Ut)
    W2 = Ut**2 + Up**2
    re = rho * np.sqrt(W2) * c / mu
    alpha = beta - phi
    cl, cd = prop.polar(alpha, re)
    dT = 0.5 * rho * W2 * c * B * (cl * np.cos(phi) - cd * np.sin(phi)) * dr
    dQ = 0.5 * rho * W2 * c * B * (cl * np.sin(phi) + cd * np.cos(phi)) * r * dr
    T, Q = float(np.sum(dT)), float(np.sum(dQ))
    P = Q * omega
    n = omega / (2.0 * math.pi)
    CT = T / (rho * n**2 * prop.D**4)
    CP = P / (rho * n**3 * prop.D**5)
    FM = ideal_hover_power(max(T, 1e-9), prop.D, rho) / P if (V == 0.0 and P > 0) else float("nan")
    return AxialResult(T, Q, P, omega, CT, CP, FM, r.copy(), v_i.copy(), alpha.copy(), dT / dr)


def omega_for_thrust(prop: Prop, T: float, rho: float, mu: float, V: float = 0.0) -> AxialResult:
    """Rotor speed giving thrust T in axial flight (secant on omega^2 ~ T)."""
    w = math.sqrt(max(T, 1e-6) / (0.1 * rho * prop.D**4)) * 2.0 * math.pi
    res = bemt_axial(prop, w, rho, mu, V)
    for _ in range(30):
        if abs(res.T - T) < 1e-5 * max(T, 1.0):
            break
        w = w * math.sqrt(T / max(res.T, 1e-9))
        res = bemt_axial(prop, w, rho, mu, V)
    return res


@dataclass
class EdgewiseResult:
    T: float  # along shaft
    H: float  # in-plane, opposite to flight direction (positive = drag)
    Q: float
    P: float
    v_i: float
    mu_adv: float


def bemt_edgewise(prop: Prop, omega: float, V: float, alpha_d: float, rho: float, mu: float, n_psi: int = 24) -> EdgewiseResult:
    """Blade element in forward flight with Glauert uniform inflow.

    alpha_d is the disk forward tilt [rad] (positive = disk tilted nose-down, so
    the free stream passes through the disk from above, as in cruise).
    Counter-clockwise rotation seen from above; psi = 0 points aft.
    """
    r, c, beta, dr, B, R = prop.r, prop.chord, prop.beta, prop.dr, prop.blades, prop.R
    A = prop.area
    Vx = V * math.cos(alpha_d)  # in-plane component
    Vz = V * math.sin(alpha_d)  # through the disk (downwards = positive inflow)
    psi = (np.arange(n_psi) + 0.5) * 2.0 * math.pi / n_psi
    rr, pp = np.meshgrid(r, psi, indexing="ij")
    cc = np.broadcast_to(c[:, None], rr.shape)
    bb = np.broadcast_to(beta[:, None], rr.shape)
    ddr = np.broadcast_to(dr[:, None], rr.shape)
    # first guess from hover
    T_guess = bemt_axial(prop, omega, rho, mu).T
    v_i = math.sqrt(max(T_guess, 1e-6) / (2 * rho * A))
    T = T_guess
    for _ in range(50):
        Ut = omega * rr + Vx * np.sin(pp)
        Up = Vz + v_i
        W2 = Ut**2 + Up**2
        phi = np.arctan2(Up, Ut)
        re = rho * np.sqrt(W2) * cc / mu
        cl, cd = prop.polar(bb - phi, re)
        q = 0.5 * rho * W2 * cc
        # phi spans the full circle (atan2), so the reverse-flow region needs no special case
        dT = q * (cl * np.cos(phi) - cd * np.sin(phi))
        T_new = float(B * np.mean(np.sum(dT * ddr, axis=0)))
        v_new = T_new / (2.0 * rho * A * math.sqrt(Vx**2 + (Vz + v_i) ** 2)) if T_new > 0 else 0.0
        if abs(v_new - v_i) < 1e-5:
            v_i = v_new
            T = T_new
            break
        v_i = 0.5 * v_i + 0.5 * max(v_new, 0.0)
        T = T_new
    Ut = omega * rr + Vx * np.sin(pp)
    Up = Vz + v_i
    W2 = Ut**2 + Up**2
    phi = np.arctan2(Up, Ut)
    re = rho * np.sqrt(W2) * cc / mu
    cl, cd = prop.polar(bb - phi, re)
    q = 0.5 * rho * W2 * cc
    dT = q * (cl * np.cos(phi) - cd * np.sin(phi))
    dFt = q * (cl * np.sin(phi) + cd * np.cos(phi))  # in-plane, opposing rotation
    T = float(B * np.mean(np.sum(dT * ddr, axis=0)))
    Q = float(B * np.mean(np.sum(dFt * rr * ddr, axis=0)))
    # tangential (opposing rotation) force at azimuth psi points along -e_psi;
    # with psi = 0 aft and CCW rotation, its component along the flight
    # direction (+x, forward) is -dFt * sin(psi) -> H (drag, aft) = +dFt sin(psi)
    H = float(B * np.mean(np.sum(dFt * np.sin(pp) * ddr, axis=0)))
    return EdgewiseResult(T, H, Q, Q * omega, v_i, Vx / (omega * R))
