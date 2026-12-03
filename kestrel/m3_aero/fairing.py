"""Arm fairing vs round tube in the rotor downwash (PLAN 3a).

    Delta T_arm = int_{r_hub}^{R} 1/2 rho V(r)^2 C_D,arm t_arm dr

V(r) is the BEMT induced velocity at the disk, accelerated to the arm plane
with the actuator-disk slipstream factor 1 + z / sqrt(z^2 + R^2) (z = height
of the prop plane above the arm).  Section drag (thickness-based):

* round tube:   C_D = 1.1 (subcritical cylinder, Re ~ 1e4)
* NACA 00xx:    C_d,c = 2 C_f (1 + 2 t/c + 60 (t/c)^4)  (Hoerner), C_D,t = C_d,c c / t
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kestrel.m2_propulsion.airfoil import naca00_thickness

CD_TUBE = 1.1
CD_FAIRING_CROSSFLOW = 1.2  # NACA section broadside (forward flight), on chord


def slipstream_factor(z: float, R: float) -> float:
    return 1.0 + z / math.sqrt(z * z + R * R)


def cf_turbulent(re: float) -> float:
    return 0.074 / max(re, 1e3) ** 0.2


def naca_cd_thickness(tc: float, V: float, c: float, nu: float) -> float:
    re = V * c / nu
    cdc = 2 * cf_turbulent(re) * (1 + 2 * tc + 60 * tc**4)
    return cdc / tc


def naca_perimeter(c: float, tc: float, n: int = 200) -> float:
    x = (1 - np.cos(np.linspace(0, math.pi, n))) / 2
    y = naca00_thickness(x, tc) * c
    return float(2 * np.sum(np.hypot(np.diff(x * c), np.diff(y))))


@dataclass
class ArmOption:
    kind: str  # "tube" or "fairing"
    chord: float
    tc: float
    thickness: float
    cd_t: float
    dT: float  # thrust loss per arm [N]
    loss_frac: float
    mass: float  # fairing mass per arm [kg]
    objective: float  # n (dT/g + m) [kg-equivalent]


def thrust_loss(r_vi: np.ndarray, v_i: np.ndarray, r_from: float, R: float, z: float, rho: float, cd_t: float, t: float) -> float:
    r = np.linspace(r_from, R, 120)
    V = np.interp(r, r_vi, v_i) * slipstream_factor(z, R)
    return float(np.trapezoid(0.5 * rho * V**2 * cd_t * t, r))


def evaluate(r_vi, v_i, R, z, T_hover, d_tube, L_cover, wall, rho_mat, rho, nu, g, n, r_from) -> list[ArmOption]:
    """Round tube and a grid of NACA fairings; fairing covers the arm length under the disk."""
    out = []
    dT = thrust_loss(r_vi, v_i, r_from, R, z, rho, CD_TUBE, d_tube)
    out.append(ArmOption("tube", d_tube, 1.0, d_tube, CD_TUBE, dT, dT / T_hover, 0.0, n * dT / g))
    t = d_tube + 2 * wall
    V_ref = float(np.mean(v_i)) * slipstream_factor(z, R)
    for tc in np.linspace(0.25, 0.50, 11):
        c = t / tc
        cd_t = naca_cd_thickness(tc, V_ref, c, nu)
        dTf = thrust_loss(r_vi, v_i, r_from, R, z, rho, cd_t, t)
        m = naca_perimeter(c, tc) * wall * L_cover * rho_mat
        out.append(ArmOption("fairing", c, float(tc), t, cd_t, dTf, dTf / T_hover, m, n * (dTf / g + m)))
    return out
