"""Radial-flow Bernoulli gripper model (PLAN 5a, 5d).

Air enters at r0 and flows outward through the gap h to the rim R:

    u(r) = Q / (2 pi r h)
    p(r) - p_atm = 1/2 rho (u(R)^2 - u(r)^2) + 6 mu Q / (pi h^3) ln(R / r)

Lift on the part (positive = towards the disc), with the jet stagnation push
on the inlet zone r < r0:

    F = -int_{r0}^{R} (p - p_atm) 2 pi r dr - (p(r0) - p_atm + 1/2 rho v_jet^2) pi r0^2

Closed form of the integral:

    inertial  rho Q^2 / (4 pi h^2) [ln(R/r0) - (R^2 - r0^2) / (2 R^2)]
    viscous   12 mu Q / h^3 [ (R^2 - r0^2)/4 - (r0^2/2) ln(R/r0) ]

The plenum (blower) total pressure that drives Q through the gap:

    dp_sys = 1/2 rho u(R)^2 + dp_visc(r0) + k_turn 1/2 rho u(r0)^2 + k_duct 1/2 rho v_duct^2

Sign convention for stability: F is the lift on the part, so a hanging part is
stable where dF/dh > 0 (it is pulled back when the gap opens).  Expressed as the
force along +h (away from the disc), -F + m g, this is the "dF/dh < 0" of PLAN 5a.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq


def u(r, Q, h):
    return Q / (2 * math.pi * np.asarray(r) * h)


def dp_visc(r, Q, h, R, mu):
    return 6 * mu * Q / (math.pi * h**3) * np.log(R / np.asarray(r))


def pressure(r, Q, h, r0, R, rho, mu):
    return 0.5 * rho * (u(R, Q, h) ** 2 - u(r, Q, h) ** 2) + dp_visc(r, Q, h, R, mu)


def lift(h, Q, r0, R, rho, mu):
    """Net lift [N] on the part (positive = attraction)."""
    lnr = math.log(R / r0)
    inertial = rho * Q**2 / (4 * math.pi * h**2) * (lnr - (R**2 - r0**2) / (2 * R**2))
    viscous = 12 * mu * Q / h**3 * ((R**2 - r0**2) / 4 - 0.5 * r0**2 * lnr)
    v_jet = Q / (math.pi * r0**2)
    p_r0 = float(pressure(r0, Q, h, r0, R, rho, mu))
    jet = (p_r0 + 0.5 * rho * v_jet**2) * math.pi * r0**2
    return inertial - viscous - jet


def lift_numeric(h, Q, r0, R, rho, mu, n=4000):
    """Same as `lift` by direct integration (used by the tests)."""
    r = np.linspace(r0, R, n)
    p = pressure(r, Q, h, r0, R, rho, mu)
    v_jet = Q / (math.pi * r0**2)
    jet = (p[0] + 0.5 * rho * v_jet**2) * math.pi * r0**2
    return -float(np.trapezoid(p * 2 * math.pi * r, r)) - jet


def system_dp(Q, h, r0, R, rho, mu, k_turn, k_duct, duct_d):
    v_duct = Q / (math.pi * duct_d**2 / 4)
    return (0.5 * rho * u(R, Q, h) ** 2 + float(dp_visc(r0, Q, h, R, mu))
            + k_turn * 0.5 * rho * u(r0, Q, h) ** 2 + k_duct * 0.5 * rho * v_duct**2)


class FanCurve:
    def __init__(self, q: list[float], dp: list[float]):
        q, dp = np.asarray(q, float), np.asarray(dp, float)
        order = np.argsort(q)
        self.q, self.dp = q[order], dp[order]

    def __call__(self, Q):
        return np.interp(Q, self.q, self.dp, right=0.0)

    @property
    def q_max(self):
        """Free-delivery flow: first point where the pressure rise has fallen to zero (else the last point)."""
        zero = np.nonzero(self.dp <= 0)[0]
        zero = zero[zero > 0]
        return float(self.q[zero[0]]) if zero.size else float(self.q[-1])


def operating_q(fan: FanCurve, h, r0, R, rho, mu, k_turn, k_duct, duct_d) -> float:
    """Flow where the system curve crosses the fan curve."""
    f = lambda Q: fan(Q) - system_dp(Q, h, r0, R, rho, mu, k_turn, k_duct, duct_d)  # noqa: E731
    q_hi = max(fan.q_max, 1e-6)
    if f(1e-9) <= 0:
        return 0.0
    if f(q_hi) >= 0:
        return q_hi
    return brentq(f, 1e-9, q_hi, xtol=1e-10)


def lift_curve(fan: FanCurve, hs, r0, R, rho, mu, k_turn, k_duct, duct_d):
    Q = np.array([operating_q(fan, h, r0, R, rho, mu, k_turn, k_duct, duct_d) for h in hs])
    F = np.array([lift(h, q, r0, R, rho, mu) if q > 0 else 0.0 for h, q in zip(hs, Q)])
    dp = np.array([system_dp(q, h, r0, R, rho, mu, k_turn, k_duct, duct_d) for h, q in zip(hs, Q)])
    return Q, F, dp


def stable_root(hs, F, target):
    """Smallest gap on the rising branch where F = target (dF/dh > 0)."""
    i_pk = int(np.argmax(F))
    rise_h, rise_F = hs[: i_pk + 1], F[: i_pk + 1]
    if rise_F.size < 2 or target > rise_F[-1] or target < rise_F[0]:
        return None
    k = int(np.searchsorted(rise_F, target)) if np.all(np.diff(rise_F) > 0) else int(np.argmax(rise_F >= target))
    k = max(k, 1)
    h0, h1, f0, f1 = rise_h[k - 1], rise_h[k], rise_F[k - 1], rise_F[k]
    return float(h0 + (target - f0) * (h1 - h0) / (f1 - f0)) if f1 != f0 else float(h0)


# ---- 5f vortex gripper ----------------------------------------------------------
def vortex_lift(h, R, tip_speed, kappa, rho, gap_scale):
    """Forced-vortex suction pi rho (kappa w)^2 R^4 / 4, decaying with gap by rim leakage."""
    w_f = kappa * tip_speed / R
    F0 = math.pi * rho * w_f**2 * R**4 / 4
    return F0 / (1 + np.asarray(h) / (gap_scale * R))


def vortex_power(R, tip_speed, rho, cm, eta):
    w = tip_speed / R
    return cm * 0.5 * rho * w**3 * R**5 / eta
