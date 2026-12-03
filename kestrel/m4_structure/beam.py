"""Beam, vibration, laminate and impact formulas used by M4 (PLAN §7).

All functions are pure and pinned by hand-calculated tests in
tests/test_m4_structure.py.
"""

from __future__ import annotations

import math

import numpy as np


# --- 4a cantilever arm -------------------------------------------------------
def tube_I(do: float, di: float) -> float:
    """Second moment of area of a round tube [m^4]."""
    return math.pi / 64.0 * (do**4 - di**4)


def tube_area(do: float, di: float) -> float:
    return math.pi / 4.0 * (do**2 - di**2)


def tip_deflection(F: float, L: float, E: float, I: float) -> float:
    """delta = F L^3 / (3 E I)."""
    return F * L**3 / (3.0 * E * I)


def root_bending_stress(F: float, L: float, do: float, I: float) -> float:
    """sigma = F L (do/2) / I."""
    return F * L * (do / 2.0) / I


def torsion_stress(Q: float, do: float, I: float) -> float:
    """tau = Q (do/2) / J with J = 2 I."""
    return Q * (do / 2.0) / (2.0 * I)


# --- 4b natural frequency ----------------------------------------------------
def f1_uniform(E: float, I: float, mu: float, L: float) -> float:
    """First cantilever mode without tip mass: f = 1.875^2 / (2 pi L^2) sqrt(EI/mu)."""
    return 1.875104**2 / (2.0 * math.pi * L**2) * math.sqrt(E * I / mu)


def f1_tip_mass(E: float, I: float, mu: float, L: float, m_tip: float) -> float:
    """Rayleigh estimate with tip mass: f = 1/(2 pi) sqrt(3EI / (L^3 (m_tip + 0.2357 mu L)))."""
    return math.sqrt(3.0 * E * I / (L**3 * (m_tip + 0.2357 * mu * L))) / (2.0 * math.pi)


def f2_ratio_tip_mass(m_tip: float, m_beam: float) -> float:
    """Approximate f2/f1 for a cantilever with tip mass (6.27 without, ~ 9-12 with heavy tip)."""
    r = m_tip / max(m_beam, 1e-9)
    return 6.27 + 4.0 * r / (1.0 + r)


# --- 4c classical laminate theory --------------------------------------------
def ply_Q(E1: float, E2: float, G12: float, nu12: float) -> np.ndarray:
    nu21 = nu12 * E2 / E1
    d = 1.0 - nu12 * nu21
    return np.array([[E1 / d, nu12 * E2 / d, 0.0], [nu12 * E2 / d, E2 / d, 0.0], [0.0, 0.0, G12]])


def Qbar(Q: np.ndarray, theta_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    T = np.array([[c * c, s * s, 2 * c * s], [s * s, c * c, -2 * c * s], [-c * s, c * s, c * c - s * s]])
    R = np.diag([1.0, 1.0, 2.0])
    return np.linalg.inv(T) @ Q @ R @ T @ np.linalg.inv(R)


def abd(layup_deg: list[float], t_ply: float, Q: np.ndarray):
    n = len(layup_deg)
    z = np.linspace(-n * t_ply / 2, n * t_ply / 2, n + 1)
    A = np.zeros((3, 3))
    B = np.zeros((3, 3))
    D = np.zeros((3, 3))
    for k, th in enumerate(layup_deg):
        Qb = Qbar(Q, th)
        A += Qb * (z[k + 1] - z[k])
        B += Qb * (z[k + 1] ** 2 - z[k] ** 2) / 2
        D += Qb * (z[k + 1] ** 3 - z[k] ** 3) / 3
    return A, B, D, n * t_ply


def laminate_moduli(layup_deg, t_ply, E1, E2, G12, nu12) -> dict:
    A, B, D, t = abd(layup_deg, t_ply, ply_Q(E1, E2, G12, nu12))
    a = np.linalg.inv(A)
    d = np.linalg.inv(D)
    return {"Ex": 1 / (a[0, 0] * t), "Ey": 1 / (a[1, 1] * t), "Gxy": 1 / (a[2, 2] * t),
            "Ex_flex": 12 / (d[0, 0] * t**3), "t": t, "B_norm": float(np.abs(B).max())}


# --- 4e impact ----------------------------------------------------------------
def impact_force(m: float, g: float, h: float, delta_st: float) -> float:
    """Energy method: F = m g (1 + sqrt(1 + 2 h / delta_st))."""
    return m * g * (1.0 + math.sqrt(1.0 + 2.0 * h / delta_st))


# --- leg fin section ------------------------------------------------------------
def naca_section(c: float, tc: float, n: int = 400) -> dict:
    """Area and weak/strong-axis second moments of a symmetric NACA 00xx section."""
    x = (1 - np.cos(np.linspace(0, math.pi, n))) / 2
    y = 5 * tc * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    xs, ys = x * c, y * c
    A = float(np.trapezoid(2 * ys, xs))
    I_weak = float(np.trapezoid((2 * ys) ** 3 / 12.0, xs))  # bending across the thickness
    xc = float(np.trapezoid(2 * ys * xs, xs) / A)
    I_strong = float(np.trapezoid(2 * ys * (xs - xc) ** 2, xs))
    return {"A": A, "I_weak": I_weak, "I_strong": I_strong, "t": tc * c, "xc": xc}
