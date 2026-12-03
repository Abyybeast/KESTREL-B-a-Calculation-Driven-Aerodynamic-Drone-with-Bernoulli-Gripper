"""Unit helpers.

SI is used everywhere inside the code (m, kg, s, N, Pa, W, rad).  These helpers
are the only place where other units appear, so every conversion is explicit and
tested.  Millimetres are used only at the CAD boundary (M7).
"""

from __future__ import annotations

import math

import numpy as np

G0 = 9.80665  # standard gravity [m/s^2]
INCH = 0.0254  # [m]
MM = 1.0e-3  # [m]
GRAM = 1.0e-3  # [kg]
MAH = 3.6  # [C] (1 mAh = 3.6 C)
LPM = 1.0e-3 / 60.0  # litre per minute [m^3/s]
R_AIR = 287.05  # specific gas constant of dry air [J/(kg K)]


def mm(x):
    """Millimetres -> metres."""
    return np.asarray(x, dtype=float) * MM if np.ndim(x) else float(x) * MM


def to_mm(x):
    """Metres -> millimetres (CAD boundary only)."""
    return np.asarray(x, dtype=float) / MM if np.ndim(x) else float(x) / MM


def inch(x):
    """Inches -> metres."""
    return np.asarray(x, dtype=float) * INCH if np.ndim(x) else float(x) * INCH


def to_inch(x):
    """Metres -> inches."""
    return np.asarray(x, dtype=float) / INCH if np.ndim(x) else float(x) / INCH


def rpm_to_rad_s(rpm):
    """Revolutions per minute -> rad/s."""
    return np.asarray(rpm, dtype=float) * (2.0 * math.pi / 60.0) if np.ndim(rpm) else float(rpm) * (2.0 * math.pi / 60.0)


def rad_s_to_rpm(w):
    """rad/s -> revolutions per minute."""
    return np.asarray(w, dtype=float) * (60.0 / (2.0 * math.pi)) if np.ndim(w) else float(w) * (60.0 / (2.0 * math.pi))


def kv_to_si(kv_rpm_per_v: float) -> float:
    """Motor velocity constant RPM/V -> (rad/s)/V."""
    return kv_rpm_per_v * 2.0 * math.pi / 60.0


def kt_from_kv(kv_rpm_per_v: float) -> float:
    """Torque constant [N m/A] = 1 / Kv[(rad/s)/V] for an ideal BLDC motor."""
    return 1.0 / kv_to_si(kv_rpm_per_v)


def deg(x):
    """Degrees -> radians."""
    return np.deg2rad(x)


def to_deg(x):
    """Radians -> degrees."""
    return np.rad2deg(x)


def mah_to_ah(x: float) -> float:
    return x / 1000.0


def kgf_to_n(x):
    return x * G0


def n_to_gf(x):
    return x / G0 * 1000.0


def celsius_to_kelvin(t_c: float) -> float:
    return t_c + 273.15


def air_density(p_pa: float = 101325.0, t_k: float = 288.15) -> float:
    """Ideal-gas density of dry air [kg/m^3]."""
    return p_pa / (R_AIR * t_k)


def air_viscosity(t_k: float = 288.15) -> float:
    """Sutherland's law for the dynamic viscosity of air [Pa s]."""
    mu_ref, t_ref, s = 1.716e-5, 273.15, 110.4
    return mu_ref * (t_k / t_ref) ** 1.5 * (t_ref + s) / (t_k + s)


def speed_of_sound(t_k: float = 288.15) -> float:
    return math.sqrt(1.4 * R_AIR * t_k)
