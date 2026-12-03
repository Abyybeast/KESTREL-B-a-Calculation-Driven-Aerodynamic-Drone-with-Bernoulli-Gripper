"""Dryden turbulence, MIL-F-8785C low-altitude model (h < 1000 ft).

    L_w = h,  L_u = L_v = h / (0.177 + 0.000823 h)^1.2          (h in ft)
    sigma_w = 0.1 W20,  sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4
    W20 = 15 kt (light), 30 kt (moderate), 45 kt (severe)

Shaping filters (one-sided PSD in rad/s, unit-PSD white noise input):
    H_u(s) = sigma_u sqrt(2 L_u / (pi V)) / (1 + L_u/V s)
    H_v(s) = sigma_v sqrt(L_v / (pi V)) (1 + sqrt(3) L_v/V s) / (1 + L_v/V s)^2   (same for w)

The discrete white noise has variance pi/dt, which gives a one-sided PSD of 1 below
the Nyquist frequency, so the filtered output has the target variance sigma^2.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

FT = 0.3048
KT = 0.514444

W20 = {"light": 15.0 * KT, "moderate": 30.0 * KT, "severe": 45.0 * KT}


def dryden_params(altitude_m: float, intensity: str = "light") -> dict:
    h = max(altitude_m / FT, 10.0)  # the model is defined from 10 ft upwards
    den = 0.177 + 0.000823 * h
    L_w = h * FT
    L_u = L_v = h / den ** 1.2 * FT
    s_w = 0.1 * W20[intensity]
    s_u = s_v = s_w / den ** 0.4
    return {"L_u": L_u, "L_v": L_v, "L_w": L_w, "sigma_u": s_u, "sigma_v": s_v, "sigma_w": s_w}


def _filters(p: dict, V: float):
    V = max(V, 0.5)
    Lu, Lv, Lw = p["L_u"], p["L_v"], p["L_w"]
    Hu = signal.lti([p["sigma_u"] * math.sqrt(2 * Lu / (math.pi * V))], [Lu / V, 1.0])
    kv = p["sigma_v"] * math.sqrt(Lv / (math.pi * V))
    Hv = signal.lti([kv * math.sqrt(3) * Lv / V, kv], np.polymul([Lv / V, 1.0], [Lv / V, 1.0]))
    kw = p["sigma_w"] * math.sqrt(Lw / (math.pi * V))
    Hw = signal.lti([kw * math.sqrt(3) * Lw / V, kw], np.polymul([Lw / V, 1.0], [Lw / V, 1.0]))
    return Hu, Hv, Hw


def dryden_series(n: int, dt: float, V: float, altitude_m: float, intensity: str = "light", seed: int = 0):
    """Return an (n, 3) array of gust velocities [u, v, w] in the mean-wind frame [m/s]."""
    p = dryden_params(altitude_m, intensity)
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    out = np.zeros((n, 3))
    for j, H in enumerate(_filters(p, V)):
        noise = rng.standard_normal(n) * math.sqrt(math.pi / dt)
        sysd = H.to_discrete(dt, method="bilinear")
        _, y = signal.dlsim(sysd, noise, t=t)
        out[:, j] = y[:, 0]
    return out


def wind_field(n: int, dt: float, t_step: float, mean_speed: float, heading_rad: float = 0.0,
               altitude_m: float = 1.5, intensity: str = "light", seed: int = 0, turbulence: bool = True):
    """World-frame wind (n, 3): a step to ``mean_speed`` at ``t_step`` plus Dryden gusts after it."""
    t = np.arange(n) * dt
    on = (t >= t_step).astype(float)
    c, s = math.cos(heading_rad), math.sin(heading_rad)
    w = np.zeros((n, 3))
    w[:, 0] = mean_speed * c * on
    w[:, 1] = mean_speed * s * on
    if turbulence and mean_speed > 0:
        g = dryden_series(n, dt, mean_speed, altitude_m, intensity, seed)
        w[:, 0] += (c * g[:, 0] - s * g[:, 1]) * on
        w[:, 1] += (s * g[:, 0] + c * g[:, 1]) * on
        w[:, 2] += g[:, 2] * on
    return w
