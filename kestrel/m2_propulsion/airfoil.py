"""Airfoil polars for BEMT.

PLAN §5 asks for XFOIL polars at the local Reynolds number.  XFOIL is not a
Python dependency, so polars come from NeuralFoil (a neural network trained on
XFOIL runs) when it is installed, otherwise from an analytic thin-airfoil
surrogate.  Both are tabulated over angle of attack and Reynolds number and
extended to ±90° with the Viterna flat-plate model, so BEMT never leaves the
table (reverse flow on the retreating side in edgewise flight included).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def naca4(code: str = "4410", n: int = 81) -> np.ndarray:
    """NACA 4-digit coordinates, Selig order (upper TE -> LE -> lower TE)."""
    m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
    beta = np.linspace(0.0, math.pi, n)
    x = (1.0 - np.cos(beta)) / 2.0
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0 or p == 0:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.column_stack([np.concatenate([xu[::-1], xl[1:]]), np.concatenate([yu[::-1], yl[1:]])])


def naca00_thickness(x: np.ndarray, tc: float) -> np.ndarray:
    """Half-thickness of a symmetric NACA 00xx section (chord = 1)."""
    return 5 * tc * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)


def _viterna(alpha_deg: np.ndarray, cl_s: float, cd_s: float, a_s_deg: float, cd_max: float = 1.98):
    """Viterna-Corrigan post-stall extension beyond alpha_s (both signs handled by caller)."""
    a = np.deg2rad(alpha_deg)
    a_s = np.deg2rad(a_s_deg)
    b1 = cd_max
    a1 = b1 / 2.0
    b2 = (cd_s - cd_max * math.sin(a_s) ** 2) / math.cos(a_s)
    a2 = (cl_s - cd_max * math.sin(a_s) * math.cos(a_s)) * math.sin(a_s) / math.cos(a_s) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        cl = a1 * np.sin(2 * a) + a2 * np.cos(a) ** 2 / np.sin(a)
        cd = b1 * np.sin(a) ** 2 + b2 * np.cos(a)
    return cl, cd


@dataclass
class Polar:
    """Tabulated Cl, Cd over alpha [deg] in [-90, 90] and log10(Re)."""

    alpha_deg: np.ndarray
    log_re: np.ndarray
    cl: np.ndarray  # shape (n_alpha, n_re)
    cd: np.ndarray
    source: str

    def __post_init__(self):
        self._icl = RegularGridInterpolator((self.alpha_deg, self.log_re), self.cl, bounds_error=False, fill_value=None)
        self._icd = RegularGridInterpolator((self.alpha_deg, self.log_re), self.cd, bounds_error=False, fill_value=None)

    def __call__(self, alpha_rad, re):
        a = np.rad2deg(np.asarray(alpha_rad, dtype=float))
        a = (a + 180.0) % 360.0 - 180.0
        # fold |alpha| > 90 onto the flat-plate range (reverse flow): Cl changes sign
        sign = np.ones_like(a)
        big = np.abs(a) > 90.0
        a_eff = np.where(big, np.where(a > 0, 180.0 - a, -180.0 - a), a)
        sign = np.where(big, -1.0, 1.0)
        lr = np.clip(np.log10(np.maximum(np.asarray(re, dtype=float), 1.0)), self.log_re[0], self.log_re[-1])
        a_eff, lr = np.broadcast_arrays(a_eff, lr)
        pts = np.stack([a_eff.ravel(), lr.ravel()], axis=-1)
        cl = self._icl(pts).reshape(a_eff.shape) * sign
        cd = self._icd(pts).reshape(a_eff.shape)
        return cl, np.maximum(cd, 1e-4)


def _surrogate_table(alpha: np.ndarray, re: float, tc: float = 0.10, camber: float = 0.04):
    """Thin-airfoil surrogate with a Reynolds-dependent drag bucket and soft stall."""
    a = np.deg2rad(alpha)
    a0 = -np.deg2rad(camber * 100.0)  # ~ -1 deg per % camber
    cla = 2 * math.pi * 0.9
    cl_max = 0.9 + 0.35 * min(1.0, math.log10(re / 2e4) / 1.2) if re > 2e4 else 0.9
    cl_lin = cla * (a - a0)
    cl = cl_max * np.tanh(cl_lin / cl_max)
    cd0 = 0.0065 + 0.6 / math.sqrt(re) * 2.0 + 0.01 * tc
    cd = cd0 + 0.012 * (cl - 0.4) ** 2
    return cl, cd


def _build_table(alpha_core: np.ndarray, res: np.ndarray, coords: np.ndarray, use_nf: bool, n_crit: float):
    cl = np.zeros((alpha_core.size, res.size))
    cd = np.zeros_like(cl)
    src = "analytic surrogate"
    if use_nf:
        try:
            import neuralfoil as nf  # noqa: PLC0415

            for j, re in enumerate(res):
                r = nf.get_aero_from_coordinates(coords, alpha=alpha_core, Re=float(re), n_crit=n_crit, model_size="large")
                cl[:, j] = r["CL"]
                cd[:, j] = r["CD"]
            src = f"NeuralFoil (XFOIL-trained), n_crit={n_crit}"
        except Exception:  # pragma: no cover - fallback path
            use_nf = False
    if not use_nf:
        for j, re in enumerate(res):
            cl[:, j], cd[:, j] = _surrogate_table(alpha_core, re)
    return cl, cd, src


@lru_cache(maxsize=8)
def make_polar(code: str = "4410", use_neuralfoil: bool = True, n_crit: float = 5.0) -> Polar:
    """Polar table for a NACA 4-digit section, Re 1e4–1e6, alpha -90..90 deg.

    n_crit = 5 models the turbulent, unsteady inflow of a propeller blade
    (free-stream turbulence well above XFOIL's default n_crit = 9).
    """
    coords = naca4(code)
    alpha_core = np.arange(-12.0, 18.0 + 1e-9, 1.0)
    res = np.array([1e4, 2e4, 4e4, 8e4, 1.6e5, 3.2e5, 6.4e5, 1e6])
    cl_c, cd_c, src = _build_table(alpha_core, res, coords, use_neuralfoil, n_crit)
    # Viterna extension on both sides
    a_hi = np.arange(20.0, 90.0 + 1e-9, 2.0)
    a_lo = -a_hi[::-1]
    alpha = np.concatenate([a_lo, alpha_core, a_hi])
    cl = np.zeros((alpha.size, res.size))
    cd = np.zeros_like(cl)
    for j in range(res.size):
        # stall point = max Cl in the core range (positive side), min Cl (negative side)
        ip = int(np.argmax(cl_c[:, j]))
        im = int(np.argmin(cl_c[:, j]))
        cl_p, cd_p = _viterna(a_hi, cl_c[ip, j], cd_c[ip, j], alpha_core[ip])
        cl_m, cd_m = _viterna(-a_lo, -cl_c[im, j], cd_c[im, j], -alpha_core[im])
        # keep the core table up to its stall angle, then Viterna; blend smoothly
        core_cl = cl_c[:, j].copy()
        core_cd = cd_c[:, j].copy()
        core_cl[ip + 1 :] = np.minimum(core_cl[ip + 1 :], cl_c[ip, j])
        cl[:, j] = np.concatenate([-cl_m, core_cl, cl_p])
        cd[:, j] = np.concatenate([cd_m, core_cd, cd_p])
    cd = np.clip(cd, 1e-4, 2.0)
    return Polar(alpha, np.log10(res), cl, cd, f"NACA {code}, {src}")
