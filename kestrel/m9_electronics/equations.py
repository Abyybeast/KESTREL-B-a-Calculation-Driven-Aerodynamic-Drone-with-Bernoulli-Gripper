"""Electrical sizing equations for the M9 boards.  SI units unless a name says otherwise.

Every function here has a hand-calculated reference in tests/test_m9_electronics.py.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

MIL = 25.4e-6  # [m]
# [m] copper in plated through-holes: IPC-6012 Class 2 minimum average (Table 3-4, 20 um; Class 3: 25 um)
PLATING_IPC6012_CLASS2 = 20e-6

E12 = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)
E24 = (1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1)
E96 = (1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43,
       1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74, 1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10,
       2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
       3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53,
       4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49, 5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65,
       6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76)
SERIES = {12: E12, 24: E24, 96: E96}


# ---------------------------------------------------------------- preferred values
def e_values(series: int, lo: float, hi: float) -> list[float]:
    """All values of an E-series between lo and hi (inclusive)."""
    base = SERIES[series]
    out = []
    for dec in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1):
        for b in base:
            v = round(b * 10.0**dec, 12)
            if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9):
                out.append(v)
    return out


def e_round(value: float, series: int = 24, mode: str = "nearest") -> float:
    """Preferred value nearest to ``value`` (log distance), or the next one up / down."""
    if value <= 0:
        raise ValueError("value must be positive")
    cands = e_values(series, value / 20.0, value * 20.0)
    if mode == "up":
        return min(v for v in cands if v >= value * (1 - 1e-9))
    if mode == "down":
        return max(v for v in cands if v <= value * (1 + 1e-9))
    return min(cands, key=lambda v: abs(math.log(v / value)))


# ---------------------------------------------------------------- conductors (IPC-2221)
def ipc2221_area_mil2(current: float, dT: float, k: float) -> float:
    """Cross-section [mil^2] that carries ``current`` [A] at a temperature rise dT [K]: I = k dT^0.44 A^0.725."""
    return (current / (k * dT**0.44)) ** (1.0 / 0.725)


def ipc2221_width(current: float, dT: float, k: float, t_cu: float) -> float:
    """Conductor width [m] for copper thickness t_cu [m]."""
    return ipc2221_area_mil2(current, dT, k) / (t_cu / MIL) * MIL


def ipc2221_current(width: float, t_cu: float, dT: float, k: float) -> float:
    """Inverse: current [A] a conductor of width x t_cu [m] carries at dT."""
    area = (width / MIL) * (t_cu / MIL)
    return k * dT**0.44 * area**0.725


# ---------------------------------------------------------------- vias (IPC-2221 on the plated barrel)
def via_barrel_area(drill: float, plating: float) -> float:
    """Copper cross-section [m^2] of a plated via barrel: the annulus between the drilled hole (diameter
    ``drill``) and the plated bore (drill - 2 plating), pi t (d - t)."""
    return math.pi * plating * (drill - plating)


def via_current(drill: float, plating: float, dT: float, k: float) -> float:
    """Current [A] one via barrel carries at a temperature rise dT: the IPC-2221 conductor formula
    I = k dT^0.44 A^0.725 with A the barrel cross-section [mil^2].  Pass the inner-layer k: the barrel
    is buried in laminate (IPC-2152 rates a via like a conductor of the same cross-section, so the
    inner-layer IPC-2221 value is the conservative one)."""
    return k * dT**0.44 * (via_barrel_area(drill, plating) / MIL**2) ** 0.725


def via_count(current: float, i_via: float) -> int:
    """Vias in parallel that carry ``current`` [A] at ``i_via`` [A] each; at least one."""
    return max(1, math.ceil(current / i_via - 1e-9))


# ---------------------------------------------------------------- sensing
def shunt_select(i_design: float, v_fs: float, gains: Sequence[float],
                 shunts: Iterable[tuple[float, float, str]]) -> dict:
    """Shunt R and amplifier gain G with the highest sensitivity R G [V/A] that keeps
    R G i_design <= v_fs and i_design^2 R <= the shunt's power rating.

    ``shunts`` = (R [ohm], P_max [W], id).  Ties go to the lower R (less loss).
    """
    best = None
    for r, p_max, sid in shunts:
        if i_design**2 * r > p_max:
            continue
        for g in gains:
            s = r * g
            if s * i_design > v_fs:
                continue
            key = (s, -r)
            if best is None or key > best[0]:
                best = (key, {"R": r, "G": g, "id": sid, "V_per_A": s, "A_per_V": 1.0 / s,
                              "I_fs": v_fs / s, "P_design": i_design**2 * r})
    if best is None:
        raise ValueError(f"no shunt/gain pair can sense {i_design:.1f} A within {v_fs:.2f} V")
    return best[1]


def divider_top(r_bottom: float, v_in: float, v_out: float) -> float:
    """Top resistor of a divider that turns v_in into v_out."""
    return r_bottom * (v_in / v_out - 1.0)


def divider_out(v_in: float, r_top: float, r_bottom: float) -> float:
    return v_in * r_bottom / (r_top + r_bottom)


def rc_resistor(f_c: float, c: float) -> float:
    """R of a first-order RC low-pass with corner f_c."""
    return 1.0 / (2.0 * math.pi * f_c * c)


# ---------------------------------------------------------------- buck converter (CCM, ideal switch)
def buck_duty(v_in: float, v_out: float) -> float:
    return v_out / v_in


def buck_inductance(v_in_max: float, v_out: float, f_sw: float, ripple: float) -> float:
    """L for a peak-to-peak inductor ripple ``ripple`` [A] at the highest input voltage."""
    return v_out * (v_in_max - v_out) / (v_in_max * f_sw * ripple)


def buck_ripple(v_in: float, v_out: float, f_sw: float, inductance: float) -> float:
    """Peak-to-peak inductor ripple current [A]."""
    return v_out * (v_in - v_out) / (v_in * f_sw * inductance)


def buck_cout_ripple(ripple: float, f_sw: float, dv: float) -> float:
    """Output capacitance for a ripple voltage dv (capacitive term only, ceramic capacitors)."""
    return ripple / (8.0 * f_sw * dv)


def buck_cout_step(i_step: float, f_c: float, dv: float) -> float:
    """Output capacitance that limits the dip on a load step to dv for a loop crossover f_c."""
    return i_step / (2.0 * math.pi * f_c * dv)


def buck_cin_rms(i_out: float, duty: float) -> float:
    """Input-capacitor RMS ripple current."""
    return i_out * math.sqrt(duty * (1.0 - duty))


# ---------------------------------------------------------------- thermal / switches
def junction_temperature(power: float, rth_ja: float, t_ambient: float) -> float:
    return t_ambient + power * rth_ja


def ldo_dissipation(v_in: float, v_out: float, current: float) -> float:
    return (v_in - v_out) * current


def conduction_loss(current: float, resistance: float) -> float:
    return current**2 * resistance


def pmos_gate_series(v_min: float, v_max: float, vgs_drive: float, vgs_limit: float, r_gs: float,
                     series: int = 24) -> dict:
    """High-side P-FET switched by an open-drain to ground through R_s; R_gs from gate to source.

    |Vgs| = V r_gs / (r_gs + r_s).  Needs |Vgs| >= vgs_drive at v_min and <= vgs_limit at v_max.
    R_s is the preferred value nearest the middle of the allowed ratio band.
    """
    k_lo, k_hi = vgs_drive / v_min, vgs_limit / v_max
    if k_lo > k_hi or k_lo >= 1.0:
        raise ValueError("no divider meets both gate-voltage limits over the pack voltage range")
    k_mid = 0.5 * (k_lo + min(k_hi, 1.0))
    r_s = e_round(r_gs * (1.0 / k_mid - 1.0), series)
    k = r_gs / (r_gs + r_s)
    return {"R_s": r_s, "R_gs": r_gs, "vgs_at_vmin": k * v_min, "vgs_at_vmax": k * v_max,
            "ok": k * v_min >= vgs_drive and k * v_max <= vgs_limit}


def fuse_rating(i_max: float, factor: float, ratings: Sequence[float]) -> float:
    """Smallest standard rating at or above factor x i_max."""
    need = factor * i_max
    ok = [r for r in sorted(ratings) if r >= need * (1 - 1e-9)]
    if not ok:
        raise ValueError(f"no fuse rating >= {need:.2f} A")
    return ok[0]


def led_resistor(v_supply: float, v_f: float, current: float) -> float:
    """Series resistor, rounded up to E24 so the LED current stays at or below the target."""
    return e_round((v_supply - v_f) / current, 24, "up")


def crystal_load_caps(c_load: float, c_stray: float) -> float:
    """Each of the two crystal capacitors: C = 2 (C_L - C_stray), nearest E12."""
    return e_round(2.0 * (c_load - c_stray), 12)


def i2c_pullup_range(t_rise: float, c_bus: float, v_dd: float, v_ol: float, i_ol: float) -> tuple[float, float]:
    """(R_min, R_max) of an I2C pull-up: R_max = t_r / (0.8473 C_b), R_min = (V_DD - V_OL) / I_OL (UM10204)."""
    return (v_dd - v_ol) / i_ol, t_rise / (0.8473 * c_bus)


def i2c_pullup(t_rise: float, c_bus: float, v_dd: float, v_ol: float, i_ol: float) -> float:
    """Largest E24 value inside the allowed range (least current, rise time still met)."""
    r_min, r_max = i2c_pullup_range(t_rise, c_bus, v_dd, v_ol, i_ol)
    r = e_round(r_max, 24, "down")
    if r < r_min:
        raise ValueError("I2C bus capacitance too high for a pull-up within the sink-current limit")
    return r


# ---------------------------------------------------------------- boards
def stack_board_side(pattern: float, hole_d: float, keepout: float, edge: float) -> float:
    """Smallest square board that carries a stack hole pattern: pattern + 2 (hole radius + keep-out + edge)."""
    return pattern + hole_d + 2.0 * keepout + 2.0 * edge


def stack_bay_side(inner_side: float, clearance: float) -> float:
    """Largest square board inside the hub box girder (turned with the box, edges facing the four arms):
    the box's inner side (between the web faces) less the clearance on each side."""
    return inner_side - 2.0 * clearance


def board_mass(side_x: float, side_y: float, thickness: float, rho_fr4: float, t_cu_layers: Sequence[float],
               coverage: float, courtyard_area: float, areal_mass: float, rho_cu: float = 8960.0) -> dict:
    """Laminate + copper + parts (parts as a mass per courtyard area)."""
    area = side_x * side_y
    m_lam = area * thickness * rho_fr4
    m_cu = sum(area * coverage * t * rho_cu for t in t_cu_layers)
    m_parts = courtyard_area * areal_mass
    return {"laminate": m_lam, "copper": m_cu, "parts": m_parts, "total": m_lam + m_cu + m_parts}
