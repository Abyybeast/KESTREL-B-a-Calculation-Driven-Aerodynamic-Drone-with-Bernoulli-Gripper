"""Catalog search over prop x motor x battery (PLAN §5 step 5).

Each combination is evaluated with the BEMT thrust/torque map of its prop,
the motor equivalent circuit and the battery model.  Combinations that fail
R3-R6 or a component limit are rejected; the Pareto front (low AUW, long
endurance, high T/W) of the rest is kept and the lightest member is chosen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from kestrel.core.context import Context
from kestrel.core.io import load_catalog
from kestrel.core.units import rpm_to_rad_s

from .battery import Battery
from .bemt import Prop, bemt_axial
from .motor import Motor

DEFAULT_IR = {"lipo": 0.004, "liion": 0.015}  # per cell [ohm] when the datasheet gives none


@dataclass
class PropMap:
    """BEMT thrust and torque vs rotor speed for one prop (static, hover)."""

    prop: Prop
    omega: np.ndarray
    T: np.ndarray
    Q: np.ndarray

    def thrust(self, w):
        return np.interp(w, self.omega, self.T)

    def torque(self, w):
        return np.interp(w, self.omega, self.Q)

    def omega_for(self, T):
        return float(np.interp(T, self.T, self.omega))

    def k_Q(self, w) -> float:
        return float(self.torque(w) / max(w, 1e-6) ** 2)

    def k_T(self, w) -> float:
        return float(self.thrust(w) / max(w, 1e-6) ** 2)


def build_prop_map(D: float, pitch: float, blades: int, rho: float, mu: float, rpm_max: float = 14000.0, n: int = 26) -> PropMap:
    prop = Prop(D, pitch, blades)
    # cap the tip Mach number ~0.7 for the map range
    rpm_tip = 0.7 * 340.0 / (math.pi * D) * 60.0
    rpm = np.linspace(800.0, min(rpm_max, rpm_tip), n)
    w = rpm_to_rad_s(rpm)
    T, Q = np.zeros(n), np.zeros(n)
    for i, wi in enumerate(w):
        r = bemt_axial(prop, float(wi), rho, mu)
        T[i], Q[i] = r.T, r.Q
    return PropMap(prop, w, T, Q)


def motor_from_row(r: pd.Series) -> Motor:
    return Motor(
        kv_rpm=float(r["kv_rpm_per_v"]),
        rm=float(r["rm_ohm"]),
        i0=float(r["i0_a"]) if pd.notna(r.get("i0_a")) else 0.5,
        mass=float(r["mass_kg"]),
        i_max=float(r["i_max_a"]) if pd.notna(r.get("i_max_a")) else float("inf"),
        p_max=float(r["p_max_w"]) if pd.notna(r.get("p_max_w")) else float("inf"),
        name=str(r["id"]),
    )


def battery_from_row(r: pd.Series) -> Battery:
    chem = str(r.get("chemistry", "lipo")).strip().lower()
    ir = float(r["ir_cell_ohm"]) if pd.notna(r.get("ir_cell_ohm")) else DEFAULT_IR.get(chem, 0.01)
    vmin = float(r["v_min"]) / float(r["cells_s"]) if pd.notna(r.get("v_min")) else (3.0 if chem == "lipo" else 2.75)
    dims = tuple(float(r[k]) if pd.notna(r.get(k)) else float("nan") for k in ("length_m", "width_m", "height_m"))
    return Battery(
        cells_s=int(r["cells_s"]),
        cells_p=int(r["cells_p"]) if pd.notna(r.get("cells_p")) else 1,
        capacity_ah=float(r["capacity_ah"]),
        v_nom=float(r["v_nom"]),
        mass=float(r["mass_kg"]),
        c_cont=float(r["c_cont"]) if pd.notna(r.get("c_cont")) else 10.0,
        ir_cell=ir,
        v_min_cell=vmin,
        name=str(r["id"]),
        dims=dims,
    )


@dataclass
class OperatingPoint:
    omega: float
    T: float
    Q: float
    I_motor: float
    V_motor: float
    P_elec_total: float
    V_batt: float
    I_batt: float
    throttle: float
    eta_motor: float


def operating_point(pm: PropMap, motor: Motor, batt: Battery, T_req: float, n: int, eta_esc: float, p_extra: float) -> OperatingPoint:
    w = pm.omega_for(T_req)
    Q = float(pm.torque(w))
    I = motor.current(Q)
    Vm = motor.voltage(w, Q)
    P_tot = n * Vm * I / eta_esc + p_extra
    Vb, Ib = batt.loaded_voltage(P_tot)
    return OperatingPoint(w, T_req, Q, I, Vm, P_tot, Vb, Ib, Vm / Vb, motor.efficiency(w, Q))


def full_throttle(pm: PropMap, motor: Motor, batt: Battery, n: int, eta_esc: float, p_extra: float) -> OperatingPoint:
    """Steady full-throttle point with battery sag (fixed-point on pack current)."""
    Vb = batt.v_nom
    w = Q = I = 0.0
    for _ in range(30):
        w = motor.omega_at_voltage(Vb, pm.k_Q(max(w, pm.omega[3])))
        w = min(w, pm.omega[-1])
        Q = float(pm.torque(w))
        I = motor.current(Q)
        P_tot = n * Vb * I / eta_esc + p_extra
        Vb_new, _ = batt.loaded_voltage(P_tot)
        if abs(Vb_new - Vb) < 1e-4:
            Vb = Vb_new
            break
        Vb = 0.5 * (Vb + Vb_new)
    P_tot = n * Vb * I / eta_esc + p_extra
    _, Ib = batt.loaded_voltage(P_tot)
    return OperatingPoint(w, float(pm.thrust(w)), Q, I, Vb, P_tot, Vb, Ib, 1.0, motor.efficiency(w, Q))


@dataclass
class Candidate:
    prop_id: str
    motor_id: str
    battery_id: str
    esc_id: str
    m_auw: float
    t_hover: float
    t_hover_gripper: float
    tw: float
    throttle: float
    P_hover: float
    I_motor_max: float
    I_batt_max: float
    feasible: bool
    reasons: list[str] = field(default_factory=list)
    pareto: bool = False

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def pick_esc(avionics: pd.DataFrame | None, i_needed: float, margin: float):
    if avionics is None or "category" not in avionics:
        return None
    esc = avionics[avionics["category"].astype(str).str.lower() == "esc"].copy()
    if esc.empty:
        return None
    esc = esc[pd.to_numeric(esc["i_cont_a"], errors="coerce").fillna(0) >= margin * i_needed]
    if esc.empty:
        return None
    return esc.sort_values("mass_kg").iloc[0]


def search(ctx: Context, m_fixed: float, p_blower: float, rho: float, mu: float, catalogs: dict | None = None,
           i_motor_peak: float = 0.0):
    """Evaluate every electrically compatible prop x motor x battery.

    `i_motor_peak` is the peak phase current M6 saw in manoeuvres (feedback): the ESC is sized for the larger
    of it and the steady full-throttle current.
    """
    di, req = ctx.di, ctx.req.requirements
    cats = catalogs or {k: load_catalog(k, ctx.catalog_dir) for k in ("props", "motors", "batteries")}
    try:
        avionics = (catalogs or {}).get("avionics") if catalogs else load_catalog("avionics", ctx.catalog_dir)
    except FileNotFoundError:
        avionics = None
    props, motors, batts = cats["props"], cats["motors"], cats["batteries"]
    n, g, k = di.n_rotors, ctx.env.g, di.k_margin
    m_pay = di.payload.mass
    lo, hi = req["R6"].target
    D_max = di.wheelbase_max * math.sin(math.pi / 4) / (1.0 + di.tip_clearance_ratio)

    maps: dict[str, PropMap] = {}
    for _, p in props.iterrows():
        if float(p["diameter_m"]) > D_max + 1e-9:
            continue
        maps[str(p["id"])] = build_prop_map(float(p["diameter_m"]), float(p["pitch_m"]), int(p.get("blades", 2) or 2), rho, mu)

    cands: list[Candidate] = []
    for _, p in props.iterrows():
        pid = str(p["id"])
        if pid not in maps:
            continue
        pm = maps[pid]
        for _, mr in motors.iterrows():
            motor = motor_from_row(mr)
            for _, br in batts.iterrows():
                batt = battery_from_row(br)
                reasons = []
                cmin = int(mr["cells_min"]) if pd.notna(mr.get("cells_min")) else 0
                cmax = int(mr["cells_max"]) if pd.notna(mr.get("cells_max")) else 99
                if not cmin <= batt.cells_s <= cmax:
                    continue  # electrically incompatible: not a candidate at all
                m_esc_seed = di.seed_masses["escs"] / n
                m_prop = float(p["mass_kg"]) if pd.notna(p.get("mass_kg")) else di.seed_masses["props"] / n
                # first pass with seed ESC mass, then with the selected ESC
                esc_row = None
                m_esc = m_esc_seed
                for _ in range(2):
                    m_auw = (1 + k) * (m_fixed + n * (motor.mass + m_prop + m_esc) + batt.mass)
                    W = m_auw * g
                    hov = operating_point(pm, motor, batt, W / n, n, di.esc_efficiency, di.avionics_power)
                    full = full_throttle(pm, motor, batt, n, di.esc_efficiency, di.avionics_power + p_blower)
                    esc_row = pick_esc(avionics, max(full.I_motor, i_motor_peak), di.esc_current_margin)
                    m_esc = float(esc_row["mass_kg"]) if esc_row is not None else m_esc_seed
                hovg = operating_point(pm, motor, batt, (m_auw + m_pay) * g / n, n, di.esc_efficiency, di.avionics_power + p_blower)
                t_h = batt.endurance(hov.P_elec_total, di.depth_of_discharge, di.peukert_k)
                t_g = batt.endurance(hovg.P_elec_total, di.depth_of_discharge, di.peukert_k)
                tw = n * full.T / ((m_auw + m_pay) * g)
                if hov.omega >= pm.omega[-1] * 0.999:
                    reasons.append("prop map exceeded at hover")
                if full.I_motor > motor.i_max:
                    reasons.append(f"motor current {full.I_motor:.1f} > {motor.i_max:.1f} A")
                if full.V_motor * full.I_motor > motor.p_max * 1.05:
                    reasons.append("motor power limit")
                if full.I_batt > batt.i_max:
                    reasons.append(f"battery current {full.I_batt:.0f} > {batt.i_max:.0f} A")
                if t_h < req["R3"].target:
                    reasons.append("R3 endurance")
                if t_g < req["R4"].target:
                    reasons.append("R4 endurance with gripper")
                if tw < req["R5"].target:
                    reasons.append("R5 T/W")
                if not lo <= hov.throttle <= hi:
                    reasons.append(f"R6 throttle {hov.throttle:.2f}")
                cands.append(Candidate(pid, str(mr["id"]), str(br["id"]), str(esc_row["id"]) if esc_row is not None else "seed",
                                       m_auw, t_h, t_g, tw, hov.throttle, hov.P_elec_total, full.I_motor, full.I_batt,
                                       not reasons, reasons))
    _mark_pareto(cands)
    return cands, maps


def _mark_pareto(cands: list[Candidate]) -> None:
    feas = [c for c in cands if c.feasible]
    for c in feas:
        c.pareto = not any(
            (o.m_auw <= c.m_auw and o.t_hover >= c.t_hover and o.tw >= c.tw)
            and (o.m_auw < c.m_auw or o.t_hover > c.t_hover or o.tw > c.tw)
            for o in feas
        )


def choose(cands: list[Candidate], ctx: Context) -> Candidate:
    """Lightest feasible Pareto member; if none is feasible, the least-violating one."""
    feas = [c for c in cands if c.feasible and c.pareto]
    if feas:
        return min(feas, key=lambda c: (round(c.m_auw, 3), -c.t_hover))
    lo, hi = ctx.req.requirements["R6"].target

    def violation(c: Candidate) -> float:
        r = ctx.req.requirements
        v = max(0.0, (r["R3"].target - c.t_hover) / r["R3"].target)
        v += max(0.0, (r["R4"].target - c.t_hover_gripper) / r["R4"].target)
        v += max(0.0, (r["R5"].target - c.tw) / r["R5"].target)
        v += max(0.0, lo - c.throttle, c.throttle - hi) * 4.0
        v += 0.5 * sum("current" in x or "power" in x or "map" in x for x in c.reasons)
        return v + 0.05 * c.m_auw

    return min(cands, key=violation)
