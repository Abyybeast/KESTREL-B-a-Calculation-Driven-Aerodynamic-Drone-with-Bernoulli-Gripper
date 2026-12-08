"""±10 % sensitivity study on the converged design (PLAN §11).

The design (prop, motor, battery, blade arms, hub) is frozen; one input at a time is
perturbed and the outputs that carry requirements are recomputed with the same
models the design modules use:

* hover endurance, T/W and hover throttle — BEMT prop map + motor circuit + battery (M2 functions)
* minimum-power speed — trimmed forward flight with edgewise BEMT (M3 `forward_flight`)
* arm tip deflection and f1 ratio — beam formulas (exact scaling: delta ~ 1/E, f1 ~ sqrt(E))
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from kestrel.core.context import Context
from kestrel.core.io import load_catalog
from kestrel.core.state import DesignState
from kestrel.core.units import air_density, air_viscosity
from kestrel.m2_propulsion.search import PropMap, battery_from_row, build_prop_map, full_throttle, motor_from_row, operating_point


@dataclasses.dataclass
class Case:
    name: str  # parameter label for the plot
    level: str  # "-10%", "+10%", "hot day"
    m: float = 1.0  # flying-mass factor
    eff: float = 1.0  # prop efficiency factor (torque / eff at the same thrust)
    cd: float = 1.0  # body drag factor
    E: float = 1.0  # arm tube modulus factor
    rho: float | None = None  # air density override
    mu: float | None = None


def cases(ctx: Context) -> list[Case]:
    T_hot = ctx.env.hot_day_temperature_k
    rho_hot = air_density(ctx.env.p_atm, T_hot)
    out = []
    for lv, f in (("-10%", 0.9), ("+10%", 1.1)):
        out += [Case("All-up mass", lv, m=f), Case("Prop efficiency", lv, eff=f), Case("Body drag coefficient", lv, cd=f),
                Case("Tube modulus E", lv, E=f), Case("Air density", lv, rho=ctx.env.rho * f)]
    out.append(Case("Air density", f"hot day {T_hot - 273.15:.0f} C", rho=rho_hot, mu=air_viscosity(T_hot)))
    return out


def _ctx_with_air(ctx: Context, rho: float, mu: float) -> Context:
    req = ctx.req.model_copy(deep=True)
    req.environment.rho = rho
    req.environment.mu = mu
    return dataclasses.replace(ctx, req=req, plots=False, verbose=False)


class HoverModel:
    """Re-evaluates the frozen propulsion set at perturbed mass, efficiency and density."""

    def __init__(self, state: DesignState, ctx: Context):
        di = ctx.di
        self.ctx, self.n = ctx, di.n_rotors
        mot = load_catalog("motors", ctx.catalog_dir).set_index("id").loc[state["motor_id"]].copy()
        bat = load_catalog("batteries", ctx.catalog_dir).set_index("id").loc[state["battery_id"]].copy()
        mot["id"], bat["id"] = state["motor_id"], state["battery_id"]
        self.motor, self.batt = motor_from_row(mot), battery_from_row(bat)
        self.D, self.pitch = float(state["prop_D"]), float(state["prop_pitch"])
        self.m_size = float(state["T_hover"]) * self.n / ctx.env.g  # mass M2 sized for (incl. margin)
        self.p_blower = float(state.get("P_blower", di.blower_power_seed))
        self._maps: dict[float, PropMap] = {}

    def prop_map(self, rho: float, mu: float) -> PropMap:
        key = round(rho, 6)
        if key not in self._maps:
            self._maps[key] = build_prop_map(self.D, self.pitch, self.ctx.di.blades, rho, mu)
        return self._maps[key]

    def __call__(self, m: float = 1.0, eff: float = 1.0, rho: float | None = None, mu: float | None = None) -> dict:
        ctx, di, n, g = self.ctx, self.ctx.di, self.n, self.ctx.env.g
        pm0 = self.prop_map(rho or ctx.env.rho, mu or ctx.env.mu)
        pm = PropMap(pm0.prop, pm0.omega, pm0.T, pm0.Q / eff)
        mass = self.m_size * m
        hov = operating_point(pm, self.motor, self.batt, mass * g / n, n, di.esc_efficiency, di.avionics_power)
        hovg = operating_point(pm, self.motor, self.batt, (mass + di.payload.mass) * g / n, n, di.esc_efficiency,
                               di.avionics_power + self.p_blower)
        full = full_throttle(pm, self.motor, self.batt, n, di.esc_efficiency, di.avionics_power + self.p_blower)
        return {"t_hover": self.batt.endurance(hov.P_elec_total, di.depth_of_discharge, di.peukert_k),
                "t_hover_gripper": self.batt.endurance(hovg.P_elec_total, di.depth_of_discharge, di.peukert_k),
                "tw_ratio": n * full.T / ((mass + di.payload.mass) * g),
                "throttle_hover": hov.throttle}


def forward_outputs(state: DesignState, ctx: Context, case: Case) -> dict:
    """Minimum-power speed and the R7 cruise power excess for one case."""
    from kestrel.m1_mass.layout import layout  # noqa: PLC0415
    from kestrel.m3_aero import cruise_power_excess, forward_flight, min_power_speed  # noqa: PLC0415

    c = _ctx_with_air(ctx, case.rho or ctx.env.rho, case.mu or ctx.env.mu)
    speeds = np.arange(4.0, 16.01, 2.0 if ctx.fast else 1.0)
    ff = forward_flight(state, c, layout(state, c), speeds, cd_scale=case.cd, mass_scale=case.m)
    return {"V_min_power": min_power_speed(ff), "cruise_power_excess": cruise_power_excess(ff, ctx.di.cruise_speed)}


def run_study(state: DesignState, ctx: Context) -> dict:
    hm = HoverModel(state, ctx)
    base_h = hm()
    base = dict(base_h)
    base_f = forward_outputs(state, ctx, Case("base", "base"))
    base.update(base_f)
    base["delta_tip"] = float(state["delta_tip"])
    base["f1_ratio"] = float(state["f1_ratio"])
    rows = []
    for c in cases(ctx):
        out = {}
        if c.m != 1 or c.eff != 1 or c.rho is not None:
            out.update(hm(c.m, c.eff, c.rho, c.mu))
        else:
            out.update(base_h)
        if c.m != 1 or c.cd != 1 or c.rho is not None:
            out.update(forward_outputs(state, ctx, c))
        else:
            out.update(base_f)
        out["delta_tip"] = base["delta_tip"] / c.E
        out["f1_ratio"] = base["f1_ratio"] * math.sqrt(c.E)
        for k, v in out.items():
            req = next((r for r in ctx.req.requirements.values() if r.quantity == k), None)
            ok = req.check(v)[0] if req else None
            rows.append({"parameter": c.name, "level": c.level, "output": k, "value": float(v), "baseline": float(base[k]),
                         "change": float(v / base[k] - 1) if base[k] else float("nan"), "requirement_met": ok})
    # model self-check: the frozen re-evaluation must reproduce the M2 numbers
    recon = {k: abs(base_h[k] / float(state[k]) - 1) for k in ("t_hover", "tw_ratio", "throttle_hover") if state.get(k)}
    return {"baseline": base, "rows": rows, "reconstruction_error": recon}
