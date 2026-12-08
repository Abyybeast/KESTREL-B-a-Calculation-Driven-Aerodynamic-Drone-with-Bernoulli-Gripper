"""Module 2 — propulsion sizing (PLAN §5).

Picks the prop, motor and battery that meet R3-R6 at the lowest mass and fixes
the motor-to-motor distance (wheelbase) that M3 and M4 build around.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from kestrel.core import plotting
from kestrel.core.context import Context
from kestrel.core.io import load_catalog
from kestrel.core.state import DesignState
from kestrel.core.units import rad_s_to_rpm
from kestrel.m1_mass.layout import layout, wheelbase_body_min

from .battery import Battery, simple_endurance
from .bemt import bemt_axial, hover_power_momentum, ideal_hover_power, induced_velocity_hover
from .search import battery_from_row, choose, full_throttle, motor_from_row, operating_point, search

SOURCE = "m2_propulsion"


def wheelbase(D: float, tip_ratio: float) -> float:
    """Motor-to-motor distance with the tip clearance c_tip = tip_ratio D between neighbouring disks:
    L = (D + c_tip) / sin(pi/4)."""
    return (D + tip_ratio * D) / math.sin(math.pi / 4)


def _avionics_mass(av: pd.DataFrame | None, seed: float) -> tuple[float, str]:
    if av is None or av.empty:
        return seed, "seed"
    total, ids = 0.0, []
    for cat in ("fc", "gps", "rx", "telemetry", "pm"):
        rows = av[av["category"].astype(str).str.lower() == cat]
        if not rows.empty:
            r = rows.sort_values("mass_kg").iloc[0]
            total += float(r["mass_kg"])
            ids.append(str(r["id"]))
    return (total, ",".join(ids)) if ids else (seed, "seed")


def run(state: DesignState, ctx: Context) -> dict:
    env, di = ctx.env, ctx.di
    rho, mu, g, n = env.rho, env.mu, env.g, di.n_rotors
    m_fixed = float(state.get("m_fixed", sum(v for k, v in di.seed_masses.items()
                                                 if k not in ("motors", "props", "escs", "battery"))))
    p_blower = float(state.get("P_blower", di.blower_power_seed))
    cands, maps = search(ctx, m_fixed, p_blower, rho, mu, i_motor_peak=float(state.get("I_motor_peak", 0.0)))
    if not cands:
        raise RuntimeError("M2: no electrically compatible prop x motor x battery combination in the catalog")
    best = choose(cands, ctx)

    props = load_catalog("props", ctx.catalog_dir).set_index("id")
    motors = load_catalog("motors", ctx.catalog_dir).set_index("id")
    batts = load_catalog("batteries", ctx.catalog_dir).set_index("id")
    try:
        av = load_catalog("avionics", ctx.catalog_dir)
    except FileNotFoundError:
        av = None
    pr, mr, br = props.loc[best.prop_id], motors.loc[best.motor_id], batts.loc[best.battery_id]
    mr, br = mr.copy(), br.copy()
    mr["id"], br["id"] = best.motor_id, best.battery_id
    motor = motor_from_row(mr)
    batt: Battery = battery_from_row(br)
    pm = maps[best.prop_id]
    D, pitch = float(pr["diameter_m"]), float(pr["pitch_m"])

    m_esc = di.seed_masses["escs"] / n
    if av is not None and best.esc_id != "seed":
        m_esc = float(av.set_index("id").loc[best.esc_id, "mass_kg"])
    m_av, av_ids = _avionics_mass(av, di.seed_masses["avionics"])
    m_prop = float(pr["mass_kg"]) if pd.notna(pr.get("mass_kg")) else di.seed_masses["props"] / n

    m_auw = best.m_auw
    T_h = m_auw * g / n
    hov = operating_point(pm, motor, batt, T_h, n, di.esc_efficiency, di.avionics_power)
    hovg = operating_point(pm, motor, batt, (m_auw + di.payload.mass) * g / n, n, di.esc_efficiency, di.avionics_power + p_blower)
    full = full_throttle(pm, motor, batt, n, di.esc_efficiency, di.avionics_power + p_blower)
    res = bemt_axial(pm.prop, hov.omega, rho, mu)

    # momentum vs BEMT on hover shaft power (gate of Phase 2)
    P_ideal = ideal_hover_power(T_h, D, rho)
    P_mom_shaft = P_ideal / di.figure_of_merit_seed
    P_bemt_shaft = res.P
    agree = abs(P_mom_shaft - P_bemt_shaft) / P_bemt_shaft
    P_mom_elec = hover_power_momentum(m_auw, g, n, D, rho, res.FM, hov.eta_motor, di.esc_efficiency) + di.avionics_power

    # rotor inertia: prop as a tapered rod, motor bell as a thin ring
    J_prop = 0.6 * m_prop * D**2 / 12.0
    mo_d = float(mr["outer_d_m"]) if pd.notna(mr.get("outer_d_m")) else di.seed_dims["motor_outer_d"]
    mo_h = float(mr["height_m"]) if pd.notna(mr.get("height_m")) else di.seed_dims["motor_height"]
    J_bell = 0.35 * motor.mass * (mo_d / 2) ** 2
    tau = motor.time_constant(J_prop + J_bell, pm.k_Q(hov.omega), hov.omega)

    # A longer arm only adds mass and drag (M4), so the frame is as short as the clearances allow: the
    # prop-to-prop tip clearance, and the same clearance from each disk to the hub body in plan (with no
    # canopy the battery corners and the plates are the nearest parts; plates of this pass's hub).
    L_wb_prop = wheelbase(D, di.tip_clearance_ratio)
    bdims = sorted((d if not math.isnan(d) else sd for d, sd in zip(
        batt.dims, (di.seed_dims["battery_l"], di.seed_dims["battery_w"], di.seed_dims["battery_h"]))), reverse=True)
    L_wb_body = wheelbase_body_min(D, di.tip_clearance_ratio * D, bdims, layout(state, ctx)["plate"]["half_side"])
    L_wb = max(L_wb_prop, L_wb_body)

    t_simple = simple_endurance(batt.capacity_ah, batt.v_nom, hov.P_elec_total, di.depth_of_discharge)
    S = SOURCE
    s = state.set
    s("prop_id", best.prop_id, "-", S)
    s("motor_id", best.motor_id, "-", S)
    s("battery_id", best.battery_id, "-", S)
    s("esc_id", best.esc_id, "-", S)
    s("avionics_ids", av_ids, "-", S)
    s("prop_D", D, "m", S)
    s("prop_pitch", pitch, "m", S)
    s("prop_mass", m_prop, "kg", S)
    s("prop_hub_d", float(pr["hub_d_m"]) if pd.notna(pr.get("hub_d_m")) else 0.1 * D, "m", S)
    s("motor_mass", motor.mass, "kg", S)
    s("esc_mass", m_esc, "kg", S)
    s("avionics_mass", m_av, "kg", S)
    s("battery_mass", batt.mass, "kg", S)
    s("motor_kv", motor.kv_rpm, "rpm/V", S)
    s("motor_rm", motor.rm, "ohm", S)
    s("motor_i0", motor.i0, "A", S)
    s("motor_outer_d", mo_d, "m", S)
    s("motor_height", mo_h, "m", S)
    s("motor_bolt_circle", float(mr["bolt_circle_m"]) if pd.notna(mr.get("bolt_circle_m")) else 0.45 * mo_d, "m", S)
    # catalog geometry of the motor for the detailed CAD model (only what the datasheet gives)
    for key, col, scale, unit in (("motor_stator_d", "stator_d_mm", 1e-3, "m"), ("motor_stator_h", "stator_h_mm", 1e-3, "m"),
                                  ("motor_shaft_d", "shaft_d_m", 1.0, "m"), ("motor_total_h", "total_height_m", 1.0, "m"),
                                  ("motor_slots", "slots", 1.0, "-"), ("motor_poles", "poles", 1.0, "-")):
        if pd.notna(mr.get(col)):
            s(key, float(mr[col]) * scale, unit, S)
    s("prop_blades", int(pr["blades"]) if pd.notna(pr.get("blades")) else 2, "-", S)
    s("battery_v_nom", batt.v_nom, "V", S)
    s("battery_capacity", batt.capacity_ah, "Ah", S)
    s("battery_r_pack", batt.r_pack, "ohm", S)
    s("battery_cells", [batt.cells_s, batt.cells_p], "-", S)
    s("battery_dims", bdims, "m", S, "[L, W, H], longest first, lying flat")
    s("battery_i_max", batt.i_max, "A", S)
    s("rpm_hover", rad_s_to_rpm(hov.omega), "rpm", S)
    s("omega_hover", hov.omega, "rad/s", S)
    s("rpm_max", rad_s_to_rpm(full.omega), "rpm", S)
    s("omega_max", full.omega, "rad/s", S)
    s("T_hover", T_h, "N", S)
    s("T_hover_payload", hovg.T, "N", S)
    s("T_max", full.T, "N", S)
    s("Q_max", full.Q, "N m", S)
    s("Q_hover", hov.Q, "N m", S)
    s("k_T", pm.k_T(hov.omega), "N/(rad/s)^2", S)
    s("k_Q", pm.k_Q(hov.omega), "N m/(rad/s)^2", S)
    s("tau_motor", tau, "s", S)
    s("J_rotor", J_prop + J_bell, "kg m^2", S)
    s("I_motor_hover", hov.I_motor, "A", S)
    s("I_motor_max", full.I_motor, "A", S)
    s("I_batt_max", full.I_batt, "A", S)
    s("P_hover", hov.P_elec_total, "W", S, "electrical, all rotors + avionics")
    s("P_hover_gripper", hovg.P_elec_total, "W", S, "with payload and blower")
    s("P_hover_ideal", n * P_ideal, "W", S)
    s("P_hover_momentum", P_mom_elec, "W", S)
    s("P_shaft_bemt", n * P_bemt_shaft, "W", S)
    s("P_shaft_momentum", n * P_mom_shaft, "W", S)
    s("bemt_momentum_agreement", agree, "-", S, "|P_mom(FM seed) - P_BEMT| / P_BEMT")
    s("FM_bemt", res.FM, "-", S)
    s("CT_hover", res.CT, "-", S)
    s("CP_hover", res.CP, "-", S)
    s("eta_motor_hover", hov.eta_motor, "-", S)
    s("t_hover", best.t_hover, "s", S)
    s("t_hover_simple", t_simple, "s", S, "PLAN formula 0.8 C V / P")
    s("t_hover_gripper", best.t_hover_gripper, "s", S)
    s("throttle_hover", hov.throttle, "-", S)
    s("throttle_hover_gripper", hovg.throttle, "-", S)
    s("tw_ratio", best.tw, "-", S, "n T_max / ((m_auw + m_payload) g)")
    s("L_wheelbase_prop", L_wb_prop, "m", S, "tip-clearance minimum for this prop")
    s("L_wheelbase_body", L_wb_body, "m", S, "disks clear the battery corners and the plates by the tip clearance")
    s("L_wheelbase", L_wb, "m", S)
    s("induced_velocity_profile", {"r": res.r, "v_i": res.v_i}, "m, m/s", S)
    s("v_i_mean", induced_velocity_hover(T_h, D, rho), "m/s", S)
    s("prop_map", {"omega": pm.omega, "T": pm.T, "Q": pm.Q}, "rad/s, N, N m", S)
    s("polar_source", pm.prop.polar.source, "-", S)
    s("m2_feasible", best.feasible, "-", S, "; ".join(best.reasons))
    s("pareto_front", [c.as_dict() for c in cands if c.pareto], "-", S)
    s("n_candidates", len(cands), "-", S)

    if ctx.plots:
        _plots(cands, best, pm, motor, batt, res, state, ctx)
    return {"prop": best.prop_id, "motor": best.motor_id, "battery": best.battery_id, "m_auw": m_auw,
            "t_hover_min": best.t_hover / 60, "t_hover_gripper_min": best.t_hover_gripper / 60, "tw": best.tw,
            "throttle": hov.throttle, "FM": res.FM, "bemt_vs_momentum": agree, "feasible": best.feasible,
            "reasons": best.reasons, "L_wheelbase": L_wb}


def _plots(cands, best, pm, motor, batt, res, state, ctx) -> None:
    S = SOURCE
    # Pareto: AUW vs endurance
    fig, ax = plotting.figure(size=(6.6, 4.4))
    inf = [c for c in cands if not c.feasible]
    fe = [c for c in cands if c.feasible and not c.pareto]
    pa = sorted([c for c in cands if c.pareto], key=lambda c: c.m_auw)
    ax.scatter([c.m_auw for c in inf], [c.t_hover / 60 for c in inf], s=8, color="#A0A0A0", label="rejected (R3-R6 / limits)")
    sc = ax.scatter([c.m_auw for c in fe], [c.t_hover / 60 for c in fe], s=16, c=[c.tw for c in fe], cmap="parula", label="feasible")
    if pa:
        ax.plot([c.m_auw for c in pa], [c.t_hover / 60 for c in pa], "o-", color=plotting.color(1), ms=5, label="Pareto front")
    ax.plot(best.m_auw, best.t_hover / 60, "p", ms=14, mfc="none", mec=plotting.color(6), mew=2, label="chosen")
    ax.axhline(ctx.req.requirements["R3"].target / 60, color="k", ls="--", lw=1)
    ax.axvline(ctx.req.requirements["R1"].target, color="k", ls=":", lw=1)
    if fe:
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("Thrust-to-weight ratio [-]")
    ax.set_xlabel("All-up mass [kg]")
    ax.set_ylabel("Hover endurance, gripper off [min]")
    ax.set_title("M2 catalog search — prop x motor x battery")
    ax.legend(loc="lower right")
    plotting.save(fig, "pareto", S)

    # thrust and power vs RPM: BEMT vs momentum
    fig, (a1, a2) = plotting.figure(1, 2, size=(9.0, 3.8))
    rpm = rad_s_to_rpm(pm.omega)
    a1.plot(rpm, pm.T, label="BEMT")
    a1.axhline(state["T_hover"], color="k", ls="--", lw=1, label="hover")
    a1.axhline(state["T_max"], color=plotting.color(1), ls=":", lw=1.2, label="max (full throttle)")
    a1.set_xlabel("Rotor speed [rpm]")
    a1.set_ylabel("Thrust per rotor [N]")
    a1.set_title(f"{plotting.part_name(best.prop_id, ctx.catalog_dir)}: thrust")
    a1.legend()
    P_bemt = pm.Q * pm.omega
    P_mom = np.array([ideal_hover_power(t, pm.prop.D, ctx.env.rho) for t in pm.T]) / ctx.di.figure_of_merit_seed
    a2.plot(rpm, P_bemt, label="BEMT shaft power")
    a2.plot(rpm, P_mom, "--", label=f"momentum, FM={ctx.di.figure_of_merit_seed}")
    a2.set_xlabel("Rotor speed [rpm]")
    a2.set_ylabel("Shaft power per rotor [W]")
    a2.set_title(f"FM (BEMT, hover) = {res.FM:.3f}")
    a2.legend()
    plotting.save(fig, "thrust_power_vs_rpm", S)

    # induced velocity and angle of attack along the blade
    fig, a1 = plotting.figure(size=(6.4, 3.8))
    a1.plot(res.r * 1000, res.v_i, label="induced velocity $v_i(r)$")
    a1.set_xlabel("Radius [mm]")
    a1.set_ylabel("Induced velocity [m/s]")
    a3 = a1.twinx()
    a3.plot(res.r * 1000, np.rad2deg(res.alpha), color=plotting.color(1), label="angle of attack")
    a3.set_ylabel("Angle of attack [deg]", color=plotting.color(1))
    a3.grid(False)
    a1.set_title("Hover blade loading (BEMT, Prandtl tip loss)")
    plotting.save(fig, "induced_velocity", S)

    # motor map: thrust, current, efficiency vs throttle
    thr = np.linspace(0.15, 1.0, 40)
    T, I, eta = [], [], []
    for d in thr:
        w = motor.omega_at_voltage(d * batt.v_nom, pm.k_Q(pm.omega[len(pm.omega) // 2]))
        w = motor.omega_at_voltage(d * batt.v_nom, pm.k_Q(w))
        Q = float(pm.torque(w))
        T.append(float(pm.thrust(w)))
        I.append(motor.current(Q))
        eta.append(motor.efficiency(w, Q))
    fig, a1 = plotting.figure(size=(6.4, 4.0))
    a1.plot(thr * 100, np.array(T) / ctx.env.g * 1000, label="thrust")
    a1.axvspan(ctx.req.requirements["R6"].target[0] * 100, ctx.req.requirements["R6"].target[1] * 100, color=plotting.color(4), alpha=0.12, label="R6 window")
    a1.axhline(state["T_hover"] / ctx.env.g * 1000, color="k", ls="--", lw=1, label="hover thrust")
    a1.set_xlabel("Throttle [%]")
    a1.set_ylabel("Thrust per motor [gf]")
    a2 = a1.twinx()
    a2.plot(thr * 100, I, color=plotting.color(1), label="current")
    a2.set_ylabel("Motor current [A]", color=plotting.color(1))
    a2.grid(False)
    a1.legend(loc="upper left")
    a1.set_title(f"Motor map: {plotting.part_name(best.motor_id, ctx.catalog_dir)} on {batt.cells_s}S")
    plotting.save(fig, "motor_map", S)
