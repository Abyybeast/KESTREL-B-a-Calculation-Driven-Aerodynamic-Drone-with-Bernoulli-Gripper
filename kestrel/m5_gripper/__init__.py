"""Module 5 — Bernoulli gripper (PLAN §8).

Sizes the disc, inlet, operating gap and blower so the lift holds the R2
payload with SF_g on (g + a_z,max), checks lateral hold by rim pads, the rotor
downwash on the payload, and compares with a vortex gripper (5f); the better
lift per watt that meets the requirement is kept.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from kestrel.core import plotting
from kestrel.core.context import Context
from kestrel.core.io import load_catalog, parse_curve
from kestrel.core.state import DesignState
from kestrel.core.units import speed_of_sound

from . import radial as rd

SOURCE = "m5_gripper"
CD_PLATE = 1.17


def _defaults(gm: dict) -> dict:
    d = {"k_turn": 0.2, "k_duct": 1.0, "duct_d": 0.02, "disc_t_min": 0.003, "fairing_wall": 0.0008, "fairing_clearance": 0.003,
         "mach_max": 0.3,
         "r0_min": 0.003, "r0_max": 0.015, "rim_coverage": 0.95, "downwash_spill": 0.3, "vortex_tip_speed": 80.0,
         "vortex_kappa": 0.7, "vortex_cm": 0.04, "vortex_motor_eff": 0.7, "vortex_motor_mass": 0.025, "vortex_gap_scale": 0.05,
         "misc_mass": 0.010, "selection": "lift_per_watt"}
    d.update(gm or {})
    return d


def run(state: DesignState, ctx: Context) -> dict:
    env, di = ctx.env, ctx.di
    S = SOURCE
    gm = _defaults(di.gripper_model)
    rho, mu, g = env.rho, env.mu, env.g
    pl = di.payload
    R_p = pl.diameter / 2
    R_g = gm["rim_coverage"] * R_p
    a_z = float(state.get("a_z_max", di.a_z_seed))
    a_xy = float(state.get("a_xy_max", di.a_xy_seed))
    F_req = di.gripper_safety_factor * pl.mass * (g + a_z)
    N_req = di.gripper_safety_factor * pl.mass * a_xy / pl.friction_coefficient
    F_hold = pl.mass * g + N_req  # lift at the pad gap so friction holds a_xy
    a_snd = speed_of_sound(env.temperature_k)
    hs = np.geomspace(0.03e-3, 3.0e-3, 160)
    w_per_kg = 1.5 * float(state.get("P_hover", 180.0)) / float(state.get("m_auw", di.seed_auw))
    mat_disc = ctx.mats.materials[ctx.mats.assignments["gripper_disc"]]
    mat_fair = ctx.mats.materials[ctx.mats.assignments["gripper_fairing"]]

    blowers = load_catalog("blowers", ctx.catalog_dir)
    designs = []
    for _, b in blowers.iterrows():
        q, dp = parse_curve(b.get("curve_q_m3s")), parse_curve(b.get("curve_dp_pa"))
        if len(q) < 2 or len(q) != len(dp):
            if pd.notna(b.get("q_max_m3s")) and pd.notna(b.get("dp_max_pa")):
                qm, pm = float(b["q_max_m3s"]), float(b["dp_max_pa"])
                q = list(np.linspace(0, qm, 6))
                dp = list(pm * (1 - (np.array(q) / qm) ** 2))  # quadratic fan law when no curve is given
            else:
                continue
        fan = rd.FanCurve(q, dp)
        for r0 in np.linspace(gm["r0_min"], gm["r0_max"], 7):
            Q, F, dps = rd.lift_curve(fan, hs, r0, R_g, rho, mu, gm["k_turn"], gm["k_duct"], gm["duct_d"])
            i_pk = int(np.argmax(F))
            F_pk = float(F[i_pk])
            h_star = rd.stable_root(hs, F, F_hold)
            ok = F_pk >= F_req and h_star is not None
            mach = float(rd.u(r0, np.interp(h_star, hs, Q), h_star) / a_snd) if h_star else float("nan")
            if ok and mach > gm["mach_max"]:
                ok = False
            P = float(b["p_max_w"]) if pd.notna(b.get("p_max_w")) else float("nan")
            m_b = float(b["mass_kg"])
            designs.append({"blower_id": str(b["id"]), "r0": float(r0), "F_peak": F_pk, "h_peak": float(hs[i_pk]),
                            "h_star": h_star, "mach": mach, "ok": bool(ok), "P": P, "m_blower": m_b,
                            "score": P + w_per_kg * m_b, "Q": Q, "F": F, "dp": dps, "fan": fan, "row": b})
    feasible = [d for d in designs if d["ok"]]
    bern = min(feasible, key=lambda d: d["score"]) if feasible else (max(designs, key=lambda d: d["F_peak"]) if designs else None)

    # ---- 5f vortex alternative ------------------------------------------------
    R_v = 0.9 * R_g
    h_pad_v = 0.3e-3
    F_v = float(rd.vortex_lift(h_pad_v, R_v, gm["vortex_tip_speed"], gm["vortex_kappa"], rho, gm["vortex_gap_scale"]))
    P_v = rd.vortex_power(R_v, gm["vortex_tip_speed"], rho, gm["vortex_cm"], gm["vortex_motor_eff"])
    vortex_ok = F_v >= max(F_req, F_hold)
    bern_ok = bool(bern and bern["ok"])
    lpw_b = bern["F_peak"] / bern["P"] if bern and bern["P"] > 0 else 0.0
    lpw_v = F_v / P_v
    sel = str(gm["selection"]).lower()
    if sel == "bernoulli" or (sel == "vortex" and not vortex_ok and bern_ok):
        gtype = "bernoulli"
    elif sel == "vortex" and vortex_ok:
        gtype = "vortex"
    elif bern_ok and (not vortex_ok or lpw_b >= lpw_v):  # PLAN 5f: keep the better lift per watt
        gtype = "bernoulli"
    elif vortex_ok:
        gtype = "vortex"
    else:
        gtype = "bernoulli"  # neither meets R2: keep the primary concept and report the shortfall

    # ---- geometry, mass, curves for the chosen type ----------------------------
    disc_t = gm["disc_t_min"]
    wall = gm["fairing_wall"]
    if gtype == "bernoulli" and bern:
        r0 = bern["r0"]
        h_star = bern["h_star"] if bern["h_star"] else bern["h_peak"] * 0.6
        F_curve = bern["F"]
        Q_op = float(np.interp(h_star, hs, bern["Q"]))
        dp_op = float(np.interp(h_star, hs, bern["dp"]))
        P_g = bern["P"]
        m_drive = bern["m_blower"]
        row = bern["row"]
        blower_d = float(row["outer_d_m"]) if pd.notna(row.get("outer_d_m")) else di.seed_dims["blower_d"]
        blower_l = float(row["length_m"]) if pd.notna(row.get("length_m")) else di.seed_dims["blower_l"]
        F_cap = bern["F_peak"]
        blower_id = bern["blower_id"]
    else:
        r0 = 0.0
        h_star = h_pad_v
        F_curve = rd.vortex_lift(hs, R_v, gm["vortex_tip_speed"], gm["vortex_kappa"], rho, gm["vortex_gap_scale"])
        Q_op = dp_op = 0.0
        P_g = P_v
        m_drive = gm["vortex_motor_mass"]
        blower_d, blower_l = 2 * R_v * 0.6, 0.025
        F_cap = F_v
        blower_id = "vortex_impeller"
    k_gap = float(np.gradient(F_curve, hs)[int(np.argmin(np.abs(hs - h_star)))])
    m_disc = math.pi * (R_g**2 - r0**2) * disc_t * mat_disc.rho
    # the fairing is as wide as the disc, or as the blower plus its clearance (wall included) when that is wider
    r_f = max(R_g, blower_d / 2 + gm["fairing_clearance"])
    # duct under the blower, the blower, and the gap over it for the socket-bolt nuts under the base plate (M1 layout)
    h_f = blower_l + di.seed_dims["gripper_duct_l"] + di.frame.nut_h
    m_fair = (2 * math.pi * r_f * h_f + math.pi * r_f**2) * wall * mat_fair.rho
    m_bought = m_drive + gm["misc_mass"]  # blower/impeller drive + duct, wiring (not CAD solids)
    m_grip = m_bought + m_disc + m_fair
    cap_kg = F_cap / (di.gripper_safety_factor * (g + a_z))

    # ---- 5e downwash -------------------------------------------------------------
    v_i = float(state.get("v_i_mean", 5.0))
    V_d = gm["downwash_spill"] * v_i
    A_exp = math.pi * max(R_p**2 - R_g**2, 0.0)
    F_dw = 0.5 * rho * V_d**2 * CD_PLATE * A_exp
    F_op = float(np.interp(h_star, hs, F_curve))
    dw_ratio = F_dw / max(F_op, 1e-9)
    lat_cap = pl.friction_coefficient * max(F_op - pl.mass * g, 0.0)

    s = state.set
    s("gripper_type", gtype, "-", S, f"lift/W Bernoulli {lpw_b:.3f} N/W, vortex {lpw_v:.3f} N/W")
    s("R_g", R_g, "m", S)
    s("r_0", r0, "m", S)
    s("h_star", h_star, "m", S, "pad height = operating gap on the stable branch")
    s("F_lift_curve", {"h": hs, "F": F_curve}, "m, N", S)
    s("F_peak", F_cap, "N", S)
    s("k_gap", k_gap, "N/m", S)
    s("Q_blower", Q_op, "m^3/s", S)
    s("dp_blower", dp_op, "Pa", S)
    s("P_blower", P_g, "W", S)
    s("blower_id", blower_id, "-", S)
    s("F_required", F_req, "N", S, f"SF_g m_p (g + a_z,max), a_z = {a_z:.2f} m/s^2")
    s("F_lateral_required", N_req * pl.friction_coefficient, "N", S)
    s("F_lateral_capacity", lat_cap, "N", S)
    s("gripper_payload_capacity", cap_kg, "kg", S)
    s("F_downwash", F_dw, "N", S, "spill estimate outside the disks — confirm with CFD case 3")
    s("downwash_ratio", dw_ratio, "-", S)
    s("mach_r0", bern["mach"] if bern else float("nan"), "-", S)
    s("m_gripper", m_grip, "kg", S)
    s("blower_mass", m_bought, "kg", S, "drive + misc_mass; M1 adds the CAD gripper solids to this once M7 has run")
    s("gripper_dims", {"disc_t": disc_t, "blower_d": blower_d, "blower_l": blower_l,
                       "duct_l": di.seed_dims["gripper_duct_l"], "fairing_h": h_f, "fairing_r": r_f, "pad_h": h_star,
                       "duct_d": gm["duct_d"], "fairing_wall": wall}, "m", S)
    s("gripper_compare", {"bernoulli": {"F": bern["F_peak"] if bern else 0.0, "P": bern["P"] if bern else 0.0,
                                         "ok": bern_ok, "lift_per_watt": lpw_b},
                          "vortex": {"F": F_v, "P": P_v, "ok": bool(vortex_ok), "lift_per_watt": lpw_v}}, "N, W", S)
    s("gripper_designs", [{k: v for k, v in d.items() if k not in ("Q", "F", "dp", "fan", "row")} for d in designs], "-", S)
    from kestrel.m1_mass.layout import layout  # noqa: PLC0415

    s("z_gripper_face", layout(state, ctx)["z_gripper_face"], "m", S)

    if ctx.plots and bern:
        _plots(state, ctx, bern, hs, R_g, F_req, F_hold, gm, (R_v, h_pad_v, F_v, P_v, gtype))
    return {"type": gtype, "blower": blower_id, "r0_mm": r0 * 1000, "h_star_mm": h_star * 1000, "F_peak": F_cap,
            "F_required": F_req, "capacity_kg": cap_kg, "P_blower": P_g, "m_gripper": m_grip,
            "downwash_ratio": dw_ratio, "bernoulli_ok": bern_ok, "vortex_ok": bool(vortex_ok), "lpw_b": lpw_b, "lpw_v": lpw_v}


def _plots(state, ctx, bern, hs, R_g, F_req, F_hold, gm, vortex):
    S = SOURCE
    rho, mu = ctx.env.rho, ctx.env.mu
    r0 = bern["r0"]
    h_b = bern["h_star"] if bern["h_star"] else 0.6 * bern["h_peak"]  # Bernoulli operating gap
    fig, ax = plotting.figure(size=(6.6, 4.4))
    Qop = float(np.interp(h_b, hs, bern["Q"]))
    for i, f in enumerate((0.5, 0.75, 1.0, 1.25)):
        Q = f * Qop
        F = [rd.lift(h, Q, r0, R_g, rho, mu) for h in hs]
        ax.plot(hs * 1000, F, color=plotting.color(i), lw=1.0, ls="--", label=f"Q = {Q * 60000:.0f} L/min (fixed)")
    ax.plot(hs * 1000, bern["F"], color="k", lw=2.0, label=f"blower {plotting.part_name(bern['blower_id'], ctx.catalog_dir)} operating line")
    ax.axhline(F_req, color=plotting.color(6), lw=1.2, label=f"$F_{{required}}$ = {F_req:.2f} N")
    ax.axhline(F_hold, color=plotting.color(4), lw=1.2, ls=":", label="hold (weight + lateral friction)")
    ax.plot(h_b * 1000, F_hold, "o", ms=8, mfc="none", mec="k", mew=1.5, label=f"h* = {h_b * 1000:.2f} mm")
    ax.set_xscale("log")
    ax.set_xlabel("Gap h [mm]")
    ax.set_ylabel("Lift on payload [N]")
    ax.set_ylim(min(-1.0, np.min(bern["F"]) * 0.2), max(np.max(bern["F"]), F_req) * 1.3)
    ax.set_title(f"5a: Bernoulli lift vs gap, $R_g$ = {R_g * 1000:.0f} mm, $r_0$ = {r0 * 1000:.1f} mm")
    ax.legend(fontsize=7, loc="center left")
    plotting.save(fig, "lift_vs_gap", S)

    # pressure distribution at h*
    fig, ax = plotting.figure(size=(6.4, 3.8))
    r = np.linspace(r0, R_g, 300)
    h = h_b
    Q = float(np.interp(h, hs, bern["Q"]))
    ax.plot(r * 1000, rd.pressure(r, Q, h, r0, R_g, rho, mu), label="total")
    ax.plot(r * 1000, 0.5 * rho * (rd.u(R_g, Q, h) ** 2 - rd.u(r, Q, h) ** 2), "--", label="inertial (suction)")
    ax.plot(r * 1000, rd.dp_visc(r, Q, h, R_g, mu), ":", label="viscous (push)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Radius [mm]")
    ax.set_ylabel("Gauge pressure on payload [Pa]")
    ax.set_title(f"Pressure in the gap at h* = {h * 1000:.2f} mm, Q = {Q * 60000:.0f} L/min")
    ax.legend(fontsize=8)
    plotting.save(fig, "gap_pressure", S)

    # fan curve vs system curves
    fig, ax = plotting.figure(size=(6.4, 3.8))
    qq = np.linspace(0, bern["fan"].q_max, 100)
    ax.plot(qq * 60000, bern["fan"](qq), "k", lw=2, label=f"fan curve {plotting.part_name(bern['blower_id'], ctx.catalog_dir)}")
    for i, hh in enumerate((0.5 * h, h, 2 * h, 4 * h)):
        ax.plot(qq * 60000, [rd.system_dp(q, hh, r0, R_g, rho, mu, gm["k_turn"], gm["k_duct"], gm["duct_d"]) for q in qq],
                color=plotting.color(i), label=f"system, h = {hh * 1000:.2f} mm")
    ax.set_ylim(0, bern["fan"].dp.max() * 1.2)
    ax.set_xlabel("Flow [L/min]")
    ax.set_ylabel("Pressure rise [Pa]")
    ax.set_title("5d: blower operating point")
    ax.legend(fontsize=8)
    plotting.save(fig, "blower_operating_point", S)

    # 5f: Bernoulli vs vortex
    R_v, h_pad, F_v, P_v, gtype = vortex
    fig, (a1, a2) = plotting.figure(1, 2, size=(9.0, 3.8))
    a1.plot(hs * 1000, bern["F"], color=plotting.color(0), lw=1.8, label=f"Bernoulli ({plotting.part_name(bern['blower_id'], ctx.catalog_dir)})")
    a1.plot(hs * 1000, rd.vortex_lift(hs, R_v, gm["vortex_tip_speed"], gm["vortex_kappa"], rho, gm["vortex_gap_scale"]),
            color=plotting.color(1), lw=1.8, label="vortex impeller (model)")
    a1.axhline(F_req, color=plotting.color(6), ls="--", lw=1.2, label="$F_{required}$")
    a1.set_xscale("log")
    a1.set_xlabel("Gap h [mm]")
    a1.set_ylabel("Lift [N]")
    a1.set_title("Lift vs gap")
    a1.legend(fontsize=7)
    names = ["Bernoulli", "Vortex"]
    lpw = [bern["F_peak"] / bern["P"] if bern["P"] > 0 else 0.0, F_v / P_v]
    bars = a2.bar(names, lpw, color=[plotting.color(0), plotting.color(1)], edgecolor="k", lw=0.6, width=0.55)
    for b, v, P in zip(bars, lpw, (bern["P"], P_v)):
        a2.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f} N/W\n({P:.0f} W)", ha="center", va="bottom", fontsize=8)
    a2.set_ylim(0, max(lpw) * 1.35)
    a2.set_ylabel("Peak lift per watt [N/W]")
    a2.set_title(f"5f: selected = {gtype}")
    plotting.save(fig, "bernoulli_vs_vortex", S)
