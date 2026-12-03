"""Module 4 — structure (PLAN §7).

4a arm tube from the catalog (deflection R8, stress), 4b natural frequency and
Campbell diagram (R9), 4c base plate (classical laminate theory) and clamps,
4d printed parts with the across-layer knock-down, 4e landing and drop loads
(R11, leg fin as the weak link), 4f FEA cross-check via ``fea.py`` (CalculiX).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from kestrel.core import plotting
from kestrel.core.context import Context
from kestrel.core.io import load_catalog
from kestrel.core.state import DesignState
from kestrel.m1_mass.layout import ARM_ANGLES, layout

from . import beam as bm

SOURCE = "m4_structure"
CLAMP_LENGTH_D = 1.8  # clamp length / tube diameter (printed split clamp, two bolts per side)
BOLT_D = 3.0e-3  # M3 throughout (motor pattern and clamps)
BOLT_AS = 5.03e-6  # tensile stress area of M3 [m^2]
N_CLAMP_BOLTS = 4


def tube_table(ctx: Context) -> pd.DataFrame:
    t = load_catalog("tubes", ctx.catalog_dir).copy()
    t["di_m"] = t["id_m"].where(t["id_m"].notna(), t["od_m"] - 2 * t["wall_m"])
    rho = ctx.mats.materials[ctx.mats.assignments["arm_tube"]].rho
    calc = rho * math.pi / 4 * (t["od_m"] ** 2 - t["di_m"] ** 2)
    t["mu"] = pd.to_numeric(t.get("mass_per_m_kg"), errors="coerce").fillna(calc)
    return t


def size_arm(state: DesignState, ctx: Context, lay: dict, m_tip: float) -> tuple[pd.DataFrame, pd.Series]:
    di = ctx.di
    mat = ctx.mats.materials[ctx.mats.assignments["arm_tube"]]
    E = mat.E
    L = lay["L_arm"]
    F = di.k_dyn * float(state["T_max"])
    Q = float(state["Q_max"])
    f_rot_max = float(state["rpm_max"]) / 60.0
    f_hover = float(state["rpm_hover"]) / 60.0
    rows = []
    for _, t in tube_table(ctx).iterrows():
        do, dI = float(t["od_m"]), float(t["di_m"])
        I = bm.tube_I(do, dI)
        mu = float(t["mu"])
        delta = bm.tip_deflection(F, L, E, I)
        sig = bm.root_bending_stress(F, L, do, I)
        tau = bm.torsion_stress(Q, do, I)
        sf = min(mat.sigma_t / sig, (mat.tau or mat.sigma_t / 2) / max(tau, 1e-9))
        f1 = bm.f1_tip_mass(E, I, mu, L, m_tip)
        # blade-pass crossing in the hover band (2-blade: BPF = 2 f_rot)
        bpf_lo, bpf_hi = 2 * 0.85 * f_hover, 2 * 1.15 * f_hover
        bpf_ok = not (bpf_lo * (1 - di.bpf_clearance) <= f1 <= bpf_hi * (1 + di.bpf_clearance))
        ok = delta <= ctx.req.requirements["R8"].target and sf >= di.sf_static and f1 >= ctx.req.requirements["R9"].target * f_rot_max
        rows.append({"tube_id": str(t["id"]), "do": do, "di": dI, "wall": (do - dI) / 2, "mu": mu, "mass_arm": mu * lay["r_motor"],
                     "I": I, "delta_tip": delta, "sigma": sig, "tau": tau, "SF": sf, "f1": f1, "f1_ratio": f1 / f_rot_max,
                     "bpf_ok": bpf_ok, "ok": ok and bpf_ok, "ok_no_bpf": ok})
    df = pd.DataFrame(rows).sort_values("mass_arm")
    good = df[df["ok"]]
    if good.empty:
        good = df[df["ok_no_bpf"]]
    if good.empty:
        # nothing meets everything: stiffest per gram that meets R8 and SF, else stiffest
        cand = df[(df["delta_tip"] <= ctx.req.requirements["R8"].target) & (df["SF"] >= di.sf_static)]
        pick = (cand if not cand.empty else df).sort_values("f1", ascending=False).iloc[0]
    else:
        pick = good.iloc[0]
    return df, pick


def run(state: DesignState, ctx: Context) -> dict:
    env, di = ctx.env, ctx.di
    S = SOURCE
    g = env.g
    n = di.n_rotors
    lay = layout(state, ctx)
    mats = ctx.mats
    knock = di.printed_knockdown
    sf_items: dict[str, float] = {}

    # ---------------- 4a/4b arm -------------------------------------------------
    m_pod_each = float(state.get("m_motor_pods", di.seed_masses["motor_pods"])) / n
    m_tip = float(state["motor_mass"]) + float(state["prop_mass"]) + m_pod_each
    sweep, pick = size_arm(state, ctx, lay, m_tip)
    # re-evaluate with the chosen tube in the layout (tube diameter moves z levels slightly)
    state.set("tube_id", pick["tube_id"], "-", S)
    state.set("tube_do", float(pick["do"]), "m", S)
    state.set("tube_wall", float(pick["wall"]), "m", S)
    lay = layout(state, ctx)
    mat_t = mats.materials[mats.assignments["arm_tube"]]
    E, I = mat_t.E, float(pick["I"])
    L = lay["L_arm"]
    F_arm = di.k_dyn * float(state["T_max"])
    delta = bm.tip_deflection(F_arm, L, E, I)
    f1 = bm.f1_tip_mass(E, I, float(pick["mu"]), L, m_tip)
    f_rot_max = float(state["rpm_max"]) / 60.0
    sf_items["arm tube (bending, k_dyn T_max)"] = mat_t.sigma_t / bm.root_bending_stress(F_arm, L, float(pick["do"]), I)
    sf_items["arm tube (torsion, Q_max)"] = (mat_t.tau or mat_t.sigma_t / 2) / bm.torsion_stress(float(state["Q_max"]), float(pick["do"]), I)

    # ---------------- 4c base plate (CLT) and clamps ---------------------------
    mat_p = mats.materials[mats.assignments["base_plate"]]
    lam = bm.laminate_moduli(mat_p.layup_deg, mat_p.t_ply, mat_p.E1, mat_p.E2, mat_p.G12, mat_p.nu12)
    M_root = F_arm * L
    d = float(pick["do"])
    clamp_len = CLAMP_LENGTH_D * d
    b_eff = clamp_len  # plate width carrying the clamp couple
    plate_t = None
    for t in mat_p.available_t or [2e-3]:
        # the root moment is reacted by the two plates as a couple about the tube axis
        sigma_plate = M_root / ((d + t) * b_eff * t)
        # bolt bearing: couple carried by the clamp bolts spaced clamp_len apart, 2 bolts per row
        F_bolt = M_root / clamp_len / 2
        sigma_br = F_bolt / (BOLT_D * t)
        sf_p = min(mat_p.sigma_t / sigma_plate, (mat_p.bearing or mat_p.sigma_c) / sigma_br)
        if sf_p >= di.sf_static:
            plate_t = t
            break
    if plate_t is None:
        plate_t = (mat_p.available_t or [3e-3])[-1]
    sigma_plate = M_root / ((d + plate_t) * b_eff * plate_t)
    F_bolt = M_root / clamp_len / 2
    sf_items["base plate (clamp couple)"] = mat_p.sigma_t / sigma_plate
    sf_items["plate bolt bearing"] = (mat_p.bearing or mat_p.sigma_c) / (F_bolt / (BOLT_D * plate_t))
    state.set("plate_t", plate_t, "m", S)
    state.set("laminate", lam, "Pa, m", S, f"layup {mat_p.layup_deg}")
    lay = layout(state, ctx)

    # clamp: preload so the tube cannot rotate under Q_max (friction, SF on slip)
    mat_c = mats.materials[mats.assignments["arm_clamp"]]
    mu_f = mat_c.friction or 0.25
    Q_max = float(state["Q_max"])
    F_clamp_req = di.sf_static * Q_max / (mu_f * (math.pi / 2) * (d / 2))  # total clamp force
    preload = F_clamp_req / N_CLAMP_BOLTS
    bolt = mats.materials[mats.assignments["bolts"]]
    sf_items["clamp bolt (preload)"] = 0.75 * bolt.sigma_t * BOLT_AS / preload  # 75 % proof utilisation limit
    # printed clamp: bolt head bearing on PA-CF (washer OD 7 mm) and tube contact pressure
    A_washer = math.pi / 4 * (7e-3**2 - 3.4e-3**2)
    sf_items["clamp (printed, washer bearing)"] = (mat_c.bearing or mat_c.sigma_t) * knock / (preload / A_washer)
    p_contact = F_clamp_req / (d * clamp_len)
    sf_items["tube crush (clamp contact)"] = (mat_t.sigma_c or mat_t.sigma_t) * 0.25 / p_contact  # transverse ~ 25 % of axial
    clamp_wall = max(di.printed_wall_min * 3, 2.5e-3)
    rho_c = mat_c.rho
    clamp_vol = math.pi * ((d / 2 + clamp_wall) ** 2 - (d / 2) ** 2) * clamp_len + 2 * (clamp_len * 2 * clamp_wall * 6e-3)
    state.set("clamp_params", {"bolt_d": BOLT_D, "wall": clamp_wall, "length": clamp_len, "preload": preload,
                               "n_bolts": N_CLAMP_BOLTS, "mu": mu_f}, "m, N", S)
    state.set("m_arm_clamps", n * clamp_vol * rho_c, "kg", S)

    # ---------------- 4d printed parts ------------------------------------------
    # motor pod: thrust through 4 motor screws into the PA-CF pod floor (bearing)
    mat_pod = mats.materials[mats.assignments["motor_pod"]]
    t_floor = di.seed_dims["pod_base_t"]
    sf_items["motor pod (screw bearing)"] = (mat_pod.bearing or mat_pod.sigma_t) * knock / (F_arm / 4 / (BOLT_D * t_floor))
    mo_d, mo_h = float(state["motor_outer_d"]), float(state["motor_height"])
    pod_vol = (math.pi * (mo_d / 2 + 2e-3) ** 2 * t_floor + math.pi * ((d / 2 + clamp_wall) ** 2 - (d / 2) ** 2) * mo_d
               + 0.5 * math.pi * (mo_d / 2) ** 2 * di.printed_wall_min * 4)
    state.set("m_motor_pods", n * pod_vol * mat_pod.rho, "kg", S)
    # canopy: membrane stress under 2x cruise dynamic pressure suction
    cp = state.get("canopy_params")
    mat_can = mats.materials[mats.assignments["canopy"]]
    if cp:
        q2 = 0.5 * env.rho * (2 * di.cruise_speed) ** 2
        sig_can = q2 * 0.5 * max(cp["W"], cp["H"]) / (2 * cp["t_shell"])
        sf_items["canopy (aero suction, membrane)"] = mat_can.sigma_t * knock / sig_can

    # ---------------- 4e legs: landing limit load, breakaway notch, 1 m drop ------
    W_land = (float(state["m_auw"]) + di.payload.mass) * g
    F_limit_leg = di.landing_load_factor * W_land / n
    ang = math.radians(di.leg_load_angle_deg)
    mat_leg = mats.materials[mats.assignments["leg_fin"]]
    E_leg = mat_leg.E
    sigma_leg_allow = mat_leg.sigma_t * knock  # weakest: across layers (fin printed upright)
    pl = di.payload
    r_leg = max(lay["r_clamp"] + clamp_len / 2 + 0.005, pl.diameter / 2 + 0.02)
    h_leg = abs(lay["z_leg_bottom"]) - d / 2
    leg_tc = 0.18
    leg_chord = None
    for c in np.arange(0.020, 0.081, 0.002):
        sec = bm.naca_section(c, leg_tc)
        M = F_limit_leg * math.sin(ang) * h_leg
        sig = M * (sec["t"] / 2) / sec["I_weak"] + F_limit_leg * math.cos(ang) / sec["A"]
        if sigma_leg_allow / sig >= di.sf_static:
            leg_chord = float(c)
            break
    if leg_chord is None:
        leg_chord = 0.080
    sec = bm.naca_section(leg_chord, leg_tc)
    sig_lim = F_limit_leg * math.sin(ang) * h_leg * (sec["t"] / 2) / sec["I_weak"] + F_limit_leg * math.cos(ang) / sec["A"]
    sf_items["leg fin (3 g landing)"] = sigma_leg_allow / sig_lim
    # breakaway notch: leg breaks at leg_break_ratio x limit load
    F_break = di.leg_break_ratio * F_limit_leg
    # notch depth from the root section modulus needed to fail at F_break
    Z_needed = F_break * math.sin(ang) * h_leg / sigma_leg_allow
    t_notch = math.sqrt(6 * Z_needed / (0.6 * leg_chord))  # rectangular-ish ligament of 0.6 c
    notch_depth = max((sec["t"] - t_notch) / 2, 0.0)
    # 1 m drop: leg + arm compliance, energy method
    k_leg = 1.0 / (h_leg / (E_leg * sec["A"]) + math.sin(ang) ** 2 * h_leg**3 / (3 * E_leg * sec["I_weak"]))
    a_leg = r_leg - lay["r_clamp"]
    k_arm_at_leg = 3 * E * I / max(a_leg, 1e-3) ** 3
    k_one = 1.0 / (1.0 / k_leg + 1.0 / k_arm_at_leg)
    delta_st = W_land / (n * k_one)
    F_impact = bm.impact_force(W_land / g, g, di.drop_height, delta_st)
    legs_break = F_impact / n > F_break
    F_frame = min(F_impact / n, F_break)  # load per leg reaching the frame
    # arm root bending from the leg force at a_leg, plus leg lateral moment
    M_arm_drop = F_frame * math.cos(ang) * a_leg + F_frame * math.sin(ang) * h_leg
    sf_drop_arm = mat_t.sigma_t / (M_arm_drop * (d / 2) / I)
    sf_drop_plate = mat_p.sigma_t / (M_arm_drop / ((d + plate_t) * b_eff * plate_t))
    drop_ok = bool(min(sf_drop_arm, sf_drop_plate) >= 1.0)
    leg_xy = [[r_leg * math.cos(a), r_leg * math.sin(a)] for a in ARM_ANGLES]
    leg_vol = sec["A"] * h_leg
    state.set("leg_params", {"chord": leg_chord, "tc": leg_tc, "height": h_leg, "notch_depth": notch_depth,
                             "z_bottom": lay["z_leg_bottom"], "z_top": -d / 2, "r": r_leg, "xy": leg_xy}, "m", S)
    state.set("m_leg_fins", n * leg_vol * mat_leg.rho, "kg", S)

    # ---------------- arm masses ----------------------------------------------------
    state.set("m_arm_tubes", n * float(pick["mu"]) * lay["r_motor"], "kg", S)
    state.set("m_plates", 2 * _plate_area(cp, lay) * plate_t * mat_p.rho, "kg", S, "base plate + battery tray")


    sf_min_item = min(sf_items, key=sf_items.get)
    s = state.set
    s("L_arm", L, "m", S)
    s("delta_tip", delta, "m", S, "k_dyn T_max at the tip, beam theory")
    s("f1_arm", f1, "Hz", S, "tip-mass corrected")
    s("f1_ratio", f1 / f_rot_max, "-", S)
    s("f_rotor_max", f_rot_max, "Hz", S)
    s("campbell_ok", bool(pick["bpf_ok"]) and f1 >= ctx.req.requirements["R9"].target * f_rot_max, "-", S)
    s("SF_items", sf_items, "-", S)
    s("SF_min", sf_items[sf_min_item], "-", S, sf_min_item)
    s("F_impact", F_impact, "N", S, "1 m drop, all legs, energy method")
    s("F_leg_break", F_break, "N", S)
    s("legs_break_on_drop", bool(legs_break), "-", S)
    s("SF_drop_frame", min(sf_drop_arm, sf_drop_plate), "-", S, "arm/plate under the load the legs let through")
    s("drop_ok", drop_ok, "-", S)
    s("tube_sweep", sweep.to_dict(orient="records"), "-", S)

    # ---------------- 4f FEA cross-check (after L_arm & co. are written) -----------
    fea = {"ran": False, "reason": "fea.py not available"}
    try:
        from . import fea as fea_mod

        if ctx.run_external and hasattr(fea_mod, "run_arm_fea"):
            fea = fea_mod.run_arm_fea(state, ctx)
    except Exception as exc:  # pragma: no cover
        fea = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
    if fea.get("ran"):
        fea["delta_ratio"] = fea["delta_tip"] / delta
        if fea.get("f1"):
            fea["f1_ratio"] = fea["f1"] / f1
    state.set("fea_report", fea, "-", S)

    if ctx.plots:
        _plots(state, ctx, sweep, pick, m_tip, sf_items)
    return {"tube": pick["tube_id"], "delta_tip_mm": delta * 1000, "f1_Hz": f1, "f1_ratio": f1 / f_rot_max,
            "plate_t_mm": plate_t * 1000, "SF_min": sf_items[sf_min_item], "SF_min_item": sf_min_item,
            "F_impact": F_impact, "legs_break": legs_break, "drop_ok": drop_ok, "fea": fea}


def _plate_area(cp: dict | None, lay: dict) -> float:
    if not cp:
        return 0.2 * 0.1
    # footprint of the canopy at the plate level (ellipse), clipped to the clamp radius
    return math.pi / 4 * min(cp["L"], 2 * lay["r_clamp"] * 1.2) * min(cp["W"], 2 * lay["r_clamp"])


def _plots(state, ctx, sweep, pick, m_tip, sf_items):
    S = SOURCE
    f_rot_max = state["rpm_max"] / 60.0
    # tube sweep
    fig, (a1, a2) = plotting.figure(1, 2, size=(9.6, 3.9))
    for ok, mk, lab in ((True, "o", "meets R8, R9, SF"), (False, "x", "fails")):
        d = sweep[sweep["ok"] == ok]
        a1.scatter(d["mass_arm"] * 1000, d["delta_tip"] * 1000, marker=mk, label=lab)
        a2.scatter(d["mass_arm"] * 1000, d["f1"], marker=mk, label=lab)
    a1.axhline(ctx.req.requirements["R8"].target * 1000, color="k", ls="--", lw=1, label="R8 limit")
    a2.axhline(ctx.req.requirements["R9"].target * f_rot_max, color="k", ls="--", lw=1, label="R9: 1.3 f_rot,max")
    for a in (a1, a2):
        a.plot(pick["mass_arm"] * 1000, pick["delta_tip"] * 1000 if a is a1 else pick["f1"], "p", ms=13, mfc="none",
               mec=plotting.color(6), mew=2, label="chosen")
        a.set_xlabel("Tube mass per arm [g]")
        a.legend(fontsize=8)
    a1.set_ylabel("Tip deflection [mm]")
    a1.set_title("4a: deflection at k_dyn T_max")
    a2.set_ylabel("First bending frequency [Hz]")
    a2.set_title("4b: f1 with motor + prop tip mass")
    plotting.save(fig, "tube_sweep", S)

    # Campbell diagram
    rpm = np.linspace(0.15, 1.05, 50) * state["rpm_max"]
    fr = rpm / 60.0
    fig, ax = plotting.figure(size=(6.4, 4.2))
    ax.plot(rpm, fr, label="1P (rotor)")
    ax.plot(rpm, 2 * fr, label="2P (blade pass)")
    f1 = state["f1_arm"]
    m_beam = float(pick["mu"]) * state["L_arm"]
    f2 = f1 * bm.f2_ratio_tip_mass(m_tip, m_beam)
    ax.axhline(f1, color=plotting.color(3), lw=2, label=f"arm mode 1: {f1:.0f} Hz")
    if f2 < 3 * fr[-1]:
        ax.axhline(f2, color=plotting.color(4), lw=2, label=f"arm mode 2: {f2:.0f} Hz")
    ax.axvspan(0.85 * state["rpm_hover"], 1.15 * state["rpm_hover"], color="#BBBBBB", alpha=0.35, label="hover band")
    ax.axvline(state["rpm_max"], color="k", ls=":", lw=1)
    ax.set_xlabel("Rotor speed [rpm]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title("Campbell diagram — arm modes vs rotor orders")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, max(2.2 * fr[-1], f1 * 1.2))
    plotting.save(fig, "campbell", S)

    # safety factors
    fig, ax = plotting.figure(size=(6.8, 4.0))
    k = sorted(sf_items, key=sf_items.get)
    v = [min(sf_items[i], 20) for i in k]
    cols = [plotting.color(6) if sf_items[i] < ctx.di.sf_static else plotting.color(4) for i in k]
    ax.barh(k, v, color=cols)
    ax.axvline(ctx.di.sf_static, color="k", ls="--", lw=1, label="R10: SF = 2")
    ax.set_xlabel("Static safety factor [-] (clipped at 20)")
    ax.set_title("R10 — safety factors")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0)
    plotting.save(fig, "safety_factors", S)
