"""Module 3 — aerodynamics (PLAN §6).

3a arm fairing vs round tube in the downwash, 3b canopy shape optimisation,
3c drag build-up and forward-flight power with the rotor H-force from blade
element theory in edgewise flow, 3d cruise tilt and canopy incidence, 3e CFD
case generation (``cfd.py``, run separately because it is expensive).
"""

from __future__ import annotations

import math

import numpy as np

from kestrel.core import plotting
from kestrel.core.context import Context
from kestrel.core.state import DesignState
from kestrel.m1_mass.layout import layout
from kestrel.m2_propulsion.bemt import Prop, bemt_edgewise
from kestrel.m2_propulsion.motor import Motor

from . import canopy as cn
from . import fairing as fr

SOURCE = "m3_aero"

# interference factors (Hoerner), part drag coefficients on the stated area
IF = {"canopy": 0.05, "arms": 0.20, "pods": 0.10, "legs": 0.10, "gripper": 0.10, "payload": 0.05}
CD_POD = 0.80  # short cylinder (motor + pod) side-on
CD_GRIPPER = 0.50  # revolved fairing, frontal area
CD_PAYLOAD_EDGE = 1.0  # disk edge-on
CD_SIDE_BODY = 0.80  # elongated body in cross flow, on side area
CD_TOP = 1.10  # vertical flow on the plan area (flat bodies)


def drag_items(state: DesignState, ctx: Context, canopy: cn.Canopy, lay: dict, V: float, payload: bool = False) -> dict:
    """Drag [N] of every part at speed V, flow along +x (canopy aligned with the flow)."""
    rho, mu, nu = ctx.env.rho, ctx.env.mu, ctx.env.nu
    q = 0.5 * rho * V**2
    d = lay["d_tube"]
    faired = bool(state.get("arm_fairing", False))
    chord = float(state.get("arm_chord", d))
    L_arm = lay["L_arm"]
    items = {}
    items["canopy"] = canopy.drag(V, rho, mu) * (1 + IF["canopy"])
    # arms at +-45 deg: cross-flow principle, normal component sin(45)
    s45 = math.sin(math.pi / 4)
    if faired:
        cd_a, width = fr.CD_FAIRING_CROSSFLOW, chord
    else:
        cd_a, width = fr.CD_TUBE, d
    items["arms"] = 4 * q * cd_a * width * L_arm * s45**3 * (1 + IF["arms"])
    mo_d = float(state.get("motor_outer_d", ctx.di.seed_dims["motor_outer_d"]))
    mo_h = float(state.get("motor_height", ctx.di.seed_dims["motor_height"]))
    items["motor_pods"] = 4 * q * CD_POD * mo_d * (mo_h + ctx.di.seed_dims["pod_base_t"] + d) * (1 + IF["pods"])
    legp = state.get("leg_params")
    if legp:
        t_leg = legp["chord"] * legp["tc"]
        h_leg = legp["height"]
        cd_leg = fr.naca_cd_thickness(legp["tc"], max(V, 1.0), legp["chord"], nu)
    else:
        h_leg, t_leg, cd_leg = abs(lay["z_leg_bottom"]), 0.006, 0.15
    items["leg_fins"] = 4 * q * cd_leg * t_leg * h_leg * (1 + IF["legs"])
    R_g = float(state.get("R_g", 0.045))
    h_g = abs(lay["z_gripper_face"] - lay["z_base_plate"])
    items["gripper"] = q * CD_GRIPPER * 2 * R_g * h_g * (1 + IF["gripper"])
    if payload:
        pl = ctx.di.payload
        items["payload"] = q * CD_PAYLOAD_EDGE * pl.diameter * pl.thickness * (1 + IF["payload"])
    return items


def drag_areas(state: DesignState, ctx: Context, canopy: cn.Canopy, lay: dict) -> tuple[float, float, float]:
    """C_D A for flow along body x, y and z (rotors excluded), for M6."""
    V = ctx.di.cruise_speed
    q = 0.5 * ctx.env.rho * V**2
    cda_x = sum(drag_items(state, ctx, canopy, lay, V).values()) / q
    # side: canopy as an elongated body in cross flow, arms symmetric (X layout)
    side_area = math.pi * canopy.L * canopy.H / 4
    cda_y = cda_x - canopy.drag(V, ctx.env.rho, ctx.env.mu) / q + CD_SIDE_BODY * side_area
    # vertical: plan areas of canopy, arms, gripper
    plan = math.pi * canopy.L * canopy.W / 4 + 4 * lay["L_arm"] * float(state.get("arm_chord", lay["d_tube"]) if state.get("arm_fairing") else lay["d_tube"])
    plan += math.pi * float(state.get("R_g", 0.045)) ** 2
    cda_z = CD_TOP * plan
    return cda_x, cda_y, cda_z


def forward_flight(state: DesignState, ctx: Context, canopy: cn.Canopy, lay: dict, speeds: np.ndarray, payload: bool = False,
                   cd_scale: float = 1.0, mass_scale: float = 1.0):
    """Trim at each speed: thrust, tilt and rotor speed with BE edgewise rotors.

    `cd_scale` and `mass_scale` multiply the body drag and the flying mass (used by the M8 sensitivity study).
    """
    env, di = ctx.env, ctx.di
    n = di.n_rotors
    m = (float(state["m_auw"]) + (di.payload.mass if payload else 0.0)) * mass_scale
    W = m * env.g
    prop = Prop(float(state["prop_D"]), float(state["prop_pitch"]), di.blades)
    motor = Motor(float(state["motor_kv"]), float(state["motor_rm"]), float(state["motor_i0"]), float(state["motor_mass"]))
    out = {k: [] for k in ("V", "theta", "omega", "T", "H", "P_shaft", "P_elec", "D_body", "eta_motor")}
    omega = float(state["omega_hover"])
    for V in speeds:
        D_body = cd_scale * sum(drag_items(state, ctx, canopy, lay, max(V, 1e-3), payload).values()) if V > 0 else 0.0
        theta = math.atan2(D_body, W)
        res = None
        for _ in range(25):
            res = bemt_edgewise(prop, omega, V, theta, env.rho, env.mu, n_psi=16)
            # force balance (body pitched nose-down by theta)
            T_req = (W * math.cos(theta) + D_body * math.sin(theta)) / n
            theta_new = math.atan2(D_body + n * res.H * math.cos(theta), W - n * res.H * math.sin(theta))
            omega *= math.sqrt(T_req / max(res.T, 1e-6)) ** 0.8
            if abs(res.T - T_req) < 1e-3 * T_req and abs(theta_new - theta) < 1e-5:
                theta = theta_new
                break
            theta = 0.5 * (theta + theta_new)
        Q = res.Q
        eta = motor.efficiency(omega, Q)
        P_elec = n * res.P / max(eta * di.esc_efficiency, 1e-3) + di.avionics_power
        for k, v in zip(out, (V, theta, omega, res.T, res.H, n * res.P, P_elec, D_body, eta)):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def min_power_speed(ff: dict) -> float:
    """Speed of minimum electrical power, refined with a parabola through the grid minimum and its neighbours."""
    V, P = ff["V"], ff["P_elec"]
    i = int(np.argmin(P))
    V_mp = float(V[i])
    if 0 < i < len(V) - 1:
        a2, a1, _ = np.polyfit(V[i - 1 : i + 2], P[i - 1 : i + 2], 2)
        if a2 > 0:
            V_mp = float(-a1 / (2 * a2))
    return V_mp


def _optimise_canopy(state, ctx, lay, L_wb_start):
    di, env = ctx.di, ctx.env
    R = float(state["prop_D"]) / 2
    rho_shell = ctx.mats.materials[ctx.mats.assignments["canopy"]].rho
    w_per_kg = 1.5 * float(state.get("P_hover", 180.0)) / float(state["m_auw"])
    box = lay["inner_box"]
    L_wb = L_wb_start
    tail = di.tail_angle_max_deg
    note = ""
    while True:
        res = cn.optimise(box, L_wb, R, di.cruise_speed, env.rho, env.mu, di.printed_wall_min, rho_shell, w_per_kg,
                          di.canopy_clearance, di.disk_clearance, tail, n_starts=4 if ctx.fast else 10)
        if res:
            return res, L_wb, tail, note
        if L_wb + 0.005 <= di.wheelbase_max + 1e-9:
            L_wb += 0.005
            continue
        if tail < 45.0:  # cannot widen further: accept a blunter tail and say so
            tail += 5.0
            note = f"tail angle limit relaxed to {tail:.0f} deg at the maximum wheelbase"
            continue
        raise RuntimeError("M3: no canopy holds the internal box between the prop disks")


def run(state: DesignState, ctx: Context) -> dict:
    env, di = ctx.env, ctx.di
    S = SOURCE
    lay = layout(state, ctx)

    # ---- 3b canopy (may push the wheelbase out so the disks clear it) ------
    L_wb0 = float(state.get("L_wheelbase_prop", state["L_wheelbase"]))
    cands, L_wb, tail_used, note = _optimise_canopy(state, ctx, lay, L_wb0)
    best = cands[0][1]
    best.z_center = lay["inner_box"]["z_center"]
    if abs(L_wb - float(state["L_wheelbase"])) > 1e-9:
        state.set("L_wheelbase", L_wb, "m", S,
                  "widened by M3 so the prop disks clear the canopy" if L_wb > L_wb0 + 1e-9 else "prop minimum")
        lay = layout(state, ctx)
    state.set("L_wheelbase_canopy", L_wb, "m", S, "minimum wheelbase for canopy-disk clearance")

    # clamp radius: canopy outline along the arm direction (45 deg), at z = 0
    xs = np.linspace(0, best.L / 2 + 0.05, 400)
    hw = best.half_width_at_x(xs)
    # ellipse section at z = 0 relative to z_center: y_half = hw * sqrt(1 - (z0/b)^2)
    b = np.maximum(0.5 * best.H * best.f(best.x_center + best.x_max_frac * best.L - xs), 1e-6)
    yz = hw * np.sqrt(np.clip(1 - (best.z_center / b) ** 2, 0, 1))
    inside = yz >= xs  # points on the 45 deg line inside the outline
    r_clamp = float(xs[inside][-1] * math.sqrt(2)) if np.any(inside) else 0.03
    state.set("r_clamp", r_clamp, "m", S, "canopy wall along the arm direction")
    lay = layout(state, ctx)

    # ---- 3a arm fairing ------------------------------------------------------
    prof = state["induced_velocity_profile"]
    r_vi, v_i = np.asarray(prof["r"]), np.asarray(prof["v_i"])
    R = float(state["prop_D"]) / 2
    z_arm = lay["z_rotor"]
    r_pod = 0.5 * float(state["motor_outer_d"]) + 0.003
    L_cover = max(min(R, lay["L_arm"]) - r_pod, 0.0)
    rho_f = ctx.mats.materials[ctx.mats.assignments["arm_fairing"]].rho
    opts = fr.evaluate(r_vi, v_i, R, z_arm, float(state["T_hover"]), lay["d_tube"], L_cover, di.printed_wall_min,
                       rho_f, env.rho, env.nu, env.g, di.n_rotors, max(r_pod, float(r_vi[0])))
    tube = opts[0]
    best_f = min(opts[1:], key=lambda o: o.objective)
    use_fairing = best_f.objective < tube.objective
    chosen = best_f if use_fairing else tube
    state.set("arm_fairing", bool(use_fairing), "-", S,
              f"tube {tube.objective * 1000:.1f} g-eq vs best fairing {best_f.objective * 1000:.1f} g-eq (n (dT/g + m))")
    state.set("arm_chord", chosen.chord, "m", S)
    state.set("arm_tc", chosen.tc, "-", S)
    state.set("thrust_loss_arm", chosen.loss_frac, "-", S, "per arm, fraction of hover thrust")
    state.set("thrust_loss_tube", tube.loss_frac, "-", S)
    state.set("thrust_loss_fairing", best_f.loss_frac, "-", S)
    state.set("m_arm_fairings", di.n_rotors * chosen.mass, "kg", S)
    state.set("fairing_options", [o.__dict__ for o in opts], "-", S)

    # ---- canopy outputs -----------------------------------------------------
    rho_c = ctx.mats.materials[ctx.mats.assignments["canopy"]].rho
    state.set("m_canopy", best.shell_volume * rho_c, "kg", S)
    state.set("canopy_volume", best.volume, "m^3", S)
    state.set("canopy_S_wet", best.S_wet, "m^2", S)
    state.set("CD_body", best.cd_front(di.cruise_speed, env.rho, env.mu), "-", S, "canopy, on frontal area")
    state.set("canopy_candidates", [dict(c.params(), objective=J, CD=c.cd_front(di.cruise_speed, env.rho, env.mu),
                                         mass=c.shell_volume * rho_c, fineness=c.fineness) for J, c in cands[:3]], "-", S)
    state.set("canopy_tail_limit_deg", tail_used, "deg", S, note)

    # ---- 3c/3d drag build-up and forward-flight power ----------------------
    speeds = np.arange(0.0, 20.01, 1.0 if not ctx.fast else 2.5)
    ff = forward_flight(state, ctx, best, lay, speeds)
    V_mp = min_power_speed(ff)
    # best range: tangent from the origin (min P/V, V > 0)
    with np.errstate(divide="ignore"):
        ppv = np.where(ff["V"] > 0, ff["P_elec"] / np.maximum(ff["V"], 1e-6), np.inf)
    i_br = int(np.argmin(ppv))
    Vc = di.cruise_speed
    th_c = float(np.interp(Vc, ff["V"], ff["theta"]))
    best.incidence_deg = math.degrees(th_c)  # canopy nose-up relative to the frame = cruise pitch
    state.set("canopy_params", best.params(), "m", S, "incidence_deg > 0: canopy nose raised relative to body x")
    items = drag_items(state, ctx, best, lay, Vc)
    H_c = float(np.interp(Vc, ff["V"], ff["H"]))
    D_total_c = sum(items.values()) + di.n_rotors * H_c
    state.set("drag_breakdown_cruise", dict(items, rotor_H=di.n_rotors * H_c), "N", S)
    state.set("D_total_cruise", D_total_c, "N", S)
    state.set("theta_cruise", th_c, "rad", S, "tan(theta) = D_total / W with rotor H-force")
    state.set("D_total_V", {"V": ff["V"], "D_body": ff["D_body"], "H_rotors": di.n_rotors * ff["H"]}, "m/s, N", S)
    state.set("P_forward_V", {"V": ff["V"], "P_elec": ff["P_elec"], "P_shaft": ff["P_shaft"], "theta": ff["theta"]}, "m/s, W, rad", S)
    state.set("V_min_power", V_mp, "m/s", S)
    state.set("V_best_range", float(ff["V"][i_br]), "m/s", S)
    state.set("P_cruise", float(np.interp(Vc, ff["V"], ff["P_elec"])), "W", S)
    state.set("k_H", H_c / Vc if Vc > 0 else 0.0, "N s/m", S, "per rotor, H ~ k_H V")
    cda = drag_areas(state, ctx, best, lay)
    state.set("CdA_x", cda[0], "m^2", S)
    state.set("CdA_y", cda[1], "m^2", S)
    state.set("CdA_z", cda[2], "m^2", S)

    # ---- 3e CFD case files (run happens in the pipeline with --cfd) --------
    cfd_written = []
    try:
        from . import cfd  # written by the CAD/CFD work package

        if ctx.run_external and hasattr(cfd, "write_case") and state.get("cad_files"):
            for case in (1, 2):
                cfd_written.append(str(cfd.write_case(state, ctx, case=case, level="coarse")))
    except Exception as exc:  # pragma: no cover - optional
        ctx.log(f"  M3: CFD case files not written ({exc})")
    state.set("cfd_cases", cfd_written, "-", S)

    if ctx.plots:
        _plots(state, ctx, best, cands, opts, ff, items, lay)
    return {"canopy": {k: round(v, 4) if isinstance(v, float) else v for k, v in best.params().items()},
            "CD_body": state["CD_body"], "m_canopy": state["m_canopy"], "arm_fairing": use_fairing,
            "thrust_loss_arm": chosen.loss_frac, "V_min_power": V_mp, "theta_cruise_deg": math.degrees(th_c),
            "D_total_cruise": D_total_c, "L_wheelbase": L_wb}


def _plots(state, ctx, best, cands, opts, ff, items, lay):
    S = SOURCE
    # canopy candidates: side and top view
    fig, (a1, a2) = plotting.figure(2, 1, size=(6.6, 5.6))
    for i, (J, c) in enumerate(cands[:3]):
        s = np.linspace(0, c.L, 200)
        x = c.x_of_s(s) * 1000
        lw = 2.0 if i == 0 else 1.0
        a1.plot(x, 0.5 * c.H * c.f(s) * 1000, color=plotting.color(i), lw=lw, label=f"#{i + 1}: L/d={c.fineness:.2f}, J={J:.1f} W")
        a1.plot(x, -0.5 * c.H * c.f(s) * 1000, color=plotting.color(i), lw=lw)
        a2.plot(x, 0.5 * c.W * c.f(s) * 1000, color=plotting.color(i), lw=lw)
        a2.plot(x, -0.5 * c.W * c.f(s) * 1000, color=plotting.color(i), lw=lw)
    box = lay["inner_box"]
    for ax, h in ((a1, box["H"]), (a2, box["W"])):
        ax.add_patch(plotting.plt.Rectangle((-box["L"] / 2 * 1000, -h / 2 * 1000), box["L"] * 1000, h * 1000, fill=False, ls="--", ec="k"))
        ax.set_aspect("equal")
    # prop disks in the top view
    R = float(state["prop_D"]) / 2
    m = float(state["L_wheelbase"]) / 2 * math.sqrt(0.5)
    th = np.linspace(0, 2 * math.pi, 200)
    for sx in (-1, 1):
        for sy in (-1, 1):
            a2.plot((sx * m + R * np.cos(th)) * 1000, (sy * m + R * np.sin(th)) * 1000, color="#909090", lw=0.8)
    a2.set_xlim(-best.L * 700, best.L * 700)
    a2.set_ylim(-best.L * 400, best.L * 400)
    a1.set_ylabel("z [mm]")
    a1.set_title("Canopy candidates (side view) and internal box")
    a1.legend(fontsize=8, loc="upper right")
    a2.set_xlabel("x [mm]")
    a2.set_ylabel("y [mm]")
    a2.set_title("Top view with prop disks")
    plotting.save(fig, "canopy_candidates", S)

    # arm options
    fig, ax = plotting.figure(size=(6.4, 3.8))
    fo = [o for o in opts if o.kind == "fairing"]
    ax.plot([o.tc for o in fo], [o.objective * 1000 for o in fo], "o-", label="NACA 00xx fairing: n (dT/g + m)")
    ax.plot([o.tc for o in fo], [4 * o.dT / ctx.env.g * 1000 for o in fo], "s--", label="fairing: thrust loss only")
    ax.axhline(opts[0].objective * 1000, color=plotting.color(1), lw=1.5, label="round tube: n dT/g")
    ax.set_xlabel("Thickness ratio t/c [-]")
    ax.set_ylabel("Equivalent mass, 4 arms [g]")
    ax.set_title("Arm fairing trade: downwash blockage vs fairing mass")
    ax.legend(fontsize=8)
    plotting.save(fig, "arm_fairing_trade", S)

    # power vs speed
    fig, (a1, a2) = plotting.figure(1, 2, size=(9.6, 3.8))
    a1.plot(ff["V"], ff["P_elec"], "o-", ms=3, label="electrical power")
    a1.axvline(state["V_min_power"], color=plotting.color(1), ls="--", lw=1, label=f"V_mp = {state['V_min_power']:.1f} m/s")
    a1.axvline(state["V_best_range"], color=plotting.color(4), ls=":", lw=1.2, label=f"V_br = {state['V_best_range']:.1f} m/s")
    a1.set_xlabel("Airspeed [m/s]")
    a1.set_ylabel("Power [W]")
    a1.set_title("Forward-flight power (BE trim)")
    a1.legend(fontsize=8)
    a2.plot(ff["V"], ff["D_body"], label="body drag build-up")
    a2.plot(ff["V"], 4 * ff["H"], label="rotor H-force (4 rotors)")
    a2.plot(ff["V"], np.rad2deg(ff["theta"]) / 10, "--", label="tilt / 10 [deg]")
    a2.set_xlabel("Airspeed [m/s]")
    a2.set_ylabel("Force [N]")
    a2.set_title("Drag and cruise tilt")
    a2.legend(fontsize=8)
    plotting.save(fig, "power_vs_speed", S)

    # drag breakdown at cruise
    fig, ax = plotting.figure(size=(6.4, 3.6))
    br = dict(items)
    br["rotor H (4)"] = 4 * float(np.interp(ctx.di.cruise_speed, ff["V"], ff["H"]))
    k = sorted(br, key=br.get)
    ax.barh(k, [br[i] for i in k], color=plotting.color(0))
    ax.set_xlabel(f"Drag at {ctx.di.cruise_speed:.0f} m/s [N]")
    ax.set_title("Drag build-up at cruise")
    ax.grid(axis="y", alpha=0)
    plotting.save(fig, "drag_breakdown", S)
