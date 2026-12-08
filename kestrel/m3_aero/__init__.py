"""Module 3 — aerodynamics (PLAN §6).

3a blade arm in the downwash and in forward flight, segment by segment (``arm_aero.py``; the blade itself is
sized in M4 — iteration 1 uses the seed blade: constant chord arm_c_root, thickness arm_t_root), 3b hub
body (battery on the box girder, no canopy) as a sharp-edged block, 3c drag build-up and forward-flight
power with the rotor H-force from blade element theory in edgewise flow, 3d cruise tilt, 3e CFD case
generation (``cfd.py``, run separately because it is expensive).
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

from . import arm_aero as aa
from . import fairing as fr

SOURCE = "m3_aero"

# interference factors (Hoerner), part drag coefficients on the stated area
IF = {"body": 0.05, "arms": 0.20, "pods": 0.10, "legs": 0.10, "gripper": 0.10, "payload": 0.05}
CD_BLOCK = 1.05  # sharp-edged block on its frontal area (Hoerner, Fluid-Dynamic Drag, 3-16: cube); battery, hub box
CD_PLATE_EDGE = 1.0  # blunt plate edge, on thickness x width (2-D flat-faced edge, Hoerner 3-16)
CD_POD = 0.80  # short cylinder (motor, pod floor) side-on
CD_GRIPPER = 0.50  # revolved fairing, frontal area
CD_PAYLOAD_EDGE = 1.0  # disk edge-on
CD_TOP = 1.10  # vertical flow on the plan area (flat bodies)


def pod_floor_radius(state: DesignState, ctx: Context) -> float:
    """Motor-pod floor radius: the motor radius plus the printed rim (M4's rule)."""
    arm = state.get("arm") or {}
    if "r_floor" in arm:
        return float(arm["r_floor"])
    mo_d = float(state.get("motor_outer_d", ctx.di.seed_dims["motor_outer_d"]))
    return mo_d / 2 + ctx.di.frame.pod_rim_to_wall * ctx.di.printed_wall_min


def body_frontal(lay: dict) -> dict:
    """Frontal areas [m^2] of the hub body in flow along body x: the battery (its length along x) and the
    hub box girder seen corner-on (diagonal (side + t_web) sqrt 2, between the outer plate faces); the
    octagonal plates beyond the box show their edges (corners on the body axes, clipped at r_clip: the
    width across the flow is 2 min(h sqrt 2, r_clip))."""
    bd = lay["battery_dims"]
    t = lay["t_plate"]
    diag = (lay["hub_side"] + lay["t_web"]) * math.sqrt(2.0)
    h_box = lay["h_box"] + t
    pl = lay["plate"]
    plate_w = max(2.0 * min(pl["half_side"] * math.sqrt(2.0), pl["r_clip"]), diag)
    return {"battery": bd[1] * bd[2], "hub box": diag * h_box, "plate edges": 2.0 * t * (plate_w - diag)}


def arm_geometry(state: DesignState, ctx: Context, lay: dict):
    """Nodes, segments and sections of one blade arm (arm frame), from M4 or the seed blade."""
    arm = state.get("arm")
    if arm:
        secs = [aa.Section(s["kind"], s["A"], s["I_min"], s["deep"], s["thin"], s["label"]) for s in arm["sections"]]
        return np.asarray(arm["nodes"], float), np.asarray(arm["members"], int), secs, float(arm["L"])
    sd = ctx.di.seed_dims
    L = lay["L_arm"]
    x = np.linspace(0.0, L, ctx.di.frame.n_elements + 1)
    nodes, mem, secs = aa.blade_segments(x, np.full_like(x, sd["arm_c_root"]), sd["arm_t_root"] / sd["arm_c_root"])
    return nodes, mem, secs, L


def arm_drag_area(state: DesignState, ctx: Context, lay: dict, psi: float | None, V: float) -> float:
    """Drag area [m^2] of one arm: horizontal flow at psi to the arm axis, or vertical flow (psi None)."""
    nodes, mem, secs, _ = arm_geometry(state, ctx, lay)
    rho, nu = ctx.env.rho, ctx.env.nu
    if psi is None:
        return aa.drag_area(nodes, mem, secs, np.array([0.0, 0.0, -1.0]), rho, nu, V)
    return aa.forward_drag_area(nodes, mem, secs, psi, rho, nu, V)


def drag_items(state: DesignState, ctx: Context, lay: dict, V: float, payload: bool = False) -> dict:
    """Drag [N] of every part at speed V, flow along +x."""
    rho, nu = ctx.env.rho, ctx.env.nu
    q = 0.5 * rho * V**2
    items = {}
    fa = body_frontal(lay)
    items["hub body"] = q * (CD_BLOCK * (fa["battery"] + fa["hub box"]) + CD_PLATE_EDGE * fa["plate edges"]) * (1 + IF["body"])
    # blade arms at +-45 deg to the flow: segment-by-segment cross-flow drag (arm_aero)
    items["arms"] = 4 * q * arm_drag_area(state, ctx, lay, math.pi / 4, max(V, 1.0)) * (1 + IF["arms"])
    mo_d = float(state.get("motor_outer_d", ctx.di.seed_dims["motor_outer_d"]))
    mo_h = float(state.get("motor_height", ctx.di.seed_dims["motor_height"]))
    r_fl = pod_floor_radius(state, ctx)
    A_pod = mo_d * mo_h + 2 * r_fl * lay["z_pod_floor"]
    items["motor_pods"] = 4 * q * CD_POD * A_pod * (1 + IF["pods"])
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


def drag_areas(state: DesignState, ctx: Context, lay: dict) -> tuple[float, float, float]:
    """C_D A for flow along body x, y and z (rotors excluded), for M6."""
    V = ctx.di.cruise_speed
    q = 0.5 * ctx.env.rho * V**2
    cda_x = sum(drag_items(state, ctx, lay, V).values()) / q
    # side: the X layout and the turned box are symmetric about the diagonal; the battery is longer along x,
    # so flow along y sees its long side
    bd = lay["battery_dims"]
    cda_y = cda_x + CD_BLOCK * (bd[0] - bd[1]) * bd[2] * (1 + IF["body"])
    # vertical: plan areas of the top plate and the gripper, the blades segment by segment in vertical flow
    plan = lay["plate"]["area"] + math.pi * float(state.get("R_g", 0.045)) ** 2
    cda_z = CD_TOP * plan + 4 * arm_drag_area(state, ctx, lay, None, V)
    return cda_x, cda_y, cda_z


def arm_download(state: DesignState, ctx: Context, lay: dict) -> tuple[float, np.ndarray, str]:
    """Download [N] of one arm in its rotor's slipstream, per segment."""
    prof = state["induced_velocity_profile"]
    r_vi, v_i = np.asarray(prof["r"]), np.asarray(prof["v_i"])
    R = float(state["prop_D"]) / 2
    nodes, mem, secs, L = arm_geometry(state, ctx, lay)
    D, per = aa.download(nodes, mem, secs, (L, 0.0), lay["z_rotor"], R, r_vi, v_i, ctx.env.rho, ctx.env.nu, n_seg=8)
    arm = state.get("arm")
    note = (f"blade option {arm['key']}, {len(mem)} segments" if arm else
            f"seed blade: chord {ctx.di.seed_dims['arm_c_root'] * 1e3:.0f} mm, {len(mem)} segments")
    return D, per, note


def forward_flight(state: DesignState, ctx: Context, lay: dict, speeds: np.ndarray, payload: bool = False,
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
        D_body = cd_scale * sum(drag_items(state, ctx, lay, max(V, 1e-3), payload).values()) if V > 0 else 0.0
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


def min_power_point(ff: dict) -> tuple[float, float]:
    """(speed, power) of minimum electrical power, refined with a parabola through the grid minimum and its
    neighbours: V* = -a1 / (2 a2), P* = a0 - a1^2 / (4 a2)."""
    V, P = ff["V"], ff["P_elec"]
    i = int(np.argmin(P))
    V_mp, P_mp = float(V[i]), float(P[i])
    if 0 < i < len(V) - 1:
        a2, a1, a0 = np.polyfit(V[i - 1 : i + 2], P[i - 1 : i + 2], 2)
        if a2 > 0:
            V_mp, P_mp = float(-a1 / (2 * a2)), float(a0 - a1**2 / (4 * a2))
    return V_mp, P_mp


def min_power_speed(ff: dict) -> float:
    """Speed of minimum electrical power (see min_power_point)."""
    return min_power_point(ff)[0]


def cruise_power_excess(ff: dict, V_cruise: float) -> float:
    """R7: electrical power at the cruise speed over the minimum power, minus one: P(V_cruise) / P_min - 1.
    P(V_cruise) is interpolated linearly on the speed grid."""
    _, P_mp = min_power_point(ff)
    return float(np.interp(V_cruise, ff["V"], ff["P_elec"])) / P_mp - 1.0


def run(state: DesignState, ctx: Context) -> dict:
    env, di = ctx.env, ctx.di
    S = SOURCE
    lay = layout(state, ctx)

    # ---- 3a blade arm in the rotor slipstream --------------------------------
    D_arm, D_seg, arm_note = arm_download(state, ctx, lay)
    loss = D_arm / float(state["T_hover"])
    state.set("arm_download", D_arm, "N", S, arm_note)
    state.set("thrust_loss_arm", loss, "-", S, "per arm, fraction of hover thrust")
    state.set("arm_download_segments", D_seg.tolist(), "N", S, "per segment, root to tip")

    # ---- 3b hub body ---------------------------------------------------------
    fa = body_frontal(lay)
    A_front = fa["battery"] + fa["hub box"] + fa["plate edges"]
    q_c = 0.5 * env.rho * di.cruise_speed**2
    D_body_c = drag_items(state, ctx, lay, di.cruise_speed)["hub body"]
    state.set("body_frontal_area", A_front, "m^2", S, "battery + hub box (corner-on) + plate edges")
    state.set("CD_body", D_body_c / (q_c * A_front), "-", S, "hub body on its frontal area, interference included")

    # ---- 3c/3d drag build-up and forward-flight power ----------------------
    speeds = np.arange(0.0, 20.01, 1.0 if not ctx.fast else 2.5)
    ff = forward_flight(state, ctx, lay, speeds)
    V_mp = min_power_speed(ff)
    # best range: tangent from the origin (min P/V, V > 0)
    with np.errstate(divide="ignore"):
        ppv = np.where(ff["V"] > 0, ff["P_elec"] / np.maximum(ff["V"], 1e-6), np.inf)
    i_br = int(np.argmin(ppv))
    Vc = di.cruise_speed
    th_c = float(np.interp(Vc, ff["V"], ff["theta"]))
    items = drag_items(state, ctx, lay, Vc)
    H_c = float(np.interp(Vc, ff["V"], ff["H"]))
    D_total_c = sum(items.values()) + di.n_rotors * H_c
    state.set("drag_breakdown_cruise", dict(items, rotor_H=di.n_rotors * H_c), "N", S)
    state.set("D_total_cruise", D_total_c, "N", S)
    state.set("theta_cruise", th_c, "rad", S, "tan(theta) = D_total / W with rotor H-force")
    state.set("D_total_V", {"V": ff["V"], "D_body": ff["D_body"], "H_rotors": di.n_rotors * ff["H"]}, "m/s, N", S)
    state.set("P_forward_V", {"V": ff["V"], "P_elec": ff["P_elec"], "P_shaft": ff["P_shaft"], "theta": ff["theta"]}, "m/s, W, rad", S)
    state.set("V_min_power", V_mp, "m/s", S)
    state.set("cruise_power_excess", cruise_power_excess(ff, di.cruise_speed), "-", S,
              "P(V_cruise) / P_min - 1 (R7)")
    state.set("V_best_range", float(ff["V"][i_br]), "m/s", S)
    state.set("P_cruise", float(np.interp(Vc, ff["V"], ff["P_elec"])), "W", S)
    state.set("k_H", H_c / Vc if Vc > 0 else 0.0, "N s/m", S, "per rotor, H ~ k_H V")
    # marginal power costs (finite differences of the same trim model), used by M4 to weigh download and
    # forward-flight drag against mass: dP_hover/dm, dP_cruise/dm, dP_cruise/dD_body
    P_h0 = float(ff["P_elec"][0])
    P_c0 = float(np.interp(Vc, ff["V"], ff["P_elec"]))
    D_c0 = float(np.interp(Vc, ff["V"], ff["D_body"]))
    fm = forward_flight(state, ctx, lay, np.array([0.0, Vc]), mass_scale=1.02)
    fd_ = forward_flight(state, ctx, lay, np.array([Vc]), cd_scale=1.10)
    m_fly = float(state["m_auw"])
    state.set("marginal_power", {"dPh_dm": (float(fm["P_elec"][0]) - P_h0) / (0.02 * m_fly),
                                 "dPc_dm": (float(fm["P_elec"][1]) - P_c0) / (0.02 * m_fly),
                                 "dPc_dD": (float(fd_["P_elec"][0]) - P_c0) / (0.10 * max(D_c0, 1e-6)),
                                 "V_cruise": Vc}, "W/kg, W/N", S, "finite differences of the BE trim model")
    cda = drag_areas(state, ctx, lay)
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
        _plots(state, ctx, ff, items, lay)
    return {"CD_body": state["CD_body"], "body_frontal_area": A_front, "arm_download_N": D_arm,
            "thrust_loss_arm": loss, "V_min_power": V_mp,
            "cruise_power_excess": state["cruise_power_excess"], "theta_cruise_deg": math.degrees(th_c),
            "D_total_cruise": D_total_c}


def _plots(state, ctx, ff, items, lay):
    S = SOURCE
    # blade download along the arm, per segment
    per = np.asarray(state["arm_download_segments"])
    nodes, mem, secs, L = arm_geometry(state, ctx, lay)
    xm = 0.5 * (nodes[mem[:, 0], 0] + nodes[mem[:, 1], 0]) * 1000
    fig, ax = plotting.figure(size=(6.8, 3.8))
    width = 0.8 * float(np.min(np.diff(xm))) if len(xm) > 1 else 2.0
    ax.bar(xm, per * 1000, width=width, color=plotting.color(0), label=f"blade: {per.sum() * 1000:.0f} mN")
    R = float(state["prop_D"]) / 2
    ax.axvspan((L - R) * 1000, L * 1000, color="#BBBBBB", alpha=0.3, label="under the disk")
    ax.set_xlabel("Segment midpoint along the arm [mm]")
    ax.set_ylabel("Download [mN]")
    ax.set_title(f"Blade download in the slipstream: {state['arm_download']:.3f} N per arm "
                 f"({state['thrust_loss_arm'] * 100:.2f} % of hover thrust)")
    ax.legend(fontsize=7)
    plotting.save(fig, "arm_download", S)

    # power vs speed
    fig, (a1, a2) = plotting.figure(1, 2, size=(9.6, 3.8))
    a1.plot(ff["V"], ff["P_elec"], "o-", ms=3, label="electrical power")
    a1.axvline(state["V_min_power"], color=plotting.color(1), ls="--", lw=1, label=f"$V_{{mp}}$ = {state['V_min_power']:.1f} m/s")
    a1.axvline(state["V_best_range"], color=plotting.color(4), ls=":", lw=1.2, label=f"$V_{{br}}$ = {state['V_best_range']:.1f} m/s")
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
    ax.barh([plotting.words(i) for i in k], [br[i] for i in k], color=plotting.color(0))
    ax.set_xlabel(f"Drag at {ctx.di.cruise_speed:.0f} m/s [N]")
    ax.set_title("Drag build-up at cruise")
    ax.grid(axis="y", alpha=0)
    plotting.save(fig, "drag_breakdown", S)
