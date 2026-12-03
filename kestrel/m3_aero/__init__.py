"""Module 3 — aerodynamics (PLAN §6).

3a truss arm in the downwash and in forward flight, member by member (``truss_aero.py``; the truss
itself is sized in M4 — iteration 1 uses an 18 mm round member), 3b lens-dome canopy sizing
(``canopy.py``), 3c drag build-up and forward-flight power with the rotor H-force from blade
element theory in edgewise flow, 3d cruise tilt, 3e CFD case generation (``cfd.py``, run separately
because it is expensive).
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
from . import truss_aero as ta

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
    items = {}
    items["canopy"] = canopy.drag(V, rho, mu) * (1 + IF["canopy"])
    # truss arms at +-45 deg to the flow: member-by-member cross-flow drag (truss_aero)
    items["arms"] = 4 * q * arm_drag_area(state, ctx, lay, math.pi / 4, max(V, 1.0)) * (1 + IF["arms"])
    mo_d = float(state.get("motor_outer_d", ctx.di.seed_dims["motor_outer_d"]))
    mo_h = float(state.get("motor_height", ctx.di.seed_dims["motor_height"]))
    items["motor_pods"] = 4 * q * CD_POD * mo_d * (mo_h + ctx.di.seed_dims["pod_base_t"] + 2 * lay["c_node"]) * (1 + IF["pods"])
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
    # side: the lens dome is round in plan and the X layout is symmetric, so flow along y sees the same body
    cda_y = cda_x
    # vertical: plan areas of canopy and gripper, truss arms member by member in vertical flow
    plan = canopy.A_plan + math.pi * float(state.get("R_g", 0.045)) ** 2
    cda_z = CD_TOP * plan + 4 * arm_drag_area(state, ctx, lay, None, V)
    return cda_x, cda_y, cda_z


def _truss_geometry(state: DesignState):
    """Nodes, members and sections of the M4 truss (arm frame), or None before M4 has run."""
    tr_ = state.get("truss")
    if not tr_:
        return None
    from kestrel.m4_structure.truss import Section

    secs = [Section(s["kind"], s["A"], s["I_min"], s["deep"], s["thin"], s["label"]) for s in tr_["sections"]]
    return np.asarray(tr_["nodes"], float), np.asarray(tr_["members"], int), secs


def arm_drag_area(state: DesignState, ctx: Context, lay: dict, psi: float | None, V: float) -> float:
    """Drag area [m^2] of one arm: horizontal flow at psi to the arm axis, or vertical flow (psi None).
    Members inside the canopy (radius r_canopy_arm along the arm) are shielded.
    Iteration 1 (no truss yet): a round member of the seed diameter from the canopy wall to the motor."""
    geo = _truss_geometry(state)
    rho, nu = ctx.env.rho, ctx.env.nu
    r_wall = float(state.get("r_canopy_arm") or lay["r_root"])
    if geo is None:
        d = ctx.di.seed_dims["arm_seed_d"]
        s3 = 1.0 if psi is None else abs(math.sin(psi)) ** 3
        return fr.CD_TUBE * d * max(lay["r_motor"] - max(r_wall, lay["r_root"]), 0.0) * s3
    nodes, mem, secs = geo
    x_min = r_wall - float(state["truss"]["r_root"])
    if psi is None:
        return ta.drag_area(nodes, mem, secs, np.array([0.0, 0.0, -1.0]), rho, nu, V, x_min)
    return ta.forward_drag_area(nodes, mem, secs, psi, rho, nu, V, x_min)


def canopy_wall_radius(canopy: cn.Canopy, z0: float = 0.0, angle: float = math.pi / 4) -> float:
    """Distance from the hub axis to the canopy wall along a plan direction at height z0 (the top-chord
    plane).  The lens dome is round in plan, so the direction does not matter."""
    return canopy.wall_radius(z0, angle)


def arm_download(state: DesignState, ctx: Context, lay: dict) -> tuple[float, np.ndarray | None, str]:
    """Download [N] of one arm in its rotor's slipstream, per member when the truss exists."""
    prof = state["induced_velocity_profile"]
    r_vi, v_i = np.asarray(prof["r"]), np.asarray(prof["v_i"])
    R = float(state["prop_D"]) / 2
    geo = _truss_geometry(state)
    if geo is None:
        d = ctx.di.seed_dims["arm_seed_d"]
        r_pod = 0.5 * float(state["motor_outer_d"]) + 0.003
        D = fr.thrust_loss(r_vi, v_i, max(r_pod, float(r_vi[0])), min(R, lay["L_arm"]), lay["z_rotor"], ctx.env.rho,
                           fr.CD_TUBE, d)
        return D, None, f"seed: {d * 1000:.0f} mm round member (no truss yet)"
    nodes, mem, secs = geo
    L = float(state["truss"]["L"])
    D, per = ta.download(nodes, mem, secs, (L, 0.0), lay["z_rotor"], R, r_vi, v_i, ctx.env.rho, ctx.env.nu)
    return D, per, f"truss option {state['truss']['key']}, {len(mem)} members"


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
    """Lens domes around the contents, best first, and the wheelbase they need: the search starts at the
    prop minimum and widens the frame in 5 mm steps only when no dome fits between the disks."""
    di, env = ctx.di, ctx.env
    R = float(state["prop_D"]) / 2
    rho_shell = ctx.mats.materials[ctx.mats.assignments["canopy"]].rho
    w_per_kg = 1.5 * float(state.get("P_hover", 180.0)) / float(state["m_auw"])
    box = lay["inner_box"]
    L_wb = L_wb_start
    while True:
        res = cn.optimise(box, L_wb, R, di.cruise_speed, env.rho, env.mu, di.printed_wall_min, rho_shell, w_per_kg,
                          di.canopy_clearance, di.disk_clearance)
        if res:
            return res, L_wb
        if L_wb + 0.005 <= di.wheelbase_max + 1e-9:
            L_wb += 0.005
            continue
        raise RuntimeError("M3: no lens dome holds the internal box between the prop disks")


def run(state: DesignState, ctx: Context) -> dict:
    env, di = ctx.env, ctx.di
    S = SOURCE
    lay = layout(state, ctx)

    # ---- 3b canopy (may push the wheelbase out so the disks clear it) ------
    L_wb0 = float(state.get("L_wheelbase_prop", state["L_wheelbase"]))
    cands, L_min = _optimise_canopy(state, ctx, lay, L_wb0)
    # M4's wheelbase trade (previous pass) may have chosen a wider frame: the dome is sized for that frame
    L_frame = float(state.get("L_wheelbase_frame") or 0.0)
    L_wb = L_min
    if L_frame > L_min + 1e-9:
        cands, L_wb = _optimise_canopy(state, ctx, lay, L_frame)
    best = cands[0][1]
    if abs(L_wb - float(state["L_wheelbase"])) > 1e-9:
        note = ("M4 wheelbase trade" if L_wb > L_min + 1e-9 else
                "widened by M3 so the prop disks clear the canopy" if L_wb > L_wb0 + 1e-9 else "prop minimum")
        state.set("L_wheelbase", L_wb, "m", S, note)
        lay = layout(state, ctx)
    state.set("L_wheelbase_canopy", L_min, "m", S, "minimum wheelbase for canopy-disk clearance")

    # canopy wall along the arm directions at the top-chord plane: truss members inboard of it are shielded
    # from the forward-flight stream (the truss root itself sits at the hub box, M4).  Round dome: the same
    # for all four arms.
    r_wall = canopy_wall_radius(best, 0.0)
    state.set("r_canopy_arm", r_wall, "m", S, "lens-dome wall radius at z = 0 (all arms)")

    # ---- 3a truss arm in the rotor slipstream --------------------------------
    D_arm, D_members, arm_note = arm_download(state, ctx, lay)
    loss = D_arm / float(state["T_hover"])
    state.set("arm_download", D_arm, "N", S, arm_note)
    state.set("thrust_loss_arm", loss, "-", S, "per arm, fraction of hover thrust")
    if D_members is not None:
        state.set("arm_download_members", D_members.tolist(), "N", S, "per member, order of truss.members")

    # ---- canopy outputs -----------------------------------------------------
    rho_c = ctx.mats.materials[ctx.mats.assignments["canopy"]].rho
    state.set("m_canopy", best.shell_volume * rho_c, "kg", S)
    state.set("canopy_volume", best.volume, "m^3", S)
    state.set("canopy_S_wet", best.S_wet, "m^2", S)
    state.set("CD_body", best.cd_front(di.cruise_speed, env.rho, env.mu), "-", S, "canopy, on frontal area")
    state.set("canopy_candidates", [dict(c.params(), objective=J, CD=c.cd_front(di.cruise_speed, env.rho, env.mu),
                                         mass=c.shell_volume * rho_c, fineness=c.fineness, tau=c.tau)
                                    for J, c in cands[:3]], "-", S,
              "best, then the flattest lens dome the prop disks allow (for comparison)")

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
    state.set("canopy_params", best.params(), "m", S,
              "lens dome (oblate spheroid about z): plan radius R, half-height c, equator at z_center; level on "
              "the frame, so in cruise it meets the flow at -theta_cruise")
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
    # marginal power costs (finite differences of the same trim model), used by M4 to weigh download and
    # forward-flight drag against mass: dP_hover/dm, dP_cruise/dm, dP_cruise/dD_body
    P_h0 = float(ff["P_elec"][0])
    P_c0 = float(np.interp(Vc, ff["V"], ff["P_elec"]))
    D_c0 = float(np.interp(Vc, ff["V"], ff["D_body"]))
    fm = forward_flight(state, ctx, best, lay, np.array([0.0, Vc]), mass_scale=1.02)
    fd_ = forward_flight(state, ctx, best, lay, np.array([Vc]), cd_scale=1.10)
    m_fly = float(state["m_auw"])
    state.set("marginal_power", {"dPh_dm": (float(fm["P_elec"][0]) - P_h0) / (0.02 * m_fly),
                                 "dPc_dm": (float(fm["P_elec"][1]) - P_c0) / (0.02 * m_fly),
                                 "dPc_dD": (float(fd_["P_elec"][0]) - P_c0) / (0.10 * max(D_c0, 1e-6)),
                                 "V_cruise": Vc}, "W/kg, W/N", S, "finite differences of the BE trim model")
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
        _plots(state, ctx, best, cands, ff, items, lay)
    return {"canopy": {k: round(v, 4) if isinstance(v, float) else v for k, v in best.params().items()},
            "CD_body": state["CD_body"], "m_canopy": state["m_canopy"], "arm_download_N": D_arm,
            "thrust_loss_arm": loss, "V_min_power": V_mp, "theta_cruise_deg": math.degrees(th_c),
            "D_total_cruise": D_total_c, "L_wheelbase": L_wb}


def _plots(state, ctx, best, cands, ff, items, lay):
    S = SOURCE
    # lens-dome candidates: side view with the contents, top view with the prop disks, and the trade J(R)
    fig, (a1, a2, a3) = plotting.figure(1, 3, size=(14.0, 4.8))
    box = lay["inner_box"]
    th = np.linspace(0, 2 * math.pi, 240)
    for i, (J, c) in enumerate(cands[:3]):
        lw = 2.0 if i == 0 else 1.0
        lab = f"#{i + 1}: R={c.R * 1e3:.0f}, c={c.c * 1e3:.0f} mm, tau={c.tau:.2f}, J={J:.1f} W"
        a1.plot(c.R * np.cos(th) * 1e3, (c.z_center + c.c * np.sin(th)) * 1e3, color=plotting.color(i), lw=lw, label=lab)
        a2.plot(c.R * np.cos(th) * 1e3, c.R * np.sin(th) * 1e3, color=plotting.color(i), lw=lw)
    for pt in box["parts"]:
        r = cn.plan_radius(pt)
        z0, z1 = box["z_center"] + pt["z_lo"], box["z_center"] + pt["z_hi"]
        a1.add_patch(plotting.plt.Rectangle((-r * 1e3, z0 * 1e3), 2 * r * 1e3, (z1 - z0) * 1e3, fill=False, ls="--",
                                            ec="k", lw=0.8))
        a1.text(0, 0.5 * (z0 + z1) * 1e3, pt.get("name", ""), ha="center", va="center", fontsize=8)
    a1.set_aspect("equal")
    a1.set_xlabel("plan radius, both sides [mm]")
    a1.set_ylabel("z [mm]")
    a1.set_title("Side view: lens domes and the contents (corner radius)")
    a1.legend(fontsize=7, loc="lower center")
    Rp = float(state["prop_D"]) / 2
    m = float(state["L_wheelbase"]) / 2 * math.sqrt(0.5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            a2.plot((sx * m + Rp * np.cos(th)) * 1e3, (sy * m + Rp * np.sin(th)) * 1e3, color="#909090", lw=0.8)
    a2.set_aspect("equal")
    a2.set_xlabel("x [mm]")
    a2.set_ylabel("y [mm]")
    a2.set_title("Top view with the prop disks")
    # trade: objective, drag power and mass power against the dome radius (half-height from the fit)
    di, env = ctx.di, ctx.env
    rho_s = ctx.mats.materials[ctx.mats.assignments["canopy"]].rho
    w = 1.5 * float(state.get("P_hover", 180.0)) / float(state["m_auw"])
    R_lo = max(cn.plan_radius(pt) for pt in box["parts"]) + di.canopy_clearance + di.printed_wall_min
    R_hi = cn.max_radius(float(state["L_wheelbase"]), Rp, di.disk_clearance)
    rows = []
    for R in np.linspace(R_lo, R_hi, 120)[1:]:
        c = cn.lens_for_radius(float(R), box, di.canopy_clearance, di.printed_wall_min)
        if c is not None:
            Pd = c.drag(di.cruise_speed, env.rho, env.mu) * di.cruise_speed
            rows.append((R, Pd, w * c.shell_volume * rho_s, c.tau))
    if rows:
        r_ = np.array(rows)
        a3.plot(r_[:, 0] * 1e3, r_[:, 1] + r_[:, 2], color=plotting.color(0), lw=2, label="J = drag power + mass power")
        a3.plot(r_[:, 0] * 1e3, r_[:, 1], color=plotting.color(1), label="cruise drag power")
        a3.plot(r_[:, 0] * 1e3, r_[:, 2], color=plotting.color(2), label="hover power of the shell mass")
        a3.axvline(best.R * 1e3, color="k", ls="--", lw=0.8)
        a3.set_ylim(0, 2.5 * float(np.min(r_[:, 1] + r_[:, 2])))
    a3.set_xlabel("dome radius R [mm] (half-height from the fit)")
    a3.set_ylabel("power [W]")
    a3.set_title(f"Trade up to the disk limit R = {R_hi * 1e3:.0f} mm")
    a3.legend(fontsize=7)
    plotting.save(fig, "canopy_candidates", S)

    # truss download along the arm, per member group
    tr_ = state.get("truss")
    per = state.get("arm_download_members")
    if tr_ and per:
        nodes = np.asarray(tr_["nodes"])
        mem = np.asarray(tr_["members"])
        xm = 0.5 * (nodes[mem[:, 0], 0] + nodes[mem[:, 1], 0]) * 1000
        fig, ax = plotting.figure(size=(6.8, 3.8))
        groups = sorted(set(tr_["group"]))
        width = (xm.max() - xm.min()) / max(4 * len(groups), 1) if len(xm) > 1 else 2.0
        for i, gname in enumerate(groups):
            sel = [j for j, g_ in enumerate(tr_["group"]) if g_ == gname]
            ax.bar(xm[sel] + (i - len(groups) / 2) * width, np.asarray(per)[sel] * 1000, width=width,
                   color=plotting.color(i), label=f"{gname.replace('_', ' ')}: {sum(per[j] for j in sel) * 1000:.0f} mN")
        R = float(state["prop_D"]) / 2
        L = tr_["L"] * 1000
        ax.axvspan(L - R * 1000, L, color="#BBBBBB", alpha=0.3, label="under the disk")
        ax.set_xlabel("Member midpoint along the arm [mm]")
        ax.set_ylabel("Download [mN]")
        ax.set_title(f"Truss download in the slipstream: {state['arm_download']:.3f} N per arm "
                     f"({state['thrust_loss_arm'] * 100:.2f} % of hover thrust)")
        ax.legend(fontsize=7)
        plotting.save(fig, "arm_download", S)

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
