"""Module 4 — structure (PLAN §7, blade frame).

The frame is built like a bridge: each arm is a tapered, thin-walled girder of streamlined section (NACA 00xx,
chord vertical, leading edge up), clamped in a printed root socket between the two plates of a closed box girder
at the hub (top and base plates as flanges, four webs).  No canopy: the battery sits on the top plate, the
boards inside the box.

4a blade arms (blade.py).  Two ways to build the shell are sized and compared:
     D  moulded CF shell (woven twill/epoxy, quasi-isotropic)
     P  PA-CF printed shell (across-layer knock-down on the strengths)
   over a grid of root chord, taper and thickness ratio (coarse grid, then the neighbours of each option's best).
   At each point the thinnest wall that passes every check is kept:
     strength   SF >= SF_static at every station and contour point: k_dyn T_max with +-Q_max, and the leg
                breaking load at F_break / SF radial and tangential, both signs (Navier + Bredt interaction)
     buckling   the longest compressed arc of the skin as a simply supported plate, SF >= SF_static
     R8         tip deflection under k_dyn T_max
     R9         first mode (vertical bending; sideways bending coupled with the twist, since the motor and the
                propeller sit above the section) >= 1.3 f_rot,max and outside the hover blade-pass band
   The root chord sets the hub box depth, the section width the root socket; the socket length comes from its
   bolt row (or the bond), so the box side and the socket set where the arm starts.  The winner has the lowest
   mission-averaged equivalent mass [kg-eq]

       J = n (m_blade + m_socket + m_pod) + m_webs + m_plates
           + [(1 - f) dPh/dm n D_hover / g + f dPc/dD D_arms] / [(1 - f) dPh/dm + f dPc/dm]

   (f = cruise share of flight time; marginal power costs dP/dm, dP/dD from the M3 trim model).  Hover download
   and forward-flight drag come segment by segment from m3_aero/arm_aero.py on the blade cut into its elements.
   The wheelbase is the prop minimum (M2): with no canopy, a longer arm only adds mass and drag.
4b modes of the chosen blade and the Campbell diagram (R9)
4c hub box girder (box.py): flanges, webs, socket bolts and tabs
4d printed parts with the across-layer knock-down (root sockets, motor pods)
4e landing and drop (R11): leg fin as the weak link, clamped under the blade just outside the payload; the
   payload the landing gear allows at 3 g
4f FEA cross-check via fea.py (CalculiX solid model of the chosen shell)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kestrel.core import plotting
from kestrel.core.context import Context
from kestrel.core.state import DesignState
from kestrel.m1_mass.layout import ARM_ANGLES, hub_side, layout, plate_outline, root_radius
from kestrel.m3_aero import IF as _IF_M3
from kestrel.m3_aero import arm_aero as aa

from . import beam as bm
from . import blade as bl
from . import box

SOURCE = "m4_structure"
IF_ARMS = _IF_M3["arms"]  # interference factor of the arms in the M3 drag build-up
OPT_KEYS = {"D": "D: moulded CF shell (woven twill/epoxy, quasi-isotropic)",
            "P": "P: PA-CF printed shell (across-layer strength)"}
GRID_DIMS = ("c_root", "taper", "tc")


# ---------------------------------------------------------------------------
# manufacturing options
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Option:
    key: str
    name: str
    material: str
    E: float
    G: float
    nu: float
    rho: float
    sigma_t: float     # design strengths (printed: across-layer knock-down applied)
    sigma_c: float
    tau: float
    walls: tuple[float, ...]


def build_options(ctx: Context) -> dict[str, Option]:
    mats, asg = ctx.mats.materials, ctx.mats.assignments
    knock = ctx.di.printed_knockdown
    ms = mats[asg["arm_shell"]]
    mp = mats[asg["arm_printed"]]
    return {
        "D": Option("D", OPT_KEYS["D"], ms.name, ms.E, ms.G_eff, ms.nu, ms.rho, ms.sigma_t, ms.sigma_c or ms.sigma_t,
                    ms.tau or ms.sigma_t / 2, tuple(sorted(ms.available_t or [1e-3]))),
        "P": Option("P", OPT_KEYS["P"], mp.name + " (across layers)", mp.E, mp.G_eff, mp.nu, mp.rho,
                    mp.sigma_t * knock, (mp.sigma_c or mp.sigma_t) * knock, (mp.tau or mp.sigma_t / 2) * knock,
                    tuple(sorted(ctx.di.frame.printed_walls))),
    }


# ---------------------------------------------------------------------------
# geometry and loads that every candidate shares
# ---------------------------------------------------------------------------
@dataclass
class ArmInputs:
    r_motor: float
    board_bay: float       # board side + 2 clearance (the box must hold it)
    t_w: float             # hub web thickness (geometry)
    w_s: float             # printed socket / pod / clamp wall
    m_motor: float
    r_motor_body: float    # motor outer radius
    h_motor: float
    m_prop: float
    D_prop: float
    z_motor: float         # motor and rotor heights above the blade's leading edge (arm frame)
    z_rotor: float
    r_floor: float         # motor-pod floor radius
    pod_base_t: float
    rho_pod: float
    rho_socket: float
    F: float               # k_dyn T_max
    Q: float               # Q_max
    F_break: float         # leg breaking load
    leg_angle: float
    r_leg_min: float       # legs outside the payload
    z_leg_bottom_now: float   # leg tips and base plate of the current layout (they follow the box depth)
    z_base_now: float
    z_disk: float
    R: float
    r_vi: np.ndarray
    v_i: np.ndarray
    delta_max: float
    f_min: float
    band: tuple[float, float]
    sf: float
    plate_t: float         # current plate thickness (geometry of this pass)
    plate_ts: tuple[float, ...]   # stock plate thicknesses
    rho_plate: float
    bolt_d: float
    bolt_edge: float
    bolt_pitch: float
    tau_adh: float
    n_el: int
    V_c: float             # cruise speed
    w_hover: float         # J weights [kg-eq per N]: hover download, cruise drag
    w_cruise: float


def arm_inputs(state: DesignState, ctx: Context, lay: dict) -> ArmInputs:
    di, env = ctx.di, ctx.env
    n = di.n_rotors
    fd = di.frame
    W_land = (float(state["m_auw"]) + di.payload.mass) * env.g
    F_limit_leg = di.landing_load_factor * W_land / n
    f_rot_max = float(state["rpm_max"]) / 60.0
    f_hover = float(state["rpm_hover"]) / 60.0
    band = (2 * 0.85 * f_hover * (1 - di.bpf_clearance), 2 * 1.15 * f_hover * (1 + di.bpf_clearance))
    prof = state["induced_velocity_profile"]
    mp = state.get("marginal_power") or {}
    f = fd.cruise_fraction
    dPh_dm = float(mp.get("dPh_dm", 1.0))
    den = (1 - f) * dPh_dm + f * float(mp.get("dPc_dm", dPh_dm))
    mats, asg = ctx.mats.materials, ctx.mats.assignments
    mo_d = float(state["motor_outer_d"])
    return ArmInputs(r_motor=lay["r_motor"], board_bay=lay["board_bay"], t_w=lay["t_web"], w_s=fd.socket_wall_min,
                     m_motor=float(state["motor_mass"]), r_motor_body=mo_d / 2, h_motor=float(state["motor_height"]),
                     m_prop=float(state["prop_mass"]), D_prop=float(state["prop_D"]),
                     z_motor=lay["z_motor"], z_rotor=lay["z_rotor"],
                     r_floor=mo_d / 2 + fd.pod_rim_to_wall * di.printed_wall_min, pod_base_t=di.seed_dims["pod_base_t"],
                     rho_pod=mats[asg["motor_pod"]].rho, rho_socket=mats[asg["arm_socket"]].rho,
                     F=di.k_dyn * float(state["T_max"]), Q=float(state["Q_max"]),
                     F_break=di.leg_break_ratio * F_limit_leg, leg_angle=math.radians(di.leg_load_angle_deg),
                     r_leg_min=di.payload.diameter / 2 + fd.leg_payload_gap,
                     z_leg_bottom_now=lay["z_leg_bottom"], z_base_now=lay["z_base_plate"], z_disk=lay["z_rotor"],
                     R=float(state["prop_D"]) / 2, r_vi=np.asarray(prof["r"]), v_i=np.asarray(prof["v_i"]),
                     delta_max=ctx.req.requirements["R8"].target,
                     f_min=ctx.req.requirements["R9"].target * f_rot_max, band=band, sf=di.sf_static,
                     plate_t=lay["t_plate"], plate_ts=tuple(sorted(mats[asg["base_plate"]].available_t or [2e-3])),
                     rho_plate=mats[asg["base_plate"]].rho, bolt_d=fd.bolt_d,
                     bolt_edge=fd.bolt_edge, bolt_pitch=fd.bolt_pitch, tau_adh=fd.adhesive_tau_printed,
                     n_el=fd.n_elements, V_c=di.cruise_speed, w_hover=(1 - f) * dPh_dm / env.g / den,
                     w_cruise=f * float(mp.get("dPc_dD", 0.0)) / den)


def tip_parts(a: ArmInputs) -> list[tuple[float, float, float, float]]:
    """Motor (solid cylinder) and propeller (two blades as a slender rod of length D: m D^2 / 12 about the spin
    axis, m D^2 / 24 about a horizontal axis averaged over the blade azimuth) on the motor axis:
    (mass, height, own horizontal-axis inertia, own vertical-axis inertia)."""
    m, r, h = a.m_motor, a.r_motor_body, a.h_motor
    return [(m, a.z_motor, m * (3 * r * r + h * h) / 12.0, m * r * r / 2.0),
            (a.m_prop, a.z_rotor, a.m_prop * a.D_prop**2 / 24.0, a.m_prop * a.D_prop**2 / 12.0)]


def pod_parts(a: ArmInputs, c_tip: float, c_in: float, tc: float, rho_blade: float,
              A_tip: float) -> tuple[list, float, float]:
    """Motor pod (printed: floor disc under the motor on a sleeve around the blade tip, 2 r_floor long, centred
    on the motor axis) and the blade stub inside the sleeve beyond the motor axis, as point masses on the motor
    axis.  The sleeve follows the blade: its outboard half sits on the stub (tip chord), its inboard half on the
    tapering blade, from the chord c_in at its inboard end to c_tip (the perimeter is linear in the chord, so
    that half has the perimeter of the mean chord).  Returns the parts (same tuples as tip_parts), the pod mass
    and the stub mass."""
    P_unit = bl.unit_table(round(tc, 6))["P_out"]
    m_floor = math.pi * a.r_floor**2 * a.pod_base_t * a.rho_pod
    m_sleeve = P_unit * (c_tip + (c_in + c_tip) / 2.0) * a.w_s * a.r_floor * a.rho_pod
    m_stub = rho_blade * A_tip * a.r_floor
    parts = [(m_floor, a.w_s + a.pod_base_t / 2, 0.0, 0.0), (m_sleeve, -c_tip / 2, 0.0, 0.0),
             (m_stub, -c_tip / 2, 0.0, 0.0)]
    return parts, m_floor + m_sleeve, m_stub


def load_cases(a: ArmInputs, L: float, x_leg: float, z_leg_tip: float) -> dict[str, list[bl.Load]]:
    """Thrust cases at k_dyn T_max at the rotor (motor torque +-Q_max about the vertical); leg cases at
    F_break / SF at the leg tip, inclined by the leg load angle (radial or tangential), so that sizing with SF
    holds F_break."""
    z0 = np.zeros(3)
    thrust = np.array([0.0, 0.0, a.F])
    p_rot = np.array([L, 0.0, a.z_rotor])
    cases = {"thrust +Q": [bl.Load(p_rot, thrust, np.array([0.0, 0.0, a.Q]))],
             "thrust -Q": [bl.Load(p_rot, thrust, np.array([0.0, 0.0, -a.Q]))],
             "R8": [bl.Load(p_rot, thrust, z0)]}
    Fl = a.F_break / a.sf
    p_leg = np.array([x_leg, 0.0, z_leg_tip])
    for direction, axis in (("radial", 0), ("tangential", 1)):
        for sgn in (1.0, -1.0):
            F = np.zeros(3)
            F[2] = Fl * math.cos(a.leg_angle)
            F[axis] = sgn * Fl * math.sin(a.leg_angle)
            cases[f"leg {direction} {'+' if sgn > 0 else '-'}"] = [bl.Load(p_leg, F, z0)]
    return cases


# ---------------------------------------------------------------------------
# one wall of one candidate
# ---------------------------------------------------------------------------
def check_wall(opt: Option, t: float, x: np.ndarray, c_root: float, taper: float, tc: float, L: float,
               cases: dict, tip: list, a: ArmInputs) -> dict:
    """Every check of one blade (chord c(x), wall t) under the load cases; tip = bodies on the motor axis."""
    xm = 0.5 * (x[1:] + x[:-1])
    cn = bl.chord(x, L, c_root, taper)
    sn = [bl.section_fast(float(c), tc, t) for c in cn]
    sm = [bl.section_fast(float(c), tc, t) for c in bl.chord(xm, L, c_root, taper)]
    unit = bl.outline(1.0, tc)
    sf_str, sf_buck, worst = math.inf, math.inf, ("", 0.0, "")
    sf_case: dict[str, float] = {}
    for k, (xk, s) in enumerate(zip(x[:-1], sn[:-1])):   # the tip node carries no moment
        P = unit * s.c
        y, zeta = P[:, 1], -(P[:, 0] - s.u_c)
        for name, loads in cases.items():
            nm = bl.internal(float(xk), -s.u_c, loads)
            sig = bl.point_stress(s, nm, y, zeta)
            f_s = bl.strength_sf(sig, s.tau(nm[1]), opt.sigma_t, opt.sigma_c, opt.tau)
            b, s_c = bl.compressed_arc(P, sig)
            f_b = bl.plate_buckling_stress(opt.E, opt.nu, t, b) / s_c if s_c > 0 else math.inf
            sf_case[name] = min(sf_case.get(name, math.inf), f_s, f_b)
            if f_s < sf_str:
                sf_str = f_s
                if f_s <= f_b:
                    worst = (name, float(xk), "strength")
            if f_b < sf_buck:
                sf_buck = f_b
                if f_b < f_s:
                    worst = (name, float(xk), "skin buckling")
    EIy = np.array([opt.E * s.I_yy for s in sm])
    EIz = np.array([opt.E * s.I_zz for s in sm])
    GJ = np.array([opt.G * s.J for s in sm])
    mu = np.array([opt.rho * s.A for s in sm])
    mu_p = np.array([opt.rho * (s.I_yy + s.I_zz) for s in sm])
    body = bl.tip_body(tip)
    e = body["z"] + sn[-1].u_c                       # tip-body centre above the tip section centroid
    fv = bl.vertical_modes(x, EIy, mu, body["m"], body["I_h"] + body["m"] * e * e)
    fl = bl.lateral_torsion_modes(x, EIz, GJ, mu, mu_p, body["m"], e, body["I_h"], body["I_v"])
    modes = sorted([(float(f), "vertical bending") for f in fv] + [(float(f), "sideways bending + twist") for f in fl])
    delta = bl.tip_deflection(x, EIy, a.F)
    f1 = modes[0][0]
    f_need = max(a.f_min, a.band[1]) if a.band[0] <= f1 <= a.band[1] else a.f_min
    fails = []
    if sf_str < a.sf:
        fails.append(f"strength SF {sf_str:.2f}")
    if sf_buck < a.sf:
        fails.append(f"skin buckling SF {sf_buck:.2f}")
    if delta > a.delta_max:
        fails.append(f"R8 tip deflection {delta * 1e3:.2f} mm")
    if f1 < f_need:
        fails.append(f"R9 f1 {f1:.0f} Hz < {f_need:.0f} Hz ({modes[0][1]})")
    margin = min(1.0, sf_str / a.sf, sf_buck / a.sf, a.delta_max / max(delta, 1e-12), f1 / f_need)
    return {"t": t, "ok": not fails, "fail": "; ".join(fails), "margin": margin, "SF_strength": sf_str,
            "SF_buckling": sf_buck, "SF_case": sf_case, "worst": worst, "delta_tip": delta, "f1": f1,
            "f1_mode": modes[0][1], "modes": modes[:6], "f_vertical": fv.tolist(), "f_sideways": fl.tolist(),
            "mass": float((mu * np.diff(x)).sum()), "sections": sn, "sections_mid": sm, "chord": cn,
            "tip_body": body, "e_tip": e, "GJ": GJ, "EIy": EIy, "EIz": EIz, "mu": mu}


# ---------------------------------------------------------------------------
# one candidate
# ---------------------------------------------------------------------------
def evaluate(opt: Option, c_root: float, taper: float, tc: float, a: ArmInputs, ctx: Context, hub_kw: dict) -> dict:
    env, n = ctx.env, ctx.di.n_rotors
    t_root = tc * c_root
    b_s = t_root + 2 * a.w_s                              # socket footprint across the arm
    side = hub_side(a.board_bay, a.t_w, b_s)
    r_web = side / 2 + a.t_w / 2
    P_root = bl.unit_table(round(tc, 6))["P_out"] * c_root
    M_web = a.F * (a.r_motor - r_web)                     # thrust moment at the web face
    L_sock, sock_gov = bl.socket_length(a.bolt_d, a.bolt_edge, a.bolt_pitch, M_web, c_root, P_root, a.tau_adh, a.sf)
    r_root = root_radius(side, a.t_w, L_sock)
    L = a.r_motor - r_root
    x_leg = min(max(a.r_leg_min - r_root, 0.0), L)
    x = np.unique(np.r_[np.linspace(0.0, L, a.n_el + 1), x_leg])
    k_leg = int(np.argmin(np.abs(x - x_leg)))
    # root socket bolts: the couple between the bolts through the two plates; lever taken over the thinnest
    # tabs (w_s), which is the smaller lever and so the larger bolt load
    R_bolt = bl.socket_bolt_load(M_web, c_root + 2 * a.w_s + a.plate_t, a.F)
    t_lug = a.sf * R_bolt / (a.bolt_d * hub_kw["node_bearing"])
    w_tab = max(a.w_s, t_lug)
    # the leg tips follow the base plate, which follows the root chord and the tabs (box depth)
    z_base = -(c_root + w_tab + a.plate_t / 2)
    z_leg_bottom = a.z_leg_bottom_now + (z_base - a.z_base_now)
    z_leg_top = -float(bl.chord(x_leg, L, c_root, taper)) - a.w_s
    h_leg = z_leg_top - z_leg_bottom
    cases = load_cases(a, L, x_leg, z_leg_bottom)
    c_tip = c_root * taper
    c_pod_in = float(bl.chord(L - a.r_floor, L, c_root, taper))   # blade chord at the pod sleeve's inboard end
    res = None
    for t in opt.walls:
        A_tip = bl.section_fast(c_tip, tc, t).A
        pods, m_pod, m_stub = pod_parts(a, c_tip, c_pod_in, tc, opt.rho, A_tip)
        res = check_wall(opt, t, x, c_root, taper, tc, L, cases, tip_parts(a) + pods, a)
        if res["ok"]:
            break
    t = res["t"]
    # root socket: a sleeve of wall w_s around the blade root and a tab under each plate, L_sock long
    s_root = res["sections"][0]
    T_root = max(abs(float(bl.internal(0.0, -s_root.u_c, ld)[1])) for nm, ld in cases.items() if nm.startswith("leg"))
    # hub box girder: thinnest stock plate that passes
    hub, t_p = None, a.plate_ts[-1]
    for t_p in a.plate_ts:
        hub = box.size_hub(M_root=M_web, V_root=a.F, T_torsion=T_root, R_node=R_bolt, side=side,
                           h_box=c_root + 2 * w_tab + t_p, b_root=b_s, t_plate=t_p, **hub_kw)
        if hub["ok"]:
            break
    m_socket = (s_root.P_out * a.w_s + 2 * b_s * w_tab) * L_sock * a.rho_socket
    # the blade runs on inside the socket over L_sock (bonded / bolted there): same root section, no bending
    m_root_in = opt.rho * s_root.A * L_sock
    plate = plate_outline(side, a.t_w, r_root, a.bolt_edge * a.bolt_d)
    m_plates = 2 * plate["area"] * t_p * a.rho_plate
    # aerodynamics of the blade cut into its elements (the stub in the pod is covered by the pod)
    nodes, mem, secs = aa.blade_segments(x, res["chord"], tc)
    D, D_seg = aa.download(nodes, mem, secs, (L, 0.0), a.z_disk, a.R, a.r_vi, a.v_i, env.rho, env.nu, n_seg=8)
    q_c = 0.5 * env.rho * a.V_c**2
    D_ff = n * q_c * aa.forward_drag_area(nodes, mem, secs, math.pi / 4, env.rho, env.nu, a.V_c) * (1 + IF_ARMS)
    m_arm = res["mass"] + m_stub + m_root_in
    J = (n * (m_arm + m_socket + m_pod) + hub["m_webs"] + m_plates + a.w_hover * n * D + a.w_cruise * D_ff)
    margin = min(res["margin"], hub["SF_min"] / a.sf)
    return {"option": opt.name, "key": opt.key, "c_root": c_root, "taper": taper, "tc": tc, "t_wall": t,
            "hub_side": side, "r_root": r_root, "L": L, "L_socket": L_sock, "socket_governs": sock_gov,
            "mass_arm": m_arm, "m_socket": m_socket, "m_pod": m_pod, "download": D,
            "m_webs": hub["m_webs"], "m_plates": m_plates, "t_plate": t_p,
            "D_cruise": D_ff, "J_hover": a.w_hover * n * D, "J_cruise": a.w_cruise * D_ff, "J": J,
            "delta_tip": res["delta_tip"], "f1": res["f1"], "f1_mode": res["f1_mode"],
            "SF_strength": res["SF_strength"], "SF_buckling": res["SF_buckling"],
            "ok": bool(res["ok"] and hub["ok"]), "fail": "; ".join(f for f in (res["fail"], "" if hub["ok"] else
                                                                       "hub box girder") if f),
            "margin": margin, "_res": res, "_hub": hub, "_x": x, "_k_leg": k_leg, "_x_leg": x_leg, "_h_leg": h_leg,
            "_z_leg_top": z_leg_top, "_cases": cases, "_plate": plate, "_w_tab": w_tab, "_b_s": b_s,
            "_R_bolt": R_bolt, "_M_web": M_web, "_T_root": T_root, "_D_seg": D_seg, "_aero": (nodes, mem, secs),
            "_pods": (m_pod, m_stub), "_m_root_in": m_root_in}


def _coarse(v: list) -> list:
    """Every second value and the last one."""
    idx = sorted(set(range(0, len(v), 2)) | {len(v) - 1})
    return [v[i] for i in idx]


def grid(ctx: Context) -> list[tuple]:
    """Coarse grid: every second value of each dimension (the ends included)."""
    fd = ctx.di.frame
    vals = [_coarse(sorted(getattr(fd, k))) for k in GRID_DIMS]
    return [(c, tp, tc) for c in vals[0] for tp in vals[1] for tc in vals[2]]


def neighbours(ctx: Context, point: tuple) -> list[tuple]:
    """Full-grid points within one step of `point` in every dimension."""
    fd = ctx.di.frame
    axes = []
    for k, x in zip(GRID_DIMS, point):
        v = sorted(getattr(fd, k))
        i = min(range(len(v)), key=lambda j: abs(v[j] - x))
        axes.append(v[max(0, i - 1): i + 2])
    return [(c, tp, tc) for c in axes[0] for tp in axes[1] for tc in axes[2]]


def on_grid_edge(ctx: Context, row: dict) -> list[str]:
    """Dimensions where the chosen point is at the end of the grid (the optimum may lie beyond it).  taper = 1
    (uniform depth) is the end of the physical range, not of the grid."""
    fd = ctx.di.frame
    out = []
    for k in GRID_DIMS:
        v = sorted(getattr(fd, k))
        if k == "taper" and row[k] == v[-1] >= 1.0:
            continue
        if len(v) > 1 and row[k] in (v[0], v[-1]):
            out.append(f"{k} = {row[k]:g} ({'min' if row[k] == v[0] else 'max'})")
    return out


def fallback_key(r: dict) -> tuple:
    """Ranking: the lowest J of the rows that pass every check; when none passes, the row closest to passing
    (largest worst margin), then J.  Taking the cheapest failing row would drop the mass of the next iteration
    for a design that does not work, and the loop would not settle."""
    return (not r["ok"], -r["margin"] if not r["ok"] else 0.0, r["J"])


def trade(opts: dict[str, Option], a: ArmInputs, ctx: Context, hk: dict) -> list[dict]:
    """Coarse grid for every option, then the neighbours of each option's best (fast mode: coarse only)."""
    rows, seen = [], set()

    def run_points(key, pts):
        for gp in pts:
            if (key, gp) in seen:
                continue
            seen.add((key, gp))
            rows.append(evaluate(opts[key], *gp, a, ctx, hk))

    for key in opts:
        run_points(key, grid(ctx))
    if not ctx.fast:
        for key in opts:
            cand = [r for r in rows if r["key"] == key]
            b = min(cand, key=fallback_key)
            run_points(key, neighbours(ctx, tuple(b[k] for k in GRID_DIMS)))
    return rows


def hub_kwargs(ctx: Context) -> dict:
    mats, asg = ctx.mats.materials, ctx.mats.assignments
    mp, mw, bolt, ms = mats[asg["base_plate"]], mats[asg["hub_web"]], mats[asg["bolts"]], mats[asg["arm_socket"]]
    plate = {"E": mp.E, "nu": mp.nu, "sigma_t": mp.sigma_t, "sigma_c": mp.sigma_c or mp.sigma_t,
             "tau": mp.tau or mp.sigma_t / 2, "bearing": mp.bearing or mp.sigma_c, "rho": mp.rho}
    return {"plate": plate, "web_t_options": list(mw.available_t or [1e-3]), "bolt_d": ctx.di.frame.bolt_d,
            "bolt": {"tau": bolt.tau}, "node_bearing": (ms.bearing or ms.sigma_t) * ctx.di.printed_knockdown,
            "sf": ctx.di.sf_static}


def arm_record(row: dict, opt: Option, a: ArmInputs) -> dict:
    """The sized blade for M1, M3, M7, M8 and the report (arm frame: x along the arm from the root clamp, z up,
    leading edge at z = 0)."""
    res, x = row["_res"], row["_x"]
    nodes, mem, secs = row["_aero"]
    sn = res["sections"]
    m_pod, m_stub = row["_pods"]
    return {"key": row["key"], "option": opt.name, "material": opt.material, "E": opt.E, "G": opt.G, "nu": opt.nu,
            "rho": opt.rho, "sigma_t": opt.sigma_t, "sigma_c": opt.sigma_c, "tau": opt.tau,
            "c_root": row["c_root"], "c_tip": row["c_root"] * row["taper"], "taper": row["taper"], "tc": row["tc"],
            "t_wall": row["t_wall"], "L": row["L"], "L_blade": row["L_socket"] + row["L"] + a.r_floor,
            "r_root": row["r_root"],
            "r_web": row["hub_side"] / 2 + a.t_w / 2, "hub_side": row["hub_side"], "L_socket": row["L_socket"],
            "socket_governs": row["socket_governs"], "w_socket": a.w_s, "w_tab": row["_w_tab"],
            "b_socket": row["_b_s"], "R_bolt": row["_R_bolt"], "x_leg": row["_x_leg"], "leg_node": row["_k_leg"],
            "r_floor": a.r_floor, "pod_sleeve_len": 2 * a.r_floor, "F_R8": a.F,
            "stations": x.tolist(), "chord": res["chord"].tolist(), "A": [s.A for s in sn],
            "u_c": [s.u_c for s in sn], "I_yy": [s.I_yy for s in sn], "I_zz": [s.I_zz for s in sn],
            "J": [s.J for s in sn], "A_m": [s.A_m for s in sn],
            "nodes": nodes.tolist(), "members": mem.tolist(),
            "sections": [{"kind": s.kind, "A": s.A, "I_min": s.I_min, "deep": s.deep, "thin": s.thin,
                          "label": s.label} for s in secs],
            "m_blade": row["mass_arm"], "m_stub": m_stub, "m_root_in": row["_m_root_in"],
            "m_socket": row["m_socket"], "m_pod": m_pod,
            "m_tip": res["tip_body"]["m"], "z_tip": res["tip_body"]["z"], "e_tip": res["e_tip"],
            "I_tip_h": res["tip_body"]["I_h"], "I_tip_v": res["tip_body"]["I_v"],
            "download": row["download"], "download_segments": row["_D_seg"].tolist(),
            "delta_tip": res["delta_tip"], "f_vertical": res["f_vertical"], "f_sideways": res["f_sideways"],
            "modes": res["modes"], "SF_strength": res["SF_strength"], "SF_buckling": res["SF_buckling"],
            "SF_case": res["SF_case"], "worst": list(res["worst"])}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def run(state: DesignState, ctx: Context) -> dict:
    env, di = ctx.env, ctx.di
    S = SOURCE
    g = env.g
    n = di.n_rotors
    mats = ctx.mats
    knock = di.printed_knockdown
    fd = di.frame
    lay = layout(state, ctx)
    a = arm_inputs(state, ctx, lay)
    opts = build_options(ctx)
    hk = hub_kwargs(ctx)

    # ---------------- 4a blade trade ----------------------------------------------
    rows = trade(opts, a, ctx, hk)
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    best = min(rows, key=fallback_key)
    per_option = {}
    for key in opts:
        cand = [r for r in rows if r["key"] == key]
        ok = [r for r in cand if r["ok"]]
        b = min(cand, key=fallback_key)
        per_option[key] = {k: v for k, v in b.items() if not k.startswith("_")}
        per_option[key]["n_ok"] = len(ok)
        per_option[key]["n_evaluated"] = len(cand)
    opt = opts[best["key"]]
    res = best["_res"]
    rec = arm_record(best, opt, a)
    edge = on_grid_edge(ctx, best)
    reason = (f"{opt.name}: J = {best['J'] * 1000:.1f} g-eq "
              + ", ".join(f"{k} {per_option[k]['J'] * 1000:.1f}" + ("" if per_option[k]["ok"] else " (fails)")
                          for k in sorted(per_option))
              + (f"; on the grid edge: {', '.join(edge)}" if edge else ""))
    state.set("arm", rec, "m, N, kg", S, "chosen blade arm; arm frame: x along the arm from the root clamp, z up, "
              "leading edge at z = 0")
    state.set("arm_option", best["key"], "-", S, reason)
    state.set("arm_trade", {"rows": df.to_dict(orient="records"), "best_per_option": per_option, "grid_edge": edge,
                            "n_evaluated": len(rows)}, "-", S)
    state.set("m_arm_blades", n * rec["m_blade"], "kg", S, f"{opt.material}, wall {rec['t_wall'] * 1e3:.2f} mm")
    state.set("m_arm_sockets", n * rec["m_socket"], "kg", S, "printed root sockets (sleeve + two bolted tabs)")
    state.set("r_arm_root", best["r_root"], "m", S, "root clamp: outer end of the root socket and of the plates")
    lay = layout(state, ctx)

    # ---------------- 4b frequencies ----------------------------------------------
    f_rot_max = float(state["rpm_max"]) / 60.0
    f1 = float(res["f1"])
    in_band = a.band[0] <= f1 <= a.band[1]
    sf_items: dict[str, float] = {"blade skin strength": res["SF_strength"],
                                  "blade skin buckling": res["SF_buckling"]}

    # ---------------- 4c hub box girder ----------------------------------------------
    mat_p = mats.materials[mats.assignments["base_plate"]]
    lam = bm.laminate_moduli(mat_p.layup_deg, mat_p.t_ply, mat_p.E1, mat_p.E2, mat_p.G12, mat_p.nu12)
    hub = dict(best["_hub"])            # sized with the candidate: thinnest stock plate and web that pass
    plate_t = best["t_plate"]
    hub["M_web"] = best["_M_web"]
    hub["T_torsion"] = best["_T_root"]
    hub["r_root"] = best["r_root"]
    hub["board_bay"] = lay["board_bay"]
    hub["L_socket"] = rec["L_socket"]
    for k, v in hub["SF"].items():
        sf_items[f"hub {k}"] = v
    ms = mats.materials[mats.assignments["arm_socket"]]
    sf_items["root socket tab (bolt bearing)"] = (ms.bearing or ms.sigma_t) * knock / box.bearing_stress(
        rec["R_bolt"], fd.bolt_d, rec["w_tab"])
    state.set("plate_t", plate_t, "m", S)
    state.set("laminate", lam, "Pa, m", S, f"layup {mat_p.layup_deg}")
    state.set("hub_params", {k: v for k, v in hub.items() if k != "SF"}, "m, N", S,
              "box girder: plates = flanges, 4 webs, each facing one arm (corners on the body axes)")
    state.set("m_hub_webs", hub["m_webs"], "kg", S)
    lay = layout(state, ctx)

    # ---------------- 4d printed parts -------------------------------------------------
    mat_pod = mats.materials[mats.assignments["motor_pod"]]
    t_floor = di.seed_dims["pod_base_t"]
    sf_items["motor pod (screw bearing)"] = (mat_pod.bearing or mat_pod.sigma_t) * knock / (a.F / 4 / (fd.bolt_d * t_floor))
    state.set("m_motor_pods", n * rec["m_pod"], "kg", S, "floor disc under the motor on a sleeve around the blade tip")

    # ---------------- 4e legs: landing limit load, breakaway notch, 1 m drop ------
    W_land = (float(state["m_auw"]) + di.payload.mass) * g
    F_limit_leg = di.landing_load_factor * W_land / n
    ang = a.leg_angle
    h_leg = best["_h_leg"]
    mat_leg = mats.materials[mats.assignments["leg_fin"]]
    E_leg = mat_leg.E
    sigma_leg_allow = mat_leg.sigma_t * knock  # weakest: across layers (fin printed upright)
    leg_tc = fd.leg_tc

    def leg_stress(c: float, F: float) -> float:
        sec = bm.naca_section(c, leg_tc)
        return F * math.sin(ang) * h_leg * (sec["t"] / 2) / sec["I_weak"] + F * math.cos(ang) / sec["A"]

    chords = np.arange(fd.leg_chord_min, fd.leg_chord_max + fd.leg_chord_step / 2, fd.leg_chord_step)
    leg_chord = next((float(c) for c in chords if sigma_leg_allow / leg_stress(float(c), F_limit_leg) >= di.sf_static),
                     float(chords[-1]))
    sec = bm.naca_section(leg_chord, leg_tc)
    sf_leg = sigma_leg_allow / leg_stress(leg_chord, F_limit_leg)
    sf_items["leg fin (3 g landing)"] = sf_leg
    F_break = a.F_break
    Z_needed = F_break * math.sin(ang) * h_leg / sigma_leg_allow
    t_notch = math.sqrt(6 * Z_needed / (0.6 * leg_chord))  # rectangular-ish ligament of 0.6 c
    notch_depth = max((sec["t"] - t_notch) / 2, 0.0)
    # 1 m drop: leg in series with the blade at the leg station (energy method)
    k_leg_spring = 1.0 / (h_leg / (E_leg * sec["A"]) + math.sin(ang) ** 2 * h_leg**3 / (3 * E_leg * sec["I_weak"]))
    k_leg_node = best["_k_leg"]
    k_arm = 1.0 / bl.tip_deflection(best["_x"], res["EIy"], 1.0, node=k_leg_node) if k_leg_node > 0 else math.inf
    k_one = 1.0 / (1.0 / k_leg_spring + 1.0 / k_arm)
    delta_st = W_land / (n * k_one)
    F_impact = bm.impact_force(W_land / g, g, di.drop_height, delta_st)
    legs_break = F_impact / n > F_break
    F_frame = min(F_impact / n, F_break)
    # blade under the leg cases (sized at F_break / SF): margin on the load the legs let through
    sf_leg_cases = min(v for k, v in res["SF_case"].items() if k.startswith("leg"))
    sf_drop = sf_leg_cases / a.sf * F_break / F_frame
    drop_ok = bool(sf_drop >= 1.0)
    r_leg = best["r_root"] + best["_x_leg"]
    leg_xy = [[r_leg * math.cos(t), r_leg * math.sin(t)] for t in ARM_ANGLES]
    z_top_leg = best["_z_leg_top"]
    state.set("leg_params", {"chord": leg_chord, "tc": leg_tc, "height": h_leg, "notch_depth": notch_depth,
                             "z_bottom": z_top_leg - h_leg, "z_top": z_top_leg, "r": r_leg, "xy": leg_xy,
                             "x_arm": best["_x_leg"], "clamp_wall": a.w_s}, "m", S)
    c_clamp = float(bl.chord(best["_x_leg"], best["L"], rec["c_root"], rec["taper"]))
    P_clamp = bl.unit_table(round(rec["tc"], 6))["P_out"] * c_clamp
    m_leg = sec["A"] * h_leg * mat_leg.rho + P_clamp * a.w_s * leg_chord * mat_leg.rho
    state.set("m_leg_fins", n * m_leg, "kg", S, "NACA fin + saddle clamp around the blade")
    plate = plate_outline(best["hub_side"], lay["t_web"], best["r_root"], fd.bolt_edge * fd.bolt_d)
    state.set("m_plates", 2 * plate["area"] * plate_t * mat_p.rho, "kg", S,
              "top + base plate (box flanges), octagons to the end of the root sockets, corners clipped")
    # payload the landing gear allows: the leg fin keeps SF_static at the 3 g limit landing load
    m_pay_struct = W_land * sf_leg / di.sf_static / g - float(state["m_auw"])
    state.set("payload_limit_structure", m_pay_struct, "kg", S,
              "landing gear: leg fin SF = SF_static at the 3 g limit landing load (arm loads are set by T_max)")

    sf_min_item = min(sf_items, key=sf_items.get)
    s = state.set
    s("L_arm", best["L"], "m", S, "root clamp to the motor axis")
    s("delta_tip", res["delta_tip"], "m", S, "k_dyn T_max at the tip, tapered beam (EI of each element)")
    s("f1_arm", f1, "Hz", S, f"first mode: {res['f1_mode']}")
    s("f_arm_modes", [m[0] for m in res["modes"]], "Hz", S, "vertical bending and sideways bending + twist")
    s("f1_ratio", f1 / f_rot_max, "-", S)
    s("f_rotor_max", f_rot_max, "Hz", S)
    s("campbell_ok", bool((not in_band) and f1 >= a.f_min), "-", S)
    s("SF_items", sf_items, "-", S, "blade leg cases at F_break / SF_static")
    s("SF_min", sf_items[sf_min_item], "-", S, sf_min_item)
    s("F_impact", F_impact, "N", S, "1 m drop, all legs, energy method")
    s("F_leg_break", F_break, "N", S)
    s("legs_break_on_drop", bool(legs_break), "-", S)
    s("SF_drop_frame", sf_drop, "-", S, "blade under the load the legs let through")
    s("drop_ok", drop_ok, "-", S)

    # ---------------- 4f FEA cross-check (after the arm is written) ---------------
    fea = {"ran": False, "reason": "fea.py not available"}
    try:
        from . import fea as fea_mod

        fea = fea_mod.run_blade_fea(state, ctx)
    except Exception as exc:  # pragma: no cover
        fea = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
    if fea.get("ran"):
        fea["delta_ratio"] = fea["delta_tip"] / res["delta_tip"]
        if fea.get("f1"):
            fea["f1_ratio"] = fea["f1"] / f1
    state.set("fea_report", fea, "-", S)

    if ctx.plots:
        _plots(state, ctx, rows, best, opts, sf_items)
    return {"option": best["key"], "c_root_mm": rec["c_root"] * 1e3, "taper": rec["taper"], "tc": rec["tc"],
            "t_wall_mm": rec["t_wall"] * 1e3, "m_blade_g": rec["m_blade"] * 1000, "download_N": rec["download"],
            "delta_tip_mm": res["delta_tip"] * 1000, "f1_Hz": f1, "f1_ratio": f1 / f_rot_max,
            "plate_t_mm": plate_t * 1000, "SF_min": sf_items[sf_min_item], "SF_min_item": sf_min_item,
            "F_impact": F_impact, "legs_break": legs_break, "drop_ok": drop_ok,
            "payload_limit_structure_kg": m_pay_struct, "fea": fea}


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def _plots(state, ctx, rows, best, opts, sf_items):
    S = SOURCE
    n = ctx.di.n_rotors
    f_rot_max = state["rpm_max"] / 60.0
    rec = state["arm"]
    # trade: J against arm mass, per option, and the J build-up of each option's best
    fig, (a1, a2) = plotting.figure(1, 2, size=(10.0, 4.0))
    for i, key in enumerate(sorted(opts)):
        r = [x for x in rows if x["key"] == key]
        ok = [x for x in r if x["ok"]]
        bad = [x for x in r if not x["ok"]]
        a1.scatter([x["mass_arm"] * 1000 for x in ok], [x["J"] * 1000 for x in ok], s=14, color=plotting.color(i),
                   label=f"{key}: meets all checks ({len(ok)})")
        if bad:
            a1.scatter([x["mass_arm"] * 1000 for x in bad], [x["J"] * 1000 for x in bad], s=14, marker="x",
                       color=plotting.color(i), alpha=0.5, label=f"{key}: fails ({len(bad)})")
    a1.plot(best["mass_arm"] * 1000, best["J"] * 1000, "p", ms=14, mfc="none", mec="k", mew=2, label="chosen")
    a1.set_xlabel("Blade mass per arm [g]")
    a1.set_ylabel("J: mass + download + cruise drag [g-eq]")
    a1.set_yscale("log")
    a1.set_title("4a: blade arm trade (root chord, taper, t/c)")
    a1.legend(fontsize=7)
    keys = sorted(opts)
    best_k = [min([x for x in rows if x["key"] == k], key=fallback_key) for k in keys]
    parts = [("blades + sockets + pods (4)", [n * (b["mass_arm"] + b["m_socket"] + b["m_pod"]) * 1000 for b in best_k]),
             ("hover download", [b["J_hover"] * 1000 for b in best_k]),
             ("cruise drag", [b["J_cruise"] * 1000 for b in best_k]),
             ("hub webs + plates", [(b["m_webs"] + b["m_plates"]) * 1000 for b in best_k])]
    bottom = np.zeros(len(keys))
    for i, (lab, v) in enumerate(parts):
        a2.bar(keys, v, bottom=bottom, color=plotting.color(i), label=lab)
        bottom += np.asarray(v)
    a2.set_ylabel("J of the best design per option [g-eq]")
    a2.set_title("Best of each option (D moulded CF, P printed)")
    a2.legend(fontsize=8)
    plotting.save(fig, "arm_trade", S)

    # the chosen blade: side view with the motor, pod and leg; root section; safety along the arm
    x = np.asarray(rec["stations"]) * 1000
    c = np.asarray(rec["chord"]) * 1000
    fig, axs = plotting.figure(1, 3, size=(14.0, 4.2))
    a1, a2, a3 = np.ravel(axs)
    a1.fill_between(x, 0 * x, -c, color=plotting.color(0), alpha=0.35, label="blade (chord vertical)")
    a1.plot(x, -np.asarray(rec["u_c"]) * 1000, "--", color="k", lw=0.8, label="centroid line")
    legp = state["leg_params"]
    xl = legp["x_arm"] * 1000
    a1.plot([xl, xl], [legp["z_top"] * 1000, legp["z_bottom"] * 1000], color=plotting.color(2), lw=3, label="leg fin")
    Lm = rec["L"] * 1000
    a1.axvline(Lm, color=plotting.color(3), ls=":", label="motor axis")
    a1.set_aspect("equal")
    a1.set_xlabel("x along the arm from the root clamp [mm]")
    a1.set_ylabel("z [mm]")
    a1.set_title(f"Blade: c {c[0]:.0f} -> {c[-1]:.0f} mm, NACA 00{rec['tc'] * 100:02.0f}, wall "
                 f"{rec['t_wall'] * 1e3:.2f} mm")
    a1.legend(fontsize=7, loc="lower right")
    P = bl.outline(rec["c_root"], rec["tc"])
    cav = bl.erode(P, rec["t_wall"])
    a2.fill(P[:, 1] * 1000, -P[:, 0] * 1000, color=plotting.color(0), alpha=0.6, label="shell")
    if len(cav):
        a2.fill(cav[:, 1] * 1000, -cav[:, 0] * 1000, color="w")
    a2.plot(0, -rec["u_c"][0] * 1000, "k+", ms=10, label="centroid")
    a2.set_aspect("equal")
    a2.set_xlabel("y [mm]")
    a2.set_ylabel("z [mm]")
    a2.set_title("Root section (leading edge up)")
    a2.legend(fontsize=7)
    # strength and buckling SF along the arm for the governing cases
    opt = build_options(ctx)[rec["key"]]
    xs = np.asarray(rec["stations"])
    res = best["_res"]
    unit = bl.outline(1.0, rec["tc"])
    for j, case in enumerate(("thrust +Q", "leg tangential +", "leg radial +")):
        sfs, sfb = [], []
        for xk, s in zip(xs[:-1], res["sections"][:-1]):
            Pk = unit * s.c
            nm = bl.internal(float(xk), -s.u_c, best["_cases"][case])
            sig = bl.point_stress(s, nm, Pk[:, 1], -(Pk[:, 0] - s.u_c))
            sfs.append(bl.strength_sf(sig, s.tau(nm[1]), opt.sigma_t, opt.sigma_c, opt.tau))
            b, s_c = bl.compressed_arc(Pk, sig)
            sfb.append(bl.plate_buckling_stress(opt.E, opt.nu, s.t, b) / s_c if s_c > 0 else np.nan)
        a3.semilogy(xs[:-1] * 1000, sfs, "-", color=plotting.color(j), label=f"{case}: strength")
        a3.semilogy(xs[:-1] * 1000, sfb, "--", color=plotting.color(j), label=f"{case}: skin buckling")
    a3.axhline(ctx.di.sf_static, color="k", ls=":", lw=1.2, label="SF = 2")
    a3.set_xlabel("x along the arm [mm]")
    a3.set_ylabel("Safety factor [-]")
    a3.set_title("Safety along the blade")
    a3.legend(fontsize=6)
    plotting.save(fig, "arm_blade", S)

    # Campbell diagram with the blade modes
    rpm = np.linspace(0.15, 1.05, 50) * state["rpm_max"]
    fr = rpm / 60.0
    fig, ax = plotting.figure(size=(6.4, 4.2))
    ax.plot(rpm, fr, label="1P (rotor)")
    ax.plot(rpm, 2 * fr, label="2P (blade pass)")
    for k, (f, kind) in enumerate(rec["modes"][:3]):
        if f < 3 * fr[-1]:
            ax.axhline(f, color=plotting.color(3 + k), lw=2, label=f"mode {k + 1}: {f:.0f} Hz ({kind})")
    ax.axvspan(0.85 * state["rpm_hover"], 1.15 * state["rpm_hover"], color="#BBBBBB", alpha=0.35, label="hover band")
    ax.axvline(state["rpm_max"], color="k", ls=":", lw=1)
    ax.axhline(ctx.req.requirements["R9"].target * f_rot_max, color="k", ls="--", lw=1, label=f"R9: {ctx.req.requirements['R9'].target:g} $f_{{rot,max}}$")
    ax.set_xlabel("Rotor speed [rpm]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title("Campbell diagram — blade arm modes vs rotor orders")
    ax.legend(fontsize=7, loc="upper left")
    shown = [f for f, _ in rec["modes"][:3] if f < 3 * fr[-1]]  # every mode line in the legend is on the axes
    ax.set_ylim(0, max([2.2 * fr[-1]] + [1.1 * f for f in shown]))
    plotting.save(fig, "campbell", S)

    # safety factors
    fig, ax = plotting.figure(size=(7.2, 5.0))
    k = sorted(sf_items, key=sf_items.get)
    v = [min(sf_items[i], 20) for i in k]
    cols = [plotting.color(6) if sf_items[i] < ctx.di.sf_static else plotting.color(4) for i in k]
    ax.barh(k, v, color=cols)
    ax.axvline(ctx.di.sf_static, color="k", ls="--", lw=1, label="R10: SF = 2")
    ax.set_xlabel("Static safety factor [-] (clipped at 20)")
    ax.set_title("R10 — safety factors")
    ax.legend(fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", alpha=0)
    plotting.save(fig, "safety_factors", S)
