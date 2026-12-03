"""Module 4 — structure (PLAN §7, truss frame).

The frame is built like a bridge: each arm is a tapered tri-chord cantilever truss, the hub is a closed box
girder (top and base plates as flanges, four webs) and the canopy is a non-structural skin kept in shape by
ring ribs.

4a truss arms (truss.py).  Three ways to build them are sized and compared:
     A  strips cut from CF plate, bonded into CF gussets
     B  PA-CF printed in one piece, NACA members turned into the rotor stream
     C  pultruded CF rods bonded into printed PA-CF socket nodes
   Each over a grid of bay count, root depth, taper and root width (coarse grid, then the neighbours of
   each option's best): fully stressed design for the load cases (k_dyn T_max with +-Q_max, the leg
   breaking load radial and tangential, both signs), then members are grown for R8 (tip deflection) and
   R9 (first mode, blade-pass band, member local modes).  The root width sets the hub box side (layout.py:
   the boards or the root, whichever needs more), the box side sets where the arm starts, so a wide root
   means a bigger box and a shorter arm.  The winner has the lowest mission-averaged equivalent mass [kg-eq]

       J = n m_arm + m_webs + m_plates + m_canopy(box)
           + [(1 - f) dPh/dm n D_hover / g + f dPc/dD (D_arms + D_canopy(box))] / [(1 - f) dPh/dm + f dPc/dm]

   (f = cruise share of flight time; marginal power costs dP/dm, dP/dD from the M3 trim model).  The canopy
   terms come from the M3 canopy optimiser run on what the candidate puts inside it (battery + hub box of
   that side and depth): shell mass and cruise drag of the best lens dome, or no feasible design when no dome
   holds that box between the prop disks at the largest wheelbase (cached per box size).  Hover download and forward-flight drag come member by member from
   m3_aero/truss_aero.py; members inside the canopy are shielded in forward flight.
4a' wheelbase: the chosen option sized again on wider frames (5 mm steps from the shortest one the dome allows
   to wheelbase_max; the best geometry and its grid neighbours at each) with the same J; longer arms against a
   wider, flatter, lower-drag dome
4b modes of the chosen truss (direct stiffness, lumped mass) and the Campbell diagram (R9)
4c hub box girder (box.py): flanges, webs, bolts, root-node lugs; canopy ribs
4d printed parts with the across-layer knock-down (motor pods, canopy membrane)
4e landing and drop (R11): leg fin as the weak link, on a bottom-chord node of the truss
4f FEA cross-check via fea.py (CalculiX frame model of the chosen truss)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from kestrel.core import plotting
from kestrel.core.context import Context
from kestrel.core.io import load_catalog
from kestrel.core.state import DesignState
from kestrel.m1_mass.layout import ARM_ANGLES, contents_box, hub_side, layout, plate_outline, root_radius
from kestrel.m3_aero import canopy as cn
from kestrel.m3_aero import truss_aero as ta
from kestrel.m3_aero import IF as _IF_M3

from . import beam as bm
from . import box
from . import truss as tr

SOURCE = "m4_structure"
IF_ARMS = _IF_M3["arms"]  # interference factor of the arms in the M3 drag build-up
OPT_KEYS = {"A": "A: CF plate strips + bonded CF gussets", "B": "B: PA-CF printed in one piece (NACA members)",
            "C": "C: pultruded CF rods + printed PA-CF socket nodes"}


# ---------------------------------------------------------------------------
# manufacturing options
# ---------------------------------------------------------------------------
def build_options(ctx: Context) -> dict[str, tr.Option]:
    fd = ctx.di.frame
    mats, asg = ctx.mats.materials, ctx.mats.assignments
    knock = ctx.di.printed_knockdown
    out = {}
    # A: strips cut from the stock CF plate thicknesses
    mp = mats[asg["truss_strip"]]
    strips = sorted((tr.strip(t, w) for t in (mp.available_t or [1e-3]) for w in fd.strip_widths if w >= 2 * t),
                    key=lambda s: (s.A, -s.I_min))
    out["A"] = tr.Option(OPT_KEYS["A"], tr.Material(mp.name, mp.E, mp.rho, mp.sigma_t, mp.sigma_c or mp.sigma_t),
                         strips, tr.JointRule("gusset", tau_adh=fd.adhesive_tau_cf, rho_node=mp.rho,
                                              overlap_min=fd.gusset_overlap_min),
                         t_cheek=min(mp.available_t or [1e-3]),
                         notes="strips on edge to the rotor stream; gusset cheeks from the thinnest plate")
    # B: printed in one piece, across-layer strength everywhere (members run in all directions)
    mb = mats[asg["truss_printed"]]
    foils = [tr.airfoil(c, fd.airfoil_tc) for c in sorted(fd.airfoil_chords)
             if c * fd.airfoil_tc >= fd.printed_min_thickness]
    out["B"] = tr.Option(OPT_KEYS["B"], tr.Material(mb.name + " (across layers)", mb.E, mb.rho, mb.sigma_t * knock,
                                                    (mb.sigma_c or mb.sigma_t) * knock),
                         foils, tr.JointRule("integral"), notes="members overlap at the nodes; no adhesive")
    # C: pultruded rods from the catalog, bonded into printed socket nodes
    mr, mn = mats[asg["truss_rod"]], mats[asg["truss_node"]]
    rods = load_catalog("rods", ctx.catalog_dir)
    secs = [tr.rod(float(d)) for d in sorted(rods["d_m"].astype(float))]
    out["C"] = tr.Option(OPT_KEYS["C"], tr.Material(mr.name, mr.E, mr.rho, mr.sigma_t, mr.sigma_c or mr.sigma_t),
                         secs, tr.JointRule("socket", tau_adh=fd.adhesive_tau_printed, sigma_node=mn.sigma_t * knock,
                                            rho_node=mn.rho, wall_min=fd.socket_wall_min, embed_min=fd.embed_min),
                         notes="rod diameters from config/catalog/rods.csv")
    return out


# ---------------------------------------------------------------------------
# geometry and loads that every candidate shares
# ---------------------------------------------------------------------------
@dataclass
class ArmInputs:
    r_motor: float
    board_bay: float       # board side + 2 clearance (the box must hold it)
    t_w: float             # hub web thickness (geometry)
    c_node0: float         # root-node half-size used for the geometry (previous iteration)
    c0_opt: dict           # the same per option (each option's best of the previous M4 run)
    b_tip: float
    m_tip: float
    F: float               # k_dyn T_max
    Q: float               # Q_max
    F_break: float         # leg breaking load
    leg_angle: float
    r_leg_min: float       # legs outside the payload
    z_leg_bottom: float    # at the current h_root
    h_root_now: float
    z_disk: float
    R: float
    r_vi: np.ndarray
    v_i: np.ndarray
    delta_max: float
    f_min: float
    band: tuple[float, float]
    sf: float
    plate_t: float
    rho_plate: float
    bolt_d: float
    r_wall: float          # canopy wall along the arms (members inboard are shielded in forward flight)
    battery: tuple[float, float, float]
    canopy_kw: dict        # arguments of canopy.optimise that do not depend on the candidate
    L_wb: float            # current wheelbase, and the largest allowed (canopy feasibility)
    L_wb_max: float
    L_wb_min: float        # shortest wheelbase whose prop disks clear the dome (M3): the wheelbase trade starts here
    V_c: float             # cruise speed
    w_hover: float         # J weights [kg-eq per N]: hover download, cruise drag
    w_cruise: float


def arm_inputs(state: DesignState, ctx: Context, lay: dict) -> ArmInputs:
    di, env = ctx.di, ctx.env
    n = di.n_rotors
    m_pod_each = float(state.get("m_motor_pods", di.seed_masses["motor_pods"])) / n
    m_tip = float(state["motor_mass"]) + float(state["prop_mass"]) + m_pod_each
    W_land = (float(state["m_auw"]) + di.payload.mass) * env.g
    F_limit_leg = di.landing_load_factor * W_land / n
    f_rot_max = float(state["rpm_max"]) / 60.0
    f_hover = float(state["rpm_hover"]) / 60.0
    band = (2 * 0.85 * f_hover * (1 - di.bpf_clearance), 2 * 1.15 * f_hover * (1 + di.bpf_clearance))
    prof = state["induced_velocity_profile"]
    sd = di.seed_dims
    rho_shell = ctx.mats.materials[ctx.mats.assignments["canopy"]].rho
    canopy_kw = {"R_prop": float(state["prop_D"]) / 2, "V": di.cruise_speed, "rho": env.rho, "mu": env.mu,
                 "t_shell": di.printed_wall_min, "rho_shell": rho_shell,
                 "w_per_kg": 1.5 * float(state.get("P_hover", 180.0)) / float(state["m_auw"]),
                 "clearance": di.canopy_clearance, "disk_gap": di.disk_clearance}
    bolt_circle = float(state.get("motor_bolt_circle") or 0.025)
    mp = state.get("marginal_power") or {}
    f = di.frame.cruise_fraction
    dPh_dm = float(mp.get("dPh_dm", 1.0))
    den = (1 - f) * dPh_dm + f * float(mp.get("dPc_dm", dPh_dm))
    w_h = (1 - f) * dPh_dm / env.g / den
    w_c = f * float(mp.get("dPc_dD", 0.0)) / den
    mat_p = ctx.mats.materials[ctx.mats.assignments["base_plate"]]
    tr_ = state.get("truss") or {}
    bd = lay["battery_dims"]
    c_seed = float(tr_.get("node_r", sd["truss_node_r"]))
    prev = (state.get("truss_trade") or {}).get("best_per_option") or {}
    c0_opt = {k: float(v["node_r"]) for k, v in prev.items() if v.get("node_r")}
    return ArmInputs(r_motor=lay["r_motor"], board_bay=lay["board_bay"], t_w=lay["t_web"],
                     c_node0=c_seed, c0_opt=c0_opt, b_tip=bolt_circle, m_tip=m_tip,
                     F=di.k_dyn * float(state["T_max"]), Q=float(state["Q_max"]),
                     F_break=di.leg_break_ratio * F_limit_leg, leg_angle=math.radians(di.leg_load_angle_deg),
                     r_leg_min=di.payload.diameter / 2 + 0.02,
                     z_leg_bottom=lay["z_leg_bottom"], h_root_now=lay["h_root"], z_disk=lay["z_rotor"],
                     R=float(state["prop_D"]) / 2, r_vi=np.asarray(prof["r"]), v_i=np.asarray(prof["v_i"]),
                     delta_max=ctx.req.requirements["R8"].target,
                     f_min=ctx.req.requirements["R9"].target * f_rot_max, band=band, sf=di.sf_static,
                     plate_t=lay["t_plate"], rho_plate=mat_p.rho, bolt_d=di.frame.bolt_d,
                     r_wall=float(state.get("r_canopy_arm") or 0.0), battery=tuple(float(x) for x in bd),
                     canopy_kw=canopy_kw, L_wb=float(state["L_wheelbase"]), L_wb_max=di.wheelbase_max,
                     L_wb_min=float(state.get("L_wheelbase_canopy") or state["L_wheelbase"]),
                     V_c=di.cruise_speed, w_hover=w_h, w_cruise=w_c)


def leg_station(T: tr.Truss, r_root: float, r_target: float) -> int:
    """First station (k >= 1) at or beyond the leg radius; the last one if the arm is shorter."""
    for k in range(1, T.n_bays + 1):
        if r_root + T.stations[k] >= r_target:
            return k
    return T.n_bays


def leg_height(T: tr.Truss, k: int, a: ArmInputs, c_node: float) -> float:
    """Leg from the bottom-chord node k (z = -h_k) down to the leg tips; the tips follow the base plate."""
    z_bottom = a.z_leg_bottom - (T.h[0] - a.h_root_now)
    return -T.h[k] - c_node - z_bottom


def load_cases(T: tr.Truss, a: ArmInputs, k_leg: int, h_leg: float) -> list[tr.LoadCase]:
    """Thrust cases at k_dyn T_max; leg cases at F_break / SF so that the sizing factor SF gives F_break."""
    cases = [tr.LoadCase("thrust +Q", tr.thrust_loads(T, a.F, a.Q, +1.0)),
             tr.LoadCase("thrust -Q", tr.thrust_loads(T, a.F, a.Q, -1.0)),
             tr.LoadCase("R8", tr.thrust_loads(T, a.F, 0.0))]
    Fl = a.F_break / a.sf
    for direction in ("radial", "tangential"):
        for sgn in (1.0, -1.0):
            cases.append(tr.LoadCase(f"leg {direction} {'+' if sgn > 0 else '-'}",
                                     tr.leg_loads(T, k_leg, Fl, a.leg_angle, h_leg, direction, sgn)))
    return cases


def node_half_size(d: tr.Design, opt: tr.Option) -> float:
    """Half-size of a root node (chord centre to the plate face): member half-depth plus socket wall or cheek."""
    T = d.truss
    root = set(int(i) for i in T.fixed)
    half = 0.0
    for i, (p, q) in enumerate(T.members):
        if int(p) in root or int(q) in root:
            s = d.sections[i]
            extra = {"socket": opt.joint.wall_min, "gusset": opt.t_cheek}.get(opt.joint.kind, 0.0)
            if opt.joint.kind == "socket":
                for j in d.joints.get("detail", []):
                    if j["member"] == i and j["node"] in root:
                        extra = max(extra, j["wall"])
            half = max(half, s.deep / 2 + extra)
    return half


def hub_geometry(a: ArmInputs, b_root: float, c_node: float) -> tuple[float, float, float]:
    """Box side, root radius and arm length for a root width b_root (layout.py rules)."""
    side = hub_side(a.board_bay, a.t_w, b_root, c_node)
    r_root = root_radius(side, a.t_w, c_node)
    return side, r_root, a.r_motor - r_root


CANOPY_CACHE: dict = {}
CANOPY_NONE: dict = {}      # (battery, wheelbase) -> boxes (side, depth) that no canopy holds


def _mm_up(x: float) -> float:
    return math.ceil(x * 1000.0 - 1e-6) / 1000.0


def canopy_cost(a: ArmInputs, side: float, h_root: float, c_node: float) -> dict:
    """Best lens dome (M3 optimiser) around the battery and a hub box of this side and depth: shell mass [kg]
    and cruise drag [N].  Tried at the current wheelbase, then at the largest allowed one; infeasible when no
    dome holding the contents fits between the prop disks.

    The dome is sized for the box rounded up to the next millimetre (conservative), so nearby candidates
    share one optimisation (cached).  A box at least as wide and as deep as one that no dome holds is not
    optimised again: the dome is convex about the stack, so contents that do not fit cannot fit once they
    grow."""
    t = a.plate_t
    side_r = _mm_up(side)
    h_box = _mm_up(h_root + 2 * c_node + t)
    group = (a.battery, round(a.L_wb, 4))
    key = (side_r, h_box) + group
    if key in CANOPY_CACHE:
        return CANOPY_CACHE[key]
    out = {"ok": False, "m": math.nan, "D": math.nan, "L_wb": math.nan}
    if any(side_r >= s - 1e-9 and h_box >= h - 1e-9 for s, h in CANOPY_NONE.get(group, [])):
        CANOPY_CACHE[key] = out
        return out
    z_top = c_node + t / 2
    box_ = contents_box(a.battery, side_r, a.t_w, z_top, z_top - h_box, t)
    kw = dict(a.canopy_kw)
    R = kw.pop("R_prop")
    for L_wb in dict.fromkeys((a.L_wb, max(a.L_wb, a.L_wb_max))):
        res = cn.optimise(box_, L_wb, R, kw["V"], kw["rho"], kw["mu"], kw["t_shell"], kw["rho_shell"], kw["w_per_kg"],
                          kw["clearance"], kw["disk_gap"])
        if res:
            c = res[0][1]
            out = {"ok": True, "m": c.shell_volume * kw["rho_shell"], "D": c.drag(kw["V"], kw["rho"], kw["mu"]),
                   "L_wb": L_wb, "W": c.W, "H": c.H, "L": c.L, "r_wall": c.wall_radius(0.0)}
            break
    if not out["ok"]:
        CANOPY_NONE.setdefault(group, []).append((side_r, h_box))
    CANOPY_CACHE[key] = out
    return out


def evaluate(opt: tr.Option, n_bays: int, h_root: float, taper: float, b_root: float, a: ArmInputs,
             ctx: Context, hub_kw: dict, c0: float | None = None) -> dict:
    """One candidate.  The hub geometry (box side, root radius, arm length) depends on the root-node size,
    which comes out of the sizing: start from c0 (the option's node size of the previous run) and size
    again with the new node size until it settles (at most 3 passes)."""
    c0 = a.c0_opt.get([k for k, v in OPT_KEYS.items() if v == opt.name][0], a.c_node0) if c0 is None else c0
    for _ in range(3):
        row = _evaluate(opt, n_bays, h_root, taper, b_root, a, ctx, hub_kw, c0)
        if abs(row["node_r"] - c0) < 1e-4:
            break
        c0 = row["node_r"]
    return row


def _evaluate(opt: tr.Option, n_bays: int, h_root: float, taper: float, b_root: float, a: ArmInputs,
              ctx: Context, hub_kw: dict, c0: float) -> dict:
    fd, env = ctx.di.frame, ctx.env
    side, r_root, L = hub_geometry(a, b_root, c0)
    T = tr.tri_chord(L, n_bays, h_root, taper * h_root, b_root, a.b_tip)
    k_leg = leg_station(T, r_root, max(r_root + 0.005, a.r_leg_min))
    h_leg = leg_height(T, k_leg, a, c0)
    cases = load_cases(T, a, k_leg, h_leg)
    d = tr.size(T, opt, cases, "R8", T.tip[:2], a.m_tip, a.delta_max, a.f_min, a.band, a.sf, fd.K_eff,
                fd.slenderness_c, fd.slenderness_t)
    D, _ = ta.download(T.nodes, T.members, d.sections, (L, 0.0), a.z_disk, a.R, a.r_vi, a.v_i, env.rho, env.nu,
                       n_seg=12)
    c_node = node_half_size(d, opt)
    h_box = h_root + 2 * c_node + a.plate_t
    R_node = max(float(np.max(np.linalg.norm(r, axis=1))) for r in d.reactions.values())
    # moment at the web face: the thrust acts L + c0 out from it
    hub = box.size_hub(M_root=a.F * (L + c0), V_root=a.F,
                       T_torsion=a.F_break / a.sf * math.sin(a.leg_angle) * h_leg, R_node=R_node, side=side,
                       h_box=h_box, b_root=b_root, t_plate=a.plate_t, **hub_kw)
    plate = plate_outline(side, a.t_w, r_root, max(c_node, 2 * a.bolt_d))
    m_plates = 2 * plate["area"] * a.plate_t * a.rho_plate
    n = ctx.di.n_rotors
    q_c = 0.5 * env.rho * a.V_c**2
    can = canopy_cost(a, side, h_root, c0)
    m_can, D_can = (can["m"], can["D"]) if can["ok"] else (0.0, 0.0)
    # members inboard of this candidate's dome wall (top-chord plane) are shielded in forward flight
    r_wall = can["r_wall"] if can["ok"] else a.r_wall
    D_ff = n * q_c * ta.forward_drag_area(T.nodes, T.members, d.sections, math.pi / 4, env.rho, env.nu, a.V_c,
                                          x_min=r_wall - r_root) * (1 + IF_ARMS)
    # worst margin of the checks that can fail (1 when all pass): ranks rows when none passes every check
    f1 = float(d.freqs[0])
    f_need = max(a.f_min, a.band[1]) if a.band[0] <= f1 <= a.band[1] else a.f_min
    margin = min(1.0, f1 / f_need, a.delta_max / max(d.delta_tip, 1e-12), hub["SF_min"] / a.sf,
                 float(np.min(d.sf_member)) / a.sf)
    J = (n * d.mass + hub["m_webs"] + m_plates + m_can + a.w_hover * n * D + a.w_cruise * (D_ff + D_can))
    return {"option": opt.name, "key": [k for k, v in OPT_KEYS.items() if v == opt.name][0], "n_bays": n_bays,
            "h_root": h_root, "taper": taper, "b_root": b_root, "hub_side": side, "r_root": r_root, "L": L,
            "mass_arm": d.mass, "m_members": d.m_members, "m_nodes": d.m_nodes, "download": D,
            "loss_frac": D / max(a.F / ctx.di.k_dyn, 1e-9), "m_webs": hub["m_webs"], "m_plates": m_plates,
            "m_canopy": m_can, "D_cruise": D_ff, "D_canopy": D_can, "canopy_ok": can["ok"],
            "canopy_L_wb": can["L_wb"], "canopy_W": can.get("W", math.nan), "canopy_H": can.get("H", math.nan),
            "J_hover": a.w_hover * n * D,
            "J_cruise": a.w_cruise * (D_ff + D_can), "J": J, "delta_tip": d.delta_tip,
            "f1": float(d.freqs[0]), "ok": d.ok and hub["ok"] and can["ok"],
            "fail": "; ".join(d.fail + ([] if can["ok"] else ["no canopy closes around this hub within the tail limit"])),
            "node_r": c_node,
            "margin": margin, "c0": c0, "_design": d, "_hub": hub, "_k_leg": k_leg, "_h_leg": h_leg, "_plate": plate}


GRID_DIMS = ("n_bays", "h_root", "taper", "b_root")


def _coarse(v: list) -> list:
    """Every second value and the last one."""
    idx = sorted(set(range(0, len(v), 2)) | {len(v) - 1})
    return [v[i] for i in idx]


def grid(ctx: Context) -> list[tuple]:
    """Coarse grid: every second value of each dimension (the ends included)."""
    fd = ctx.di.frame
    vals = [_coarse(sorted(getattr(fd, k))) for k in GRID_DIMS]
    return [(nb, h, tp, b) for nb in vals[0] for h in vals[1] for tp in vals[2] for b in vals[3]]


def neighbours(ctx: Context, point: tuple) -> list[tuple]:
    """Full-grid points within one step of `point` in every dimension."""
    fd = ctx.di.frame
    axes = []
    for k, x in zip(GRID_DIMS, point):
        v = sorted(getattr(fd, k))
        i = min(range(len(v)), key=lambda j: abs(v[j] - x))
        axes.append(v[max(0, i - 1): i + 2])
    return [(nb, h, tp, b) for nb in axes[0] for h in axes[1] for tp in axes[2] for b in axes[3]]


def on_grid_edge(ctx: Context, row: dict) -> list[str]:
    """Dimensions where the chosen point is at the end of the grid (the optimum may lie beyond it).
    taper = 1 (uniform depth) is the end of the physical range, not of the grid: a cantilever truss deeper
    at the tip than at the root is not considered, so it is not reported."""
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
    """Ranking: the lowest J of the rows that pass every check.  When none passes, rows whose canopy closes
    come first (a row without a canopy carries no canopy cost and would otherwise look cheapest), then the
    row closest to passing (largest worst margin), then J.  Taking the cheapest failing row instead would
    drop the mass of the next iteration for a design that does not work, and the loop would not settle."""
    return (not r["ok"], not r["canopy_ok"], -r["margin"], r["J"])


def trade(opts: dict[str, tr.Option], a: ArmInputs, ctx: Context, hk: dict) -> list[dict]:
    """Coarse grid for every option, then the neighbours of each option's best (fast mode: coarse only)."""
    rows, seen = [], set()

    def run_points(opt_key, pts):
        for gp in pts:
            if (opt_key, gp) in seen:
                continue
            seen.add((opt_key, gp))
            rows.append(evaluate(opts[opt_key], *gp, a, ctx, hk))

    for key in opts:
        run_points(key, grid(ctx))
    if not ctx.fast:
        for key in opts:
            cand = [r for r in rows if r["key"] == key]
            ok = [r for r in cand if r["ok"]]
            b = min(ok or cand, key=fallback_key)
            run_points(key, neighbours(ctx, tuple(b[k] for k in GRID_DIMS)))
    return rows


WB_STEP = 0.005    # [m] wheelbase search step (M3 widens the frame by the same step)


def at_wheelbase(a: ArmInputs, L_wb: float) -> ArmInputs:
    """The arm inputs at another wheelbase: the motors sit at L_wb / 2 (layout.py), the rest is unchanged."""
    return replace(a, L_wb=L_wb, r_motor=L_wb / 2)


def wheelbase_trade(opt: tr.Option, best: dict, a: ArmInputs, ctx: Context, hk: dict) -> tuple[dict, list[dict]]:
    """The chosen option sized again at every wheelbase from the shortest one whose prop disks clear the dome
    (M3) up to wheelbase_max, in WB_STEP steps, with the same J.  At each wheelbase the chosen geometry and its
    grid neighbours (one step in bays, root depth, taper and root width; the chosen geometry only in fast mode)
    are sized, so that a longer arm is not held to a geometry picked for a shorter one.

    Longer arms weigh more and carry more download and drag; a wider frame gives the dome room to grow wider
    and flatter, which lowers its drag (and can lower its shell mass) and shields more of each arm.  A row whose
    dome only fits at another wheelbase does not pass.  Returns the cheapest row (same ranking as the truss
    trade) and the best row of every wheelbase."""
    g0 = tuple(best[g] for g in GRID_DIMS)
    pts = [g0] if ctx.fast else [g0] + [p for p in neighbours(ctx, g0) if p != g0]
    rows = []
    n_steps = int(math.floor((a.L_wb_max - a.L_wb_min) / WB_STEP + 1e-9))
    for k in range(n_steps + 1):
        L_wb = a.L_wb_min + k * WB_STEP
        aL = at_wheelbase(a, L_wb)
        cand = []
        for p in pts:
            row = evaluate(opt, *p, aL, ctx, hk, c0=best["node_r"])
            row["L_wb"] = L_wb
            row["ok"] = bool(row["ok"] and abs(row["canopy_L_wb"] - L_wb) < 1e-9)
            cand.append(row)
        rows.append(min(cand, key=fallback_key))
    return min(rows, key=fallback_key), rows


def hub_kwargs(ctx: Context) -> dict:
    mats, asg = ctx.mats.materials, ctx.mats.assignments
    mp, mw, bolt, mn = mats[asg["base_plate"]], mats[asg["hub_web"]], mats[asg["bolts"]], mats[asg["truss_node"]]
    plate = {"E": mp.E, "nu": mp.nu, "sigma_t": mp.sigma_t, "sigma_c": mp.sigma_c or mp.sigma_t,
             "tau": mp.tau or mp.sigma_t / 2, "bearing": mp.bearing or mp.sigma_c, "rho": mp.rho}
    return {"plate": plate, "web_t_options": list(mw.available_t or [1e-3]), "bolt_d": ctx.di.frame.bolt_d,
            "bolt": {"tau": bolt.tau}, "node_bearing": (mn.bearing or mn.sigma_t) * ctx.di.printed_knockdown,
            "sf": ctx.di.sf_static}


def truss_record(d: tr.Design, opt: tr.Option, row: dict, a: ArmInputs, D_members: np.ndarray) -> dict:
    """The sized truss for M3, M7, M8 and the report (truss.to_record plus where it sits on the drone)."""
    rec = tr.to_record(d, opt)
    rec.update({"key": row["key"], "r_root": row["r_root"], "hub_side": row["hub_side"], "node_r": row["node_r"],
                "download": row["download"], "download_members": D_members.tolist(), "leg_station": row["_k_leg"],
                "plate": row["_plate"], "m_tip": a.m_tip})
    return rec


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

    # ---------------- 4a truss trade ---------------------------------------------
    rows = trade(opts, a, ctx, hk)
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    good = [r for r in rows if r["ok"]]
    best = min(good or rows, key=fallback_key)
    per_option = {}
    for key, opt in opts.items():
        cand = [r for r in rows if r["key"] == key]
        ok = [r for r in cand if r["ok"]]
        b = min(ok or cand, key=fallback_key)
        per_option[key] = {k: v for k, v in b.items() if not k.startswith("_")}
        per_option[key]["n_ok"] = len(ok)
        per_option[key]["n_evaluated"] = len(cand)
    opt = opts[best["key"]]
    # the geometry used the previous root-node size: size the winner again with its own until it settles
    for _ in range(3):
        if abs(best["node_r"] - best["c0"]) < 1e-4:
            break
        best = evaluate(opt, *(best[k] for k in GRID_DIMS), a, ctx, hk, c0=best["node_r"])

    # ---------------- 4a' wheelbase ------------------------------------------------
    # the prop disks set the shortest frame (M2, M3); the chosen truss is sized again on wider frames and the
    # cheapest one is kept (M3 sizes the dome for it in the next pass)
    best, wb_rows = wheelbase_trade(opt, best, a, ctx, hk)
    a = at_wheelbase(a, best["L_wb"])
    state.set("wheelbase_trade", [{k: r[k] for k in ("L_wb", "J", "ok", "mass_arm", "download", "D_cruise", "m_canopy",
                                                     "D_canopy", "canopy_W", "canopy_H") + GRID_DIMS}
                                  for r in wb_rows], "m, kg-eq, kg, N", S,
              "best truss of the chosen option on every wheelbase from the shortest one the dome allows to "
              "wheelbase_max")
    state.set("L_wheelbase_frame", best["L_wb"], "m", S, "wheelbase with the lowest J (arms + hub + dome)")
    state.set("L_wheelbase", best["L_wb"], "m", S, "chosen by the M4 wheelbase trade")

    d: tr.Design = best["_design"]
    T = d.truss
    L_arm = best["L"]
    D, D_mem = ta.download(T.nodes, T.members, d.sections, (L_arm, 0.0), a.z_disk, a.R, a.r_vi, a.v_i, env.rho,
                           env.nu)
    best["download"] = D
    rec = truss_record(d, opt, best, a, D_mem)
    edge = on_grid_edge(ctx, best)
    reason = (f"{opt.name}: J = {best['J'] * 1000:.1f} g-eq "
              + ", ".join(f"{k} {per_option[k]['J'] * 1000:.1f}" + ("" if per_option[k]["ok"] else " (fails)")
                          for k in sorted(per_option))
              + (f"; on the grid edge: {', '.join(edge)}" if edge else ""))
    state.set("truss", rec, "m, N, kg", S, "chosen truss arm, arm frame (x along the arm, z up, top chords at z = 0)")
    state.set("truss_option", best["key"], "-", S, reason)
    state.set("truss_trade", {"rows": df.to_dict(orient="records"), "best_per_option": per_option,
                              "grid_edge": edge, "n_evaluated": len(rows)}, "-", S)
    state.set("m_arm_trusses", n * d.mass, "kg", S, f"members {d.m_members * 1000:.1f} g + nodes "
                                                     f"{d.m_nodes * 1000:.1f} g per arm")
    state.set("r_arm_root", best["r_root"], "m", S, "root-node centres, just outboard of the hub webs")
    lay = layout(state, ctx)

    # ---------------- 4b frequencies ----------------------------------------------
    f_rot_max = float(state["rpm_max"]) / 60.0
    f1 = float(d.freqs[0])
    in_band = a.band[0] <= f1 <= a.band[1]
    sf_items: dict[str, float] = {}
    for grp in sorted(set(T.group)):
        sel = [i for i, gname in enumerate(T.group) if gname == grp]
        sf_items[f"truss {grp.replace('_', ' ')}"] = float(min(d.sf_member[sel]))

    # ---------------- 4c hub box girder and canopy ribs ---------------------------
    mat_p = mats.materials[mats.assignments["base_plate"]]
    lam = bm.laminate_moduli(mat_p.layup_deg, mat_p.t_ply, mat_p.E1, mat_p.E2, mat_p.G12, mat_p.nu12)
    k_leg, h_leg = best["_k_leg"], best["_h_leg"]
    R_node = max(float(np.max(np.linalg.norm(r, axis=1))) for r in d.reactions.values())
    T_tors = a.F_break / a.sf * math.sin(a.leg_angle) * h_leg
    hub = None
    for t in mat_p.available_t or [2e-3]:
        hub = box.size_hub(M_root=a.F * (L_arm + best["c0"]), V_root=a.F, T_torsion=T_tors, R_node=R_node,
                           side=best["hub_side"], h_box=T.h[0] + 2 * rec["node_r"] + t, b_root=float(T.b[0]),
                           t_plate=t, **hk)
        plate_t = t
        if hub["ok"]:
            break
    hub["r_root"] = best["r_root"]
    hub["board_bay"] = a.board_bay
    hub["root_gap"] = best["r_root"] - best["hub_side"] / 2 - a.t_w / 2 - rec["node_r"]
    for k, v in hub["SF"].items():
        sf_items[f"hub {k}"] = v
    state.set("plate_t", plate_t, "m", S)
    state.set("laminate", lam, "Pa, m", S, f"layup {mat_p.layup_deg}")
    state.set("hub_params", {k: v for k, v in hub.items() if k != "SF"}, "m, N", S,
              "box girder: plates = flanges, 4 webs, each facing one arm (corners on the body axes)")
    state.set("m_hub_webs", hub["m_webs"], "kg", S)
    lay = layout(state, ctx)
    cp = state.get("canopy_params")
    mat_can = mats.materials[mats.assignments["canopy"]]
    mat_rib = mats.materials[mats.assignments["canopy_rib"]]
    q_can = fd.canopy_cp_peak * 0.5 * env.rho * fd.canopy_rib_speed**2
    if cp:
        # latitude ring ribs of the lens dome: bays of equal arc along the meridian from the top pole to the
        # bottom pole; ring k is a circle of radius r(s_k) at height z(s_k) (circular section: W = H = 2R)
        dome = cn.Canopy.from_params(cp)
        ribs = box.size_ribs(L=dome.meridian_length, W=dome.W, H=dome.W, t_skin=cp["t_shell"], q=q_can, E=mat_can.E,
                             nu=mat_can.nu, sigma_allow=mat_can.sigma_t * knock, rho=mat_rib.rho, t_rib=fd.rib_t,
                             d_min=fd.rib_depth_min, sf=di.sf_static,
                             shape=lambda s: float(dome.ring_at_arc(s)[0]) / dome.R)
        # flat rings whose outer edge sits on the inner skin at the ring height; the mass counts each ring
        # as built (a ring too small to be depth wide is left out)
        rings = [r for r in dome.rib_rings(ribs["spacing"], ribs["n_ribs"], ribs["depth"]) if r[2] > 0.0]
        ribs.pop("f_ribs", None)
        ribs["rings"] = rings   # [z above the equator, outer radius, inner radius]
        ribs["n_ribs"] = len(rings)
        ribs["m_ribs"] = sum(math.pi * (ro**2 - ri**2) for _, ro, ri in rings) * fd.rib_t * mat_rib.rho
        sf_items["canopy skin between ribs"] = ribs["SF_skin"]
        state.set("rib_params", dict(ribs, q=q_can), "m, Pa", S,
                  "latitude ring ribs of the lens dome: clamped-strip skin along the meridian, ring buckling")
        state.set("m_canopy_ribs", ribs["m_ribs"], "kg", S)

    # ---------------- 4d printed parts -------------------------------------------------
    mat_pod = mats.materials[mats.assignments["motor_pod"]]
    t_floor = di.seed_dims["pod_base_t"]
    sf_items["motor pod (screw bearing)"] = (mat_pod.bearing or mat_pod.sigma_t) * knock / (a.F / 4 / (fd.bolt_d * t_floor))
    mo_d = float(state["motor_outer_d"])
    # floor disc under the motor + two saddles over the tip top-chord nodes
    pod_vol = (math.pi * (mo_d / 2 + fd.pod_rim_to_wall * di.printed_wall_min) ** 2 * t_floor
               + 2 * (2 * rec["node_r"] + 2 * di.printed_wall_min) * 2 * rec["node_r"]
               * mo_d * fd.pod_saddle_len_to_motor_d)
    state.set("m_motor_pods", n * pod_vol * mat_pod.rho, "kg", S)
    if cp:
        q2 = 0.5 * env.rho * (2 * di.cruise_speed) ** 2
        sig_can = q2 * 0.5 * max(cp["W"], cp["H"]) / (2 * cp["t_shell"])
        sf_items["canopy (aero suction, membrane)"] = mat_can.sigma_t * knock / sig_can

    # ---------------- 4e legs: landing limit load, breakaway notch, 1 m drop ------
    W_land = (float(state["m_auw"]) + di.payload.mass) * g
    F_limit_leg = di.landing_load_factor * W_land / n
    ang = a.leg_angle
    mat_leg = mats.materials[mats.assignments["leg_fin"]]
    E_leg = mat_leg.E
    sigma_leg_allow = mat_leg.sigma_t * knock  # weakest: across layers (fin printed upright)
    leg_tc = 0.18
    leg_chord = None
    for c in np.arange(0.020, 0.081, 0.002):
        sec = bm.naca_section(c, leg_tc)
        sig = F_limit_leg * math.sin(ang) * h_leg * (sec["t"] / 2) / sec["I_weak"] + F_limit_leg * math.cos(ang) / sec["A"]
        if sigma_leg_allow / sig >= di.sf_static:
            leg_chord = float(c)
            break
    if leg_chord is None:
        leg_chord = 0.080
    sec = bm.naca_section(leg_chord, leg_tc)
    sig_lim = F_limit_leg * math.sin(ang) * h_leg * (sec["t"] / 2) / sec["I_weak"] + F_limit_leg * math.cos(ang) / sec["A"]
    sf_items["leg fin (3 g landing)"] = sigma_leg_allow / sig_lim
    F_break = a.F_break
    Z_needed = F_break * math.sin(ang) * h_leg / sigma_leg_allow
    t_notch = math.sqrt(6 * Z_needed / (0.6 * leg_chord))  # rectangular-ish ligament of 0.6 c
    notch_depth = max((sec["t"] - t_notch) / 2, 0.0)
    # 1 m drop: leg in series with the truss at the leg node (energy method)
    EA = opt.material.E * np.array([s.A for s in d.sections])
    k_leg_spring = 1.0 / (h_leg / (E_leg * sec["A"]) + math.sin(ang) ** 2 * h_leg**3 / (3 * E_leg * sec["I_weak"]))
    k_truss = tr.unit_stiffness_at(T, EA, T.node(k_leg, tr.BOT), 2)
    k_one = 1.0 / (1.0 / k_leg_spring + 1.0 / k_truss)
    delta_st = W_land / (n * k_one)
    F_impact = bm.impact_force(W_land / g, g, di.drop_height, delta_st)
    legs_break = F_impact / n > F_break
    F_frame = min(F_impact / n, F_break)
    # truss members under the leg cases (applied at F_break / SF): margin on the load the legs let through
    sf_drop = _leg_case_sf(d, opt, fd.K_eff) / a.sf * F_break / F_frame
    drop_ok = bool(sf_drop >= 1.0)
    r_leg = best["r_root"] + float(T.stations[k_leg])
    leg_xy = [[r_leg * math.cos(t), r_leg * math.sin(t)] for t in ARM_ANGLES]
    z_top_leg = -float(T.h[k_leg]) - rec["node_r"]
    state.set("leg_params", {"chord": leg_chord, "tc": leg_tc, "height": h_leg, "notch_depth": notch_depth,
                             "z_bottom": z_top_leg - h_leg, "z_top": z_top_leg, "r": r_leg, "xy": leg_xy,
                             "station": k_leg}, "m", S)
    state.set("m_leg_fins", n * sec["A"] * h_leg * mat_leg.rho, "kg", S)
    state.set("m_plates", 2 * lay["plate"]["area"] * plate_t * mat_p.rho, "kg", S,
              "top + base plate (box flanges), octagons past the root nodes and the box corners")

    sf_min_item = min(sf_items, key=sf_items.get)
    s = state.set
    s("L_arm", L_arm, "m", S)
    s("delta_tip", d.delta_tip, "m", S, "k_dyn T_max at the tip, truss (unit-load method)")
    s("f1_arm", f1, "Hz", S, "truss first mode, lumped node + tip masses")
    s("f_arm_modes", d.freqs.tolist(), "Hz", S)
    s("f1_ratio", f1 / f_rot_max, "-", S)
    s("f_rotor_max", f_rot_max, "Hz", S)
    s("campbell_ok", bool((not in_band) and f1 >= a.f_min), "-", S)
    s("SF_items", sf_items, "-", S, "truss leg cases at F_break / SF_static")
    s("SF_min", sf_items[sf_min_item], "-", S, sf_min_item)
    s("F_impact", F_impact, "N", S, "1 m drop, all legs, energy method")
    s("F_leg_break", F_break, "N", S)
    s("legs_break_on_drop", bool(legs_break), "-", S)
    s("SF_drop_frame", sf_drop, "-", S, "truss and hub under the load the legs let through")
    s("drop_ok", drop_ok, "-", S)

    # ---------------- 4f FEA cross-check (after the truss is written) ---------------
    fea = {"ran": False, "reason": "fea.py not available"}
    try:
        from . import fea as fea_mod

        if ctx.run_external and hasattr(fea_mod, "run_truss_fea"):
            fea = fea_mod.run_truss_fea(state, ctx)
    except Exception as exc:  # pragma: no cover
        fea = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
    if fea.get("ran"):
        fea["delta_ratio"] = fea["delta_tip"] / d.delta_tip
        if fea.get("f1"):
            fea["f1_ratio"] = fea["f1"] / f1
    state.set("fea_report", fea, "-", S)

    if ctx.plots:
        _plots(state, ctx, rows, best, d, opts, sf_items)
    return {"option": best["key"], "n_bays": T.n_bays, "h_root_mm": T.h[0] * 1000, "taper": best["taper"],
            "b_root_mm": T.b[0] * 1000, "m_arm_g": d.mass * 1000, "download_N": D, "delta_tip_mm": d.delta_tip * 1000,
            "f1_Hz": f1, "f1_ratio": f1 / f_rot_max, "plate_t_mm": plate_t * 1000, "SF_min": sf_items[sf_min_item],
            "SF_min_item": sf_min_item, "F_impact": F_impact, "legs_break": legs_break, "drop_ok": drop_ok, "fea": fea}


def _leg_case_sf(d: tr.Design, opt: tr.Option, K_eff: float) -> float:
    """Smallest member capacity / |N| under the leg cases alone."""
    L = d.truss.lengths()
    worst = math.inf
    for c, N in d.forces.items():
        if not c.startswith("leg"):
            continue
        for i, s in enumerate(d.sections):
            if abs(N[i]) < 1e-9:
                continue
            cap_t, cap_c, _ = tr.member_capacity(s, opt.material, L[i], K_eff)
            worst = min(worst, (cap_t if N[i] > 0 else cap_c) / abs(N[i]))
    return worst


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plot_wheelbase_trade(state) -> None:
    """J of the best truss of the chosen option against the wheelbase, and the dome each frame allows."""
    wb = state.get("wheelbase_trade") or []
    if not wb:
        return
    L = np.array([r["L_wb"] for r in wb]) * 1000
    J = np.array([r["J"] for r in wb]) * 1000
    ok = np.array([bool(r["ok"]) for r in wb])
    k = int(np.argmin(np.where(ok, J, np.inf)))
    fig, (a1, a2) = plotting.figure(1, 2, size=(10.0, 4.0))
    a1.plot(L, J, "-o", color=plotting.color(0), label="best truss of the chosen option")
    if (~ok).any():
        a1.plot(L[~ok], J[~ok], "x", color=plotting.color(1), ms=9, label="fails a check")
    a1.plot(L[k], J[k], "p", ms=14, mfc="none", mec="k", mew=2, label="chosen")
    a1.set_xlabel("Wheelbase (motor to motor) [mm]")
    a1.set_ylabel("J: mass + download + cruise drag [g-eq]")
    a1.set_title("4a': frame width against dome shape")
    a1.legend(fontsize=8)
    W = np.array([r["canopy_W"] for r in wb]) * 1000
    H = np.array([r["canopy_H"] for r in wb]) * 1000
    a2.plot(L, W, "-o", color=plotting.color(0), label="dome diameter 2R")
    a2.plot(L, H, "-s", color=plotting.color(2), label="dome height 2c")
    a2.axvline(L[k], color="k", ls="--", lw=1, label="chosen wheelbase")
    a2.set_xlabel("Wheelbase (motor to motor) [mm]")
    a2.set_ylabel("Lens-dome size [mm]")
    a2.set_title("Dome each frame allows (prop-disk limit)")
    a2.legend(fontsize=8)
    plotting.save(fig, "wheelbase_trade", SOURCE)


def _plots(state, ctx, rows, best, d, opts, sf_items):
    S = SOURCE
    plot_wheelbase_trade(state)
    f_rot_max = state["rpm_max"] / 60.0
    # trade: J against arm mass, per option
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
    a1.set_xlabel("Truss mass per arm [g]")
    a1.set_ylabel("J: mass + download + cruise drag [g-eq]")
    a1.set_yscale("log")
    a1.set_title("4a: manufacturing and geometry trade")
    a1.legend(fontsize=7)
    keys = sorted(opts)
    best_k = [min([x for x in rows if x["key"] == k and x["ok"]] or [x for x in rows if x["key"] == k],
                  key=lambda x: x["J"]) for k in keys]
    n = ctx.di.n_rotors
    parts = [("arm mass (4)", [n * b["mass_arm"] * 1000 for b in best_k]),
             ("hover download", [b["J_hover"] * 1000 for b in best_k]),
             ("cruise drag", [b["J_cruise"] * 1000 for b in best_k]),
             ("hub webs + plates + canopy shell", [(b["m_webs"] + b["m_plates"] + b["m_canopy"]) * 1000
                                                  for b in best_k])]
    bottom = np.zeros(len(keys))
    for i, (lab, v) in enumerate(parts):
        a2.bar(keys, v, bottom=bottom, color=plotting.color(i), label=lab)
        bottom += np.asarray(v)
    a2.set_ylabel("J of the best design per option [g-eq]")
    a2.set_title("Best of each option (A plate, B printed, C rods)")
    a2.legend(fontsize=8)
    plotting.save(fig, "truss_trade", S)

    # member forces of the chosen truss under k_dyn T_max (+Q), side and plan views
    T = d.truss
    N = d.forces["thrust +Q"]
    fig, (b1, b2) = plotting.figure(2, 1, size=(9.0, 6.0))
    nmax = max(float(np.max(np.abs(N))), 1e-9)
    for i, (p, q) in enumerate(T.members):
        P, Q = T.nodes[p] * 1000, T.nodes[q] * 1000
        col = plotting.color(6) if N[i] > 1e-6 else (plotting.color(0) if N[i] < -1e-6 else "#999999")
        lw = 0.6 + 3.0 * abs(N[i]) / nmax
        b1.plot([P[0], Q[0]], [P[2], Q[2]], color=col, lw=lw)
        b2.plot([P[0], Q[0]], [P[1], Q[1]], color=col, lw=lw)
    for ax, (u, v), lab in ((b1, (0, 2), "z [mm]"), (b2, (0, 1), "y [mm]")):
        ax.plot(T.nodes[:, u] * 1000, T.nodes[:, v] * 1000, "o", ms=3, color="k")
        ax.set_aspect("equal")
        ax.set_xlabel("x along the arm [mm]")
        ax.set_ylabel(lab)
    b1.plot([], [], color=plotting.color(6), label="tension")
    b1.plot([], [], color=plotting.color(0), label="compression")
    b1.legend(fontsize=8, loc="lower left")
    b1.set_title(f"Member forces at k_dyn T_max + Q_max ({best['option'][:1]}, {T.n_bays} bays; width ~ |N|, "
                 f"max {nmax:.0f} N)")
    b2.set_title("Plan view (top face and bottom chord)")
    plotting.save(fig, "truss_forces", S)

    # Campbell diagram with the truss modes
    rpm = np.linspace(0.15, 1.05, 50) * state["rpm_max"]
    fr = rpm / 60.0
    fig, ax = plotting.figure(size=(6.4, 4.2))
    ax.plot(rpm, fr, label="1P (rotor)")
    ax.plot(rpm, 2 * fr, label="2P (blade pass)")
    for k, f in enumerate(d.freqs[:3]):
        if f < 3 * fr[-1]:
            ax.axhline(f, color=plotting.color(3 + k), lw=2, label=f"truss mode {k + 1}: {f:.0f} Hz")
    ax.axvspan(0.85 * state["rpm_hover"], 1.15 * state["rpm_hover"], color="#BBBBBB", alpha=0.35, label="hover band")
    ax.axvline(state["rpm_max"], color="k", ls=":", lw=1)
    ax.axhline(ctx.req.requirements["R9"].target * f_rot_max, color="k", ls="--", lw=1, label="R9: 1.3 f_rot,max")
    ax.set_xlabel("Rotor speed [rpm]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title("Campbell diagram — truss arm modes vs rotor orders")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_ylim(0, max(2.2 * fr[-1], d.freqs[0] * 1.2))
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
