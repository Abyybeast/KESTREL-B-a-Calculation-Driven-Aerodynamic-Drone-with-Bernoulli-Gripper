"""CAD parameter set: every dimension the CAD uses, derived from design_state.

This is the only place where geometry numbers are assembled.  Values come from
``design_state.json``; the few CAD-only choices (wall of a motor pod, size of a
rim pad, ...) are the named ratios in :data:`DERIVED_RATIOS`, each expressed
relative to a computed dimension, so they scale with the design.

Both the numpy mesh builder (``geometry.py``) and the FreeCAD macro template use
this parameter set, so the two CAD paths cannot drift apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Named CAD-only ratios (dimensionless).  Change here, never inline.
# ---------------------------------------------------------------------------
DERIVED_RATIOS: dict[str, tuple[float, str]] = {
    "canopy_tip_xi": (0.002, "nose/tail truncation of the canopy loft, fraction of canopy length (keeps end sections non-degenerate)"),
    "plate_clearance_to_shell": (1.0, "gap between base-plate edge and canopy inner wall, in canopy shell thicknesses"),
    "tube_overhang_to_motor_d": (0.5, "tube runs past the motor axis by this fraction of the motor diameter"),
    "fairing_tube_x_frac": (0.30, "tube centre at this chord fraction of the NACA fairing (max-thickness station)"),
    "pod_radius_to_motor_r": (1.0, "motor-pod outer radius / motor outer radius (no step in the flow)"),
    "pod_tail_to_motor_d": (0.9, "pod tail length below the tube / motor diameter"),
    "pod_seat_to_shell": (2.0, "motor seat thickness of the pod / canopy shell thickness"),
    "boss_w_to_bolt_d": (2.5, "clamp bolt-boss width / bolt diameter"),
    "notch_height_to_depth": (1.5, "breakaway-notch height / notch depth"),
    "notch_min_fraction": (0.1, "minimum remaining thickness fraction at the notch (if notch_depth >= half thickness)"),
    "notch_z_frac": (0.15, "notch position below the leg root, fraction of leg height"),
    "pad_size_to_rg": (0.12, "gripper rim-pad size / gripper disc radius"),
    "gripper_pad_count": (6, "number of rim friction pads"),
    "prop_disk_t_to_d": (0.005, "visual thickness of the prop reference disk / prop diameter"),
    "fc_height_to_plate": (0.0, "unused unless fc_dims is in design_state"),
}


def ratio(name: str) -> float:
    return DERIVED_RATIOS[name][0]


# ---------------------------------------------------------------------------
# canopy shape
# ---------------------------------------------------------------------------

def canopy_factor(xi, x_max_frac: float, n_nose: float, n_tail: float):
    """Section scale factor f(xi) in [0, 1] along the canopy, xi = s/L from the nose.

    Nose (xi <= xi_m): superellipse  f = (1 - (1 - xi/xi_m)^n_nose)^(1/n_nose)  (n=2: ellipse).
    Tail (xi >  xi_m): power taper   f = 1 - ((xi - xi_m)/(1 - xi_m))^n_tail  (pointed tail).
    Section at xi is an ellipse with semi-axes f*W/2 (lateral) and f*H/2 (vertical).
    Identical to kestrel.m3_aero.canopy.Canopy.f (M3 sizes the shape, M7 draws it).
    """
    xi = np.asarray(xi, float)
    xm = float(x_max_frac)
    f = np.empty_like(xi)
    nose = xi <= xm
    u = np.clip(1.0 - xi[nose] / xm, 0.0, 1.0)
    f[nose] = (1.0 - u ** n_nose) ** (1.0 / n_nose)
    v = np.clip((xi[~nose] - xm) / (1.0 - xm), 0.0, 1.0)
    f[~nose] = 1.0 - v ** n_tail
    return f


def canopy_stations(n: int, x_max_frac: float, tip_xi: float) -> np.ndarray:
    """Station positions xi in [tip, 1-tip], clustered at both ends, max-thickness included."""
    t = np.linspace(0.0, np.pi, n)
    xi = tip_xi + (1.0 - 2.0 * tip_xi) * 0.5 * (1.0 - np.cos(t))
    xi = np.unique(np.append(xi, x_max_frac))
    return xi


# ---------------------------------------------------------------------------
# parameter set
# ---------------------------------------------------------------------------

@dataclass
class P:
    value: float
    unit: str
    desc: str


def _f(state, key, default=None):
    v = state.get(key, default)
    if v is None:
        raise KeyError(f"M7 needs design_state key {key!r}")
    return v


def cad_params(state, ctx) -> dict[str, P]:
    """All CAD dimensions in SI (metres, degrees for angles, - for ratios)."""
    cp = _f(state, "canopy_params")
    leg = _f(state, "leg_params")
    clamp = _f(state, "clamp_params")
    gd = _f(state, "gripper_dims")
    bat = list(_f(state, "battery_dims"))
    pay = ctx.di.payload

    p: dict[str, P] = {}

    def put(k, v, u, d):
        p[k] = P(float(v), u, d)

    # canopy
    put("canopy_L", cp["L"], "m", "canopy length")
    put("canopy_W", cp["W"], "m", "canopy max width")
    put("canopy_H", cp["H"], "m", "canopy max height")
    put("canopy_xmax", cp["x_max_frac"], "-", "max-thickness position / L")
    put("canopy_nnose", cp["n_nose"], "-", "nose exponent")
    put("canopy_ntail", cp["n_tail"], "-", "tail exponent")
    put("canopy_t", cp["t_shell"], "m", "canopy shell thickness")
    put("canopy_zc", cp["z_center"], "m", "canopy axis height above O")
    put("canopy_xc", cp.get("x_center", 0.0), "m", "body-frame x of the canopy max-thickness station")
    put("canopy_inc", cp.get("incidence_deg", 0.0), "deg", "canopy nose-up incidence (negative = nose down)")
    put("canopy_tip_xi", ratio("canopy_tip_xi"), "-", DERIVED_RATIOS["canopy_tip_xi"][1])

    # frame / arms
    n_rot = int(getattr(ctx.di, "n_rotors", 4))
    put("n_rotors", n_rot, "-", "number of arms")
    put("arm_psi0", 180.0 / n_rot, "deg", "first arm direction from +x (X configuration)")
    L_wb = _f(state, "L_wheelbase")
    do = _f(state, "tube_do")
    wall = _f(state, "tube_wall")
    put("wheelbase", L_wb, "m", "motor-to-motor diagonal")
    put("r_motor", L_wb / 2.0, "m", "motor axis radius from O")
    put("tube_do", do, "m", "arm tube outer diameter")
    put("tube_di", do - 2.0 * wall, "m", "arm tube inner diameter")
    put("L_arm", _f(state, "L_arm"), "m", "free cantilever length")
    put("r_clamp", _f(state, "r_clamp"), "m", "clamp (cantilever root) radius")
    put("clamp_len", clamp["length"], "m", "clamp length along the arm")
    put("clamp_wall", clamp["wall"], "m", "clamp wall")
    put("clamp_bolt_d", clamp["bolt_d"], "m", "clamp bolt diameter")
    put("boss_w", ratio("boss_w_to_bolt_d") * clamp["bolt_d"], "m", DERIVED_RATIOS["boss_w_to_bolt_d"][1])
    mot_d = _f(state, "motor_outer_d")
    put("motor_d", mot_d, "m", "motor outer diameter")
    put("motor_h", _f(state, "motor_height"), "m", "motor height")
    put("motor_bc", state.get("motor_bolt_circle", 0.5 * mot_d), "m", "motor bolt circle")
    put("tube_r_in", p["r_clamp"].value - clamp["length"], "m", "inner end of the tube (clamp inboard edge)")
    put("tube_r_out", L_wb / 2.0 + ratio("tube_overhang_to_motor_d") * mot_d, "m", DERIVED_RATIOS["tube_overhang_to_motor_d"][1])
    put("arm_fairing", 1.0 if state.get("arm_fairing", False) else 0.0, "-", "1 = NACA fairing fitted")
    put("arm_chord", state.get("arm_chord", 0.0) or 0.0, "m", "fairing chord")
    put("arm_tc", state.get("arm_tc", 0.0) or 0.0, "-", "fairing thickness ratio")
    put("fair_xc", ratio("fairing_tube_x_frac"), "-", DERIVED_RATIOS["fairing_tube_x_frac"][1])
    put("pod_r", ratio("pod_radius_to_motor_r") * mot_d / 2.0, "m", DERIVED_RATIOS["pod_radius_to_motor_r"][1])
    put("pod_tail", ratio("pod_tail_to_motor_d") * mot_d, "m", DERIVED_RATIOS["pod_tail_to_motor_d"][1])
    put("pod_seat", ratio("pod_seat_to_shell") * cp["t_shell"], "m", DERIVED_RATIOS["pod_seat_to_shell"][1])
    put("pod_wall", cp["t_shell"], "m", "pod wall = canopy shell thickness")
    put("fair_r_in", p["r_clamp"].value, "m", "fairing inboard end radius")
    put("fair_r_out", L_wb / 2.0 - p["pod_r"].value, "m", "fairing outboard end radius (pod start)")
    put("prop_D", _f(state, "prop_D"), "m", "prop diameter")
    put("z_rotor", _f(state, "z_rotor"), "m", "prop plane height above O")
    put("prop_t", ratio("prop_disk_t_to_d") * p["prop_D"].value, "m", DERIVED_RATIOS["prop_disk_t_to_d"][1])

    # plate
    put("plate_t", _f(state, "plate_t"), "m", "base plate thickness")
    put("plate_z_top", -do / 2.0, "m", "base plate top face (tube underside)")
    put("top_plate_z_bot", do / 2.0, "m", "top plate bottom face (tube top side)")
    put("plate_clear", ratio("plate_clearance_to_shell") * cp["t_shell"], "m", DERIVED_RATIOS["plate_clearance_to_shell"][1])

    # centre stack (M9 boards): M3 hole pattern through both plates, board yaw, stack clearances
    el = getattr(ctx.di, "electronics", None)
    if el is not None:
        from kestrel.m9_electronics.boards import board_yaw_deg
        put("stack_pattern", el.stack_pattern, "m", "FC/PDB M3 hole pattern (square)")
        put("stack_hole_d", el.stack_hole_d, "m", "M3 clearance hole in the plates")
        put("pcb_yaw", board_yaw_deg(), "deg", "board yaw about +z: each ESC edge faces its motor arm (PX4 quad X)")
        put("stack_clear", el.stack_clearance, "m", "min. gap part -> next board or plate; the slack is spread evenly")
        put("spacer_d", el.stack_spacer_d, "m", "M3 round spacer outer diameter")

    # legs
    put("leg_chord", leg["chord"], "m", "leg fin chord")
    put("leg_tc", leg["tc"], "-", "leg fin thickness ratio")
    put("leg_h", leg["height"], "m", "leg fin height")
    put("leg_z_bottom", leg["z_bottom"], "m", "leg fin bottom (ground contact)")
    put("notch_depth", leg["notch_depth"], "m", "breakaway notch depth per side")
    put("notch_h", ratio("notch_height_to_depth") * leg["notch_depth"], "m", DERIVED_RATIOS["notch_height_to_depth"][1])
    put("notch_z_frac", ratio("notch_z_frac"), "-", DERIVED_RATIOS["notch_z_frac"][1])
    put("notch_min", ratio("notch_min_fraction"), "-", DERIVED_RATIOS["notch_min_fraction"][1])
    for i, (x, y) in enumerate(leg["xy"]):
        put(f"leg{i}_x", x, "m", f"leg {i} x")
        put(f"leg{i}_y", y, "m", f"leg {i} y")

    # gripper
    put("R_g", _f(state, "R_g"), "m", "gripper disc radius")
    put("r_0", _f(state, "r_0"), "m", "gripper inlet radius")
    put("h_star", _f(state, "h_star"), "m", "operating gap")
    put("z_face", _f(state, "z_gripper_face"), "m", "gripper disc face height")
    put("disc_t", gd["disc_t"], "m", "gripper disc thickness")
    put("gfair_h", gd["fairing_h"], "m", "gripper fairing height")
    put("blower_d", gd["blower_d"], "m", "blower diameter")
    put("blower_l", gd["blower_l"], "m", "blower length")
    put("pad_size", ratio("pad_size_to_rg") * p["R_g"].value, "m", DERIVED_RATIOS["pad_size_to_rg"][1])
    put("pad_count", ratio("gripper_pad_count"), "-", DERIVED_RATIOS["gripper_pad_count"][1])

    # reference bodies
    put("bat_L", bat[0], "m", "battery length")
    put("bat_W", bat[1], "m", "battery width")
    put("bat_H", bat[2], "m", "battery height")
    bx, by, bz = _battery_position(state, do, bat)
    put("bat_x", bx, "m", "battery centre x")
    put("bat_y", by, "m", "battery centre y")
    put("bat_z", bz, "m", "battery centre z")
    fc = state.get("fc_dims")
    if fc:
        put("fc_L", fc[0], "m", "FC length")
        put("fc_W", fc[1], "m", "FC width")
        put("fc_H", fc[2], "m", "FC height")
    put("payload_d", pay.diameter, "m", "payload diameter")
    put("payload_t", pay.thickness, "m", "payload thickness")
    return p


def _battery_position(state, do, bat):
    """Battery centre from M1's mass table when present, else resting on the tube plane."""
    for row in state.get("mass_table", []) or []:
        if "battery" in str(row.get("part", "")).lower():
            try:
                return float(row["x"]), float(row["y"]), float(row["z"])
            except (KeyError, TypeError, ValueError):
                break
    return 0.0, 0.0, do / 2.0 + bat[2] / 2.0


def arm_angles(n_rotors: int = 4) -> list[float]:
    """Arm directions [rad], X configuration: 180/n + 360 i/n deg (quad: 45, 135, 225, 315)."""
    return [math.radians(180.0 / n_rotors + 360.0 * i / n_rotors) for i in range(n_rotors)]


def naca00_half_thickness(x, tc: float):
    """NACA 4-digit symmetric half-thickness (closed trailing edge), x = chord fraction."""
    x = np.asarray(x, float)
    return 5.0 * tc * (0.2969 * np.sqrt(np.clip(x, 0, None)) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)


def naca00_loop(chord: float, tc: float, n: int = 40) -> np.ndarray:
    """Closed CCW NACA 00xx loop in (u, v): u along chord from LE (0) to TE (chord)."""
    beta = np.linspace(0.0, np.pi, n + 1)
    x = 0.5 * (1.0 - np.cos(beta))  # 0 .. 1 cosine spacing
    yt = naca00_half_thickness(x, tc)
    upper = np.column_stack([x[::-1], yt[::-1]])          # TE -> LE (includes both)
    lower = np.column_stack([x[1:-1], -yt[1:-1]])         # LE -> TE (exclusive)
    loop = np.vstack([upper, lower]) * chord
    return loop
