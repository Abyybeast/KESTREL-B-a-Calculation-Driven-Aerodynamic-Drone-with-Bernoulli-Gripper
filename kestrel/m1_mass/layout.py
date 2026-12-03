"""Vertical stack and component positions.

One function places every component from the current design state, falling
back to ``seed_dims`` only for values whose module has not run yet.  M1, M3,
M4 and M5 all use it, so the CG, the canopy envelope, the leg height and the
gripper position stay consistent.

Stack (body frame, z up, origin on the top-chord plane of the truss arms):

    battery              on the top plate
    top plate            z = c_node + t_plate/2      (top flange of the hub box girder; the top chords
                                                      bolt under it through nodes of half-size c_node)
    truss top chords     z = 0                       (motor pods sit on the tip top nodes)
    FC stack             between the plates
    truss bottom chord   z = -h_root at the hub
    base plate           z = -(h_root + c_node + t_plate/2)   (bottom flange)
    blower               under the base plate, inside the gripper fairing
    gripper disc face  z_gripper_face
    payload top        z_gripper_face - h*
    leg tips           payload bottom, so the drone can land over the payload

Plan (hub box girder, PLAN §7): a square box turned so that each side faces one arm, like a cross-girder
that the arm girders frame into.  Its side is the larger of
    - the board bay:   board side + 2 clearance (the 30.5 mm stack boards turn with the box, M9),
    - the arm root:    b_root + 2 c_node (both root top-chord nodes land within the web they face);
web centreline to centreline, so the side adds one web thickness.  The root nodes sit just outboard of
the web: r_root = side/2 + t_web/2 + c_node.  The plates (box flanges) are squares turned with the box,
reaching one edge distance past the root nodes, with the corners clipped one edge distance past the box
corners (an octagon).
"""

from __future__ import annotations

import math

import numpy as np

from kestrel.core.context import Context
from kestrel.core.state import DesignState

ARM_ANGLES = np.deg2rad([45.0, 135.0, 225.0, 315.0])


def _get(state: DesignState, key: str, seed: float) -> float:
    v = state.get(key)
    return float(seed if v is None else v)


def hub_side(board_bay: float, t_web: float, b_root: float, c_node: float) -> float:
    """Box side, web centreline to centreline: max(board bay + t_web, b_root + 2 c_node)."""
    return max(board_bay + t_web, b_root + 2.0 * c_node)


def root_radius(side: float, t_web: float, c_node: float) -> float:
    """Distance from the hub centre to the root-node centres (just outboard of the web face)."""
    return side / 2.0 + t_web / 2.0 + c_node


def plate_outline(side: float, t_web: float, r_root: float, edge: float) -> dict:
    """Octagonal plate: square turned with the box, half-side r_root + edge (past the root nodes), corners
    clipped at (side/2 + t_web/2) sqrt 2 + edge from the centre (past the box corners).
    Area = s^2 - 4 d^2, d = max(0, h sqrt 2 - r_clip) (each clipped corner is a right isosceles triangle)."""
    h = r_root + edge
    r_clip = (side / 2.0 + t_web / 2.0) * math.sqrt(2.0) + edge
    d = max(0.0, h * math.sqrt(2.0) - r_clip)
    return {"half_side": h, "r_clip": r_clip, "area": (2.0 * h) ** 2 - 4.0 * d * d}


def contents_box(bd, side: float, t_web: float, z_top_plate: float, z_base_plate: float, t_plate: float) -> dict:
    """What the canopy must enclose: the battery on the top plate and the hub box girder between the plates
    (turned 45 deg: corners on the body axes, (side + t_web) / sqrt 2 from the centre).  Heights of the
    parts are measured from the middle of the whole stack (z_center)."""
    ext = (side + t_web) * math.sqrt(2.0)
    z_lo = z_base_plate - t_plate / 2
    z_plate_top = z_top_plate + t_plate / 2
    z_hi = z_plate_top + bd[2]
    zc = float(0.5 * (z_hi + z_lo))
    return {"L": float(max(bd[0], ext)), "W": float(max(bd[1], ext)), "H": float(z_hi - z_lo), "z_center": zc,
            "parts": [
                {"name": "battery", "hx": bd[0] / 2, "hy": bd[1] / 2, "hd": math.inf,
                 "z_lo": z_plate_top - zc, "z_hi": z_hi - zc},
                {"name": "hub box", "hx": ext / 2, "hy": ext / 2, "hd": ext / 2,
                 "z_lo": z_lo - zc, "z_hi": z_plate_top - zc},
            ]}


def board_side(state: DesignState, ctx: Context) -> float:
    """Side of the stack boards: the 30.5 mm pattern rule (M9 equation), or the placed boards if larger."""
    from kestrel.m9_electronics import equations as eq

    el = ctx.di.electronics
    s = eq.stack_board_side(el.stack_pattern, el.stack_hole_d, el.hole_keepout, el.edge_margin)
    for v in (state.get("pcb_mass") or {}).values():
        s = max(s, float(v.get("side", 0.0)))
    return s


def layout(state: DesignState, ctx: Context) -> dict:
    sd = ctx.di.seed_dims
    pl = ctx.di.payload
    tr = state.get("truss") or {}
    h_root = float(tr.get("h_root", sd["truss_h_root"]))
    c_node = float(tr.get("node_r", sd["truss_node_r"]))
    t_plate = _get(state, "plate_t", sd["plate_t"])
    L_wb = _get(state, "L_wheelbase", sd["L_wheelbase"])
    m_h = _get(state, "motor_height", sd["motor_height"])
    bd = state.get("battery_dims") or [sd["battery_l"], sd["battery_w"], sd["battery_h"]]
    gd = state.get("gripper_dims") or {
        "disc_t": sd["gripper_disc_t"],
        "blower_d": sd["blower_d"],
        "blower_l": sd["blower_l"],
        "duct_l": sd["gripper_duct_l"],
    }
    h_star = _get(state, "h_star", 0.3e-3)

    z_top_plate = c_node + t_plate / 2
    z_base_plate = -(h_root + c_node + t_plate / 2)
    z_battery = z_top_plate + t_plate / 2 + bd[2] / 2
    z_blower = z_base_plate - t_plate / 2 - gd["blower_l"] / 2
    z_gripper_face = z_blower - gd["blower_l"] / 2 - gd.get("duct_l", sd["gripper_duct_l"]) - gd["disc_t"]
    z_payload = z_gripper_face - h_star - pl.thickness / 2
    z_leg_bottom = z_gripper_face - h_star - pl.thickness
    z_motor = c_node + sd["pod_base_t"] + m_h / 2
    z_rotor = c_node + sd["pod_base_t"] + m_h + sd["prop_hub_offset"]

    r_motor = L_wb / 2
    motors = [[r_motor * math.cos(a), r_motor * math.sin(a), z_motor] for a in ARM_ANGLES]
    rotors = [[r_motor * math.cos(a), r_motor * math.sin(a), z_rotor] for a in ARM_ANGLES]

    # hub box girder: side from the board bay and the arm root, root nodes just outboard of the webs
    s_board = board_side(state, ctx)
    bay = s_board + 2.0 * ctx.di.electronics.bay_clearance
    hp = state.get("hub_params") or {}
    t_web = float(hp.get("t_web", min(ctx.mats.materials[ctx.mats.assignments["hub_web"]].available_t or [1e-3])))
    if tr:   # the sized truss says where it sits
        side, r_root = float(tr["hub_side"]), float(tr["r_root"])
    else:
        side = hub_side(bay, t_web, sd["truss_b_root"], c_node)
        r_root = root_radius(side, t_web, c_node)
    L_arm = r_motor - r_root
    edge = max(c_node, 2.0 * ctx.di.frame.bolt_d)
    plate = plate_outline(side, t_web, r_root, edge)

    return {
        "h_root": h_root,
        "c_node": c_node,
        "h_box": z_top_plate - z_base_plate,
        "t_plate": t_plate,
        "z_top_plate": z_top_plate,
        "z_base_plate": z_base_plate,
        "z_battery": z_battery,
        "z_blower": z_blower,
        "z_gripper_face": z_gripper_face,
        "z_payload": z_payload,
        "z_leg_bottom": z_leg_bottom,
        "z_motor": z_motor,
        "z_rotor": z_rotor,
        "r_motor": r_motor,
        "r_root": r_root,
        "L_arm": L_arm,
        "hub_side": side,
        "board_side": s_board,
        "board_bay": bay,
        "t_web": t_web,
        "plate": plate,
        "motors": motors,
        "rotors": rotors,
        "battery_dims": list(bd),
        "gripper_dims": gd,
        "inner_box": contents_box(bd, side, t_web, z_top_plate, z_base_plate, t_plate),
    }
