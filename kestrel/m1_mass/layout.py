"""Vertical stack and component positions.

One function places every component from the current design state, falling
back to ``seed_dims`` only for values whose module has not run yet.  M1, M3,
M4 and M5 all use it, so the CG, the leg height and the gripper position stay
consistent.

Stack (body frame, z up, origin on the leading-edge line of the blade arms):

    battery              on the top plate
    top plate            z = w_tab + t_plate/2          (top flange of the hub box girder; the upper tab of
                                                         each root socket bolts under it)
    blade leading edge   z = 0                          (the motor pods sit on the blade tips)
    FC stack             between the plates
    blade root trailing edge  z = -c_root
    base plate           z = -(c_root + w_tab + t_plate/2)   (bottom flange)
    blower               under the base plate, inside the gripper fairing
    gripper disc face    z_gripper_face
    payload top          z_gripper_face - h*
    leg tips             payload bottom, so the drone can land over the payload

Plan (hub box girder, PLAN §7): a square box turned so that each side faces one arm, like a cross-girder
that the arm girders frame into.  Its side, web centreline to centreline, is the larger of
    - the board bay + t_web:  board side + 2 clearance (the 30.5 mm stack boards turn with the box, M9),
    - the root socket:        b_socket = t_root + 2 w_socket (the socket lands within the web it faces).
Each root socket runs L_socket outboard of the web face and clamps the blade at its outer end:
r_root = side/2 + t_web/2 + L_socket.  The plates (box flanges) are squares turned with the box, reaching
the end of the sockets, with the corners clipped one edge distance past the box corners (an octagon).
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


def hub_side(board_bay: float, t_web: float, b_socket: float) -> float:
    """Box side, web centreline to centreline: max(board bay + t_web, b_socket)."""
    return max(board_bay + t_web, b_socket)


def root_radius(side: float, t_web: float, L_socket: float) -> float:
    """Distance from the hub centre to the blade root clamp (outer end of the root socket)."""
    return side / 2.0 + t_web / 2.0 + L_socket


def plate_outline(side: float, t_web: float, half_side: float, edge: float) -> dict:
    """Octagonal plate: square turned with the box, half-side `half_side` (the end of the root sockets),
    corners clipped at (side/2 + t_web/2) sqrt 2 + edge from the centre (past the box corners).
    Area = s^2 - 4 d^2, d = max(0, h sqrt 2 - r_clip) (each clipped corner is a right isosceles triangle)."""
    h = half_side
    r_clip = (side / 2.0 + t_web / 2.0) * math.sqrt(2.0) + edge
    d = max(0.0, h * math.sqrt(2.0) - r_clip)
    return {"half_side": h, "r_clip": r_clip, "area": (2.0 * h) ** 2 - 4.0 * d * d}


def disk_body_gap(L_wb: float, D: float, battery_dims, plate_half_side: float) -> float:
    """Plan-view gap between a prop disk and the hub body: the disk centre sits on the 45 deg arm at L_wb / 2;
    the body is the battery (its corners at (+-l/2, +-w/2)) and the octagonal plates (half-side h along the
    arm direction).  gap = min(distance to the nearest battery corner, L_wb / 2 - h) - D / 2."""
    c = L_wb / 2 / math.sqrt(2.0)
    l, w = battery_dims[0], battery_dims[1]
    d_bat = math.hypot(c - l / 2, c - w / 2)
    return min(d_bat, L_wb / 2 - plate_half_side) - D / 2


def wheelbase_body_min(D: float, clearance: float, battery_dims, plate_half_side: float) -> float:
    """Smallest wheelbase with disk_body_gap >= clearance.  With r = D/2 + clearance and the battery corner
    (a, b) = (l/2, w/2) nearest to the disk centre (c, c), c = L / (2 sqrt 2):
        (c - a)^2 + (c - b)^2 = r^2   ->   c = [(a + b) + sqrt(2 r^2 - (a - b)^2)] / 2
    and for the plates L / 2 - h >= r.  The larger of the two governs."""
    r = D / 2 + clearance
    a, b = battery_dims[0] / 2, battery_dims[1] / 2
    c = ((a + b) + math.sqrt(2.0 * r * r - (a - b) ** 2)) / 2.0
    return max(2.0 * math.sqrt(2.0) * c, 2.0 * (plate_half_side + r))


def contents_box(bd, side: float, t_web: float, z_top_plate: float, z_base_plate: float, t_plate: float) -> dict:
    """The hub body that meets the flow: the battery on the top plate and the hub box girder between the
    plates (turned 45 deg: corners on the body axes, (side + t_web) / sqrt 2 from the centre).  Heights of
    the parts are measured from the middle of the whole stack (z_center)."""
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


def seed_socket_length(ctx: Context) -> float:
    """Root socket length before M4: one bolt row of two bolts, (2 edge + pitch) d."""
    fd = ctx.di.frame
    return (2.0 * fd.bolt_edge + fd.bolt_pitch) * fd.bolt_d


def layout(state: DesignState, ctx: Context) -> dict:
    sd = ctx.di.seed_dims
    pl = ctx.di.payload
    fd = ctx.di.frame
    arm = state.get("arm") or {}
    w_s = float(arm.get("w_socket", fd.socket_wall_min))
    c_root = float(arm.get("c_root", sd["arm_c_root"]))
    w_tab = float(arm.get("w_tab", w_s))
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

    z_top_plate = w_tab + t_plate / 2
    z_base_plate = -(c_root + w_tab + t_plate / 2)
    # The socket bolts run through both plates: their heads stand on the top plate under the battery and
    # their nuts hang under the base plate over the blower.  The battery lies on a pad as thick as a bolt head,
    # the blower hangs one nut height below the plate (the fairing closes the gap, M5).
    z_battery = z_top_plate + t_plate / 2 + fd.bolt_head_h + bd[2] / 2
    z_blower = z_base_plate - t_plate / 2 - fd.nut_h - gd["blower_l"] / 2
    z_gripper_face = z_blower - gd["blower_l"] / 2 - gd.get("duct_l", sd["gripper_duct_l"]) - gd["disc_t"]
    z_payload = z_gripper_face - h_star - pl.thickness / 2
    z_leg_bottom = z_gripper_face - h_star - pl.thickness
    # motor pod: sleeve wall over the blade tip, then the pod floor, then the motor
    z_pod_floor = w_s + sd["pod_base_t"]
    z_motor = z_pod_floor + m_h / 2
    z_rotor = z_pod_floor + m_h + sd["prop_hub_offset"]

    r_motor = L_wb / 2
    motors = [[r_motor * math.cos(a), r_motor * math.sin(a), z_motor] for a in ARM_ANGLES]
    rotors = [[r_motor * math.cos(a), r_motor * math.sin(a), z_rotor] for a in ARM_ANGLES]

    # hub box girder: side from the board bay and the root socket; blade clamp at the end of the socket
    s_board = board_side(state, ctx)
    bay = s_board + 2.0 * ctx.di.electronics.bay_clearance
    hp = state.get("hub_params") or {}
    t_web = float(hp.get("t_web", min(ctx.mats.materials[ctx.mats.assignments["hub_web"]].available_t or [1e-3])))
    if arm:   # the sized arm says where it sits
        side, r_root, L_sock = float(arm["hub_side"]), float(arm["r_root"]), float(arm["L_socket"])
        b_socket = float(arm["b_socket"])
    else:
        b_socket = sd["arm_t_root"] + 2.0 * w_s
        L_sock = seed_socket_length(ctx)
        side = hub_side(bay, t_web, b_socket)
        r_root = root_radius(side, t_web, L_sock)
    L_arm = r_motor - r_root
    edge = fd.bolt_edge * fd.bolt_d
    plate = plate_outline(side, t_web, r_root, edge)

    return {
        "c_root": c_root,
        "w_socket": w_s,
        "w_tab": w_tab,
        "b_socket": b_socket,
        "L_socket": L_sock,
        "h_box": z_top_plate - z_base_plate,
        "t_plate": t_plate,
        "z_top_plate": z_top_plate,
        "z_base_plate": z_base_plate,
        "z_battery": z_battery,
        "z_blower": z_blower,
        "z_gripper_face": z_gripper_face,
        "z_payload": z_payload,
        "z_leg_bottom": z_leg_bottom,
        "z_pod_floor": z_pod_floor,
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
