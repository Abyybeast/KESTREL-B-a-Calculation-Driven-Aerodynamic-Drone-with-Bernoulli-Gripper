"""Vertical stack and component positions.

One function places every component from the current design state, falling
back to ``seed_dims`` only for values whose module has not run yet.  M1, M3,
M4 and M5 all use it, so the CG, the canopy envelope, the leg height and the
gripper position stay consistent.

Stack (body frame, z up, origin on the tube centrelines):

    battery            on the top plate
    top plate          z = +(d_tube/2 + t_plate/2)
    tubes + FC stack   z = 0  (FC between the plates)
    base plate         z = -(d_tube/2 + t_plate/2)
    blower             under the base plate, inside the gripper fairing
    gripper disc face  z_gripper_face
    payload top        z_gripper_face - h*
    leg tips           payload bottom, so the drone can land over the payload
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


def layout(state: DesignState, ctx: Context) -> dict:
    sd = ctx.di.seed_dims
    pl = ctx.di.payload
    d_tube = _get(state, "tube_do", sd["tube_do"])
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

    z_top_plate = d_tube / 2 + t_plate / 2
    z_base_plate = -z_top_plate
    z_battery = z_top_plate + t_plate / 2 + bd[2] / 2
    z_blower = z_base_plate - t_plate / 2 - gd["blower_l"] / 2
    z_gripper_face = z_blower - gd["blower_l"] / 2 - gd.get("duct_l", sd["gripper_duct_l"]) - gd["disc_t"]
    z_payload = z_gripper_face - h_star - pl.thickness / 2
    z_leg_bottom = z_gripper_face - h_star - pl.thickness
    z_motor = d_tube / 2 + sd["pod_base_t"] + m_h / 2
    z_rotor = d_tube / 2 + sd["pod_base_t"] + m_h + sd["prop_hub_offset"]

    r_motor = L_wb / 2
    motors = [[r_motor * math.cos(a), r_motor * math.sin(a), z_motor] for a in ARM_ANGLES]
    rotors = [[r_motor * math.cos(a), r_motor * math.sin(a), z_rotor] for a in ARM_ANGLES]

    cp = state.get("canopy_params") or {"L": sd["canopy_L"], "W": sd["canopy_W"], "H": sd["canopy_H"]}
    r_clamp = _get(state, "r_clamp", 0.5 * min(cp["W"], cp["L"]) * 0.9)
    L_arm = r_motor - r_clamp

    # internal box the canopy must enclose: battery on top, plates, FC
    box_z_lo = z_base_plate - t_plate / 2
    box_z_hi = z_battery + bd[2] / 2
    return {
        "d_tube": d_tube,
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
        "r_clamp": r_clamp,
        "L_arm": L_arm,
        "motors": motors,
        "rotors": rotors,
        "battery_dims": list(bd),
        "gripper_dims": gd,
        "inner_box": {"L": float(bd[0]), "W": float(max(bd[1], 0.0)), "H": float(box_z_hi - box_z_lo),
                      "z_center": float(0.5 * (box_z_hi + box_z_lo))},
    }
