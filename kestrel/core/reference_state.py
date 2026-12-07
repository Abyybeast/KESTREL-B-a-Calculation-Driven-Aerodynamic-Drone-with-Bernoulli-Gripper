"""A complete, physically plausible design state for testing modules in isolation.

These are *test fixtures*, not design values: the pipeline never reads them.  They
let M6 or M7 be developed and tested before M1–M5 have run.
"""

from __future__ import annotations

import numpy as np

from .state import DesignState

REFERENCE_VALUES: dict[str, tuple] = {
    # M1
    "m_auw": (1.75, "kg"),
    "m_payload": (0.10, "kg"),
    "r_cg": ([0.0, 0.0, -0.012], "m"),
    "r_cg_payload": ([0.0, 0.0, -0.022], "m"),
    "I_tensor": ([[0.0220, 0.0, 0.0], [0.0, 0.0235, 0.0], [0.0, 0.0, 0.0410]], "kg m^2"),
    "I_tensor_payload": ([[0.0232, 0.0, 0.0], [0.0, 0.0247, 0.0], [0.0, 0.0, 0.0411]], "kg m^2"),
    "dz_cg_payload": (-0.010, "m"),
    # M2
    "prop_id": ("ref_13x4.4", "-"),
    "motor_id": ("ref_3508_580", "-"),
    "battery_id": ("ref_4s2p_21700", "-"),
    "prop_D": (0.3302, "m"),
    "prop_pitch": (0.1118, "m"),
    "L_wheelbase": (0.52, "m"),
    "k_T": (3.69e-5, "N/(rad/s)^2"),
    "k_Q": (8.7e-7, "N m/(rad/s)^2"),
    "omega_hover": (341.0, "rad/s"),
    "omega_max": (764.0, "rad/s"),
    "rpm_hover": (3256.0, "rpm"),
    "rpm_max": (7296.0, "rpm"),
    "T_hover": (4.29, "N"),
    "T_max": (21.5, "N"),
    "Q_max": (0.51, "N m"),
    "tau_motor": (0.04, "s"),
    "motor_kv": (580.0, "rpm/V"),
    "motor_rm": (0.12, "ohm"),
    "motor_i0": (0.5, "A"),
    "motor_outer_d": (0.042, "m"),
    "motor_height": (0.030, "m"),
    "motor_mass": (0.085, "kg"),
    "motor_bolt_circle": (0.019, "m"),
    "motor_stator_d": (0.035, "m"),
    "motor_stator_h": (0.008, "m"),
    "motor_shaft_d": (0.004, "m"),
    "motor_total_h": (0.038, "m"),
    "motor_slots": (12.0, "-"),
    "motor_poles": (14.0, "-"),
    "prop_blades": (2, "-"),
    "prop_hub_d": (0.033, "m"),
    "battery_v_nom": (14.4, "V"),
    "battery_cells": ([4, 2], "-"),
    "esc_id": ("ta_esc40", "-"),            # row of tests/data/catalog_min/avionics.csv
    "I_motor_max": (12.0, "A"),
    "I_batt_max": (50.0, "A"),
    "P_hover_gripper": (175.0, "W"),
    "battery_capacity": (8.4, "Ah"),
    "battery_r_pack": (0.025, "ohm"),
    "battery_dims": ([0.145, 0.045, 0.045], "m"),
    "P_hover": (150.0, "W"),
    "t_hover": (1700.0, "s"),
    "t_hover_gripper": (1300.0, "s"),
    "throttle_hover": (0.47, "-"),
    "tw_ratio": (4.7, "-"),
    "FM_bemt": (0.68, "-"),
    "z_rotor": (0.045, "m"),
    "induced_velocity_profile": ({"r": list(np.linspace(0.02, 0.165, 12)), "v_i": list(4.5 * np.sin(np.linspace(0.3, 2.9, 12)) + 1.0)}, "m, m/s"),
    "prop_mass": (0.020, "kg"),
    # M3
    "marginal_power": ({"dPh_dm": 100.0, "dPc_dm": 70.0, "dPc_dD": 12.0, "V_cruise": 10.0}, "W/kg, W/N"),
    "arm_download": (0.03, "N"),
    "thrust_loss_arm": (0.007, "-"),
    "body_frontal_area": (0.0055, "m^2"),
    "CD_body": (1.10, "-"),
    "CdA_x": (0.0060, "m^2"),
    "CdA_y": (0.0085, "m^2"),
    "CdA_z": (0.0300, "m^2"),
    "k_H": (0.035, "N s/m"),
    "V_min_power": (9.5, "m/s"),
    "cruise_power_excess": (0.01, "-"),
    "V_best_range": (13.0, "m/s"),
    "theta_cruise": (0.10, "rad"),
    # M4 (the blade arm, its legs and the hub are added by reference_arm: built with M4's own equations)
    "plate_t": (0.001, "m"),
    "delta_tip": (0.0008, "m"),
    "SF_min": (2.4, "-"),
    "f1_arm": (180.0, "Hz"),
    "f1_ratio": (1.45, "-"),
    "F_impact": (180.0, "N"),
    "drop_ok": (True, "-"),
    # M5
    "gripper_type": ("bernoulli", "-"),
    "R_g": (0.045, "m"),
    "r_0": (0.006, "m"),
    "h_star": (0.00025, "m"),
    "F_lift_curve": ({"h": list(np.linspace(0.05e-3, 2.0e-3, 40)),
                       "F": list(3.0 * (np.linspace(0.05e-3, 2.0e-3, 40) / 0.4e-3) * np.exp(1 - np.linspace(0.05e-3, 2.0e-3, 40) / 0.4e-3) - 0.6)}, "m, N"),
    "k_gap": (6000.0, "N/m"),
    "z_gripper_face": (-0.105, "m"),
    "gripper_dims": ({"disc_t": 0.004, "fairing_h": 0.0524, "fairing_r": 0.045, "blower_d": 0.070, "blower_l": 0.040,
                      "duct_l": 0.010, "fairing_wall": 0.0008}, "m"),
    "P_blower": (25.0, "W"),
    "blower_id": ("ref_blower", "-"),
    "Q_blower": (1.5e-3, "m^3/s"),
    "dp_blower": (2500.0, "Pa"),
    "gripper_payload_capacity": (0.12, "kg"),
    "F_required": (2.56, "N"),
    "F_downwash": (0.15, "N"),
    # M6 outputs (used by the M8 tests)
    "a_z_max": (1.1, "m/s^2"),
    "a_xy_max": (1.9, "m/s^2"),
    "I_motor_peak": (6.2, "A"),
    "wind_pos_error": (0.03, "m"),
}


# reference blade (option D): root chord, taper and t/c of the fixture; everything else from M4's equations
REFERENCE_BLADE = {"option": "D", "c_root": 0.060, "taper": 0.5, "tc": 0.5}
REFERENCE_LEG = {"chord": 0.045, "tc": 0.18, "notch_depth": 0.004}


def reference_arm(st: DesignState, ctx=None) -> dict:
    """The blade arm of the fixture, evaluated by M4 (kestrel.m4_structure.evaluate) on the fixture's propulsion
    values, so every field of the M4 record is present and consistent; plus the leg and hub keys that follow
    from it (as M4 run writes them)."""
    import math

    from kestrel.core.context import Context
    from kestrel.m1_mass.layout import layout
    from kestrel.m4_structure import arm_inputs, arm_record, build_options, evaluate, hub_kwargs  # lazy: M4 imports core
    from kestrel.m4_structure.blade import chord

    ctx = ctx or Context.default(plots=False, verbose=False, run_external=False, fast=True)
    a = arm_inputs(st, ctx, layout(st, ctx))
    opt = build_options(ctx)[REFERENCE_BLADE["option"]]
    row = evaluate(opt, REFERENCE_BLADE["c_root"], REFERENCE_BLADE["taper"], REFERENCE_BLADE["tc"], a, ctx,
                   hub_kwargs(ctx))
    rec = arm_record(row, opt, a)
    x_leg = rec["x_leg"]
    z_top = -float(chord(x_leg, rec["L"], rec["c_root"], rec["taper"])) - rec["w_socket"]
    h = row["_h_leg"]
    r_leg = rec["r_root"] + x_leg
    angles = [math.radians(45.0 + 90.0 * i) for i in range(4)]
    leg = dict(REFERENCE_LEG, height=h, z_bottom=z_top - h, z_top=z_top, r=r_leg, x_arm=x_leg,
               xy=[[r_leg * math.cos(t), r_leg * math.sin(t)] for t in angles], clamp_wall=rec["w_socket"])
    hub = {k: v for k, v in row["_hub"].items() if k != "SF"}
    hub.update({"side": rec["hub_side"], "r_root": rec["r_root"], "L_socket": rec["L_socket"]})
    return {"arm": rec, "arm_option": rec["key"], "leg_params": leg, "hub_params": hub, "L_arm": rec["L"],
            "r_arm_root": rec["r_root"], "plate_t": row["t_plate"]}


_ARM_CACHE: dict = {}


def reference_state(ctx=None) -> DesignState:
    """The fixture; the M4 evaluation of the reference blade is done once per process (default context) and
    each call gets its own copy."""
    import copy

    st = DesignState(iteration=0)
    for k, (v, u) in REFERENCE_VALUES.items():
        st.set(k, copy.deepcopy(v), u, "reference_fixture")
    if ctx is not None:
        arm = reference_arm(st, ctx)
    else:
        if "default" not in _ARM_CACHE:
            _ARM_CACHE["default"] = reference_arm(st)
        arm = copy.deepcopy(_ARM_CACHE["default"])
    for k, v in arm.items():
        st.set(k, v, "m, N, kg", "reference_fixture")
    return st
