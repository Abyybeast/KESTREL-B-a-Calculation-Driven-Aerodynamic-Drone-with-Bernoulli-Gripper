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
    # M3
    "canopy_params": ({"shape": "lens_dome", "R": 0.090, "c": 0.065, "L": 0.180, "W": 0.180, "H": 0.130,
                        "t_shell": 1.2e-3, "x_center": 0.0, "z_center": 0.012}, "m"),
    "r_canopy_arm": (0.060, "m"),
    "marginal_power": ({"dPh_dm": 100.0, "dPc_dm": 70.0, "dPc_dD": 12.0, "V_cruise": 10.0}, "W/kg, W/N"),
    "arm_download": (0.12, "N"),
    "thrust_loss_arm": (0.028, "-"),
    "CdA_x": (0.0060, "m^2"),
    "CdA_y": (0.0085, "m^2"),
    "CdA_z": (0.0300, "m^2"),
    "k_H": (0.035, "N s/m"),
    "V_min_power": (9.5, "m/s"),
    "V_best_range": (13.0, "m/s"),
    "theta_cruise": (0.10, "rad"),
    # M4
    "truss_option": ("C", "-"),
    "L_arm": (0.229, "m"),
    "r_arm_root": (0.031, "m"),
    "plate_t": (0.001, "m"),
    # box side: b_root 45 mm + 2 x 4 mm nodes = 53 mm (> 35.9 mm boards + 2 x 2 mm + 1 mm web);
    # root nodes at 26.5 + 0.5 + 4 = 31 mm
    "hub_params": ({"side": 0.053, "h_box": 0.051, "h_web": 0.050, "t_web": 0.001, "t_lug": 0.003,
                     "m_webs": 0.017, "r_root": 0.031, "board_bay": 0.0399, "root_gap": 0.0}, "m"),
    "rib_params": ({"spacing": 0.087, "n_ribs": 1, "depth": 0.004, "t_rib": 0.0016,
                    "rings": [[0.0, 0.0888, 0.0848]]}, "m"),
    "leg_params": ({"chord": 0.045, "tc": 0.15, "height": 0.110, "notch_depth": 0.004, "z_bottom": -0.125,
                     "xy": [[0.07, 0.07], [-0.07, 0.07], [-0.07, -0.07], [0.07, -0.07]], "station": 1,
                     "z_top": -0.039, "r": 0.10}, "m"),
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
    "gripper_dims": ({"disc_t": 0.004, "fairing_h": 0.050, "blower_d": 0.070, "blower_l": 0.040}, "m"),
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


def reference_truss() -> dict:
    """A sized rod truss (option C type) for the fixture: L = 0.229 m, 4 bays, 40 -> 24 mm deep, root at 31 mm.
    Built and sized here so every field of the M4 record is present and consistent."""
    from kestrel.m1_mass.layout import plate_outline
    from kestrel.m4_structure import truss as tr  # lazy: the M4 package imports kestrel.core

    T = tr.tri_chord(0.229, 4, 0.040, 0.024, 0.045, 0.019)
    mat = tr.Material("reference CF rod", 28e9, 1500.0, 400e6, 240e6)
    opt = tr.Option("C: reference rods", mat, [tr.rod(d) for d in (0.0015, 0.002, 0.003, 0.004, 0.005, 0.006)],
                    tr.JointRule("socket", tau_adh=5e6, sigma_node=37.5e6, rho_node=1180.0, wall_min=0.0012))
    cases = [tr.LoadCase("thrust +Q", tr.thrust_loads(T, 32.0, 0.51)), tr.LoadCase("R8", tr.thrust_loads(T, 32.0, 0.0))]
    d = tr.size(T, opt, cases, "R8", T.tip[:2], 0.12, 0.002, 160.0, None, 2.0)
    rec = tr.to_record(d, opt)
    rec.update({"key": "C", "r_root": 0.031, "hub_side": 0.053, "node_r": 0.004, "download": 0.12,
                "download_members": [0.12 / len(T.members)] * len(T.members), "leg_station": 1,
                "plate": plate_outline(0.053, 0.001, 0.031, 0.006)})
    return rec


def reference_state() -> DesignState:
    st = DesignState(iteration=0)
    for k, (v, u) in REFERENCE_VALUES.items():
        st.set(k, v, u, "reference_fixture")
    st.set("truss", reference_truss(), "m, N, kg", "reference_fixture")
    return st
