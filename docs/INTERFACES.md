# Module interfaces — `outputs/design_state.json` keys

Every module is a package `kestrel/mN_*/` exposing

```python
def run(state: DesignState, ctx: Context) -> dict   # returns a short summary dict
```

It reads the keys below from `state`, writes its own keys with `state.set(key, value, unit, source)`,
and saves plots to `outputs/plots/<module>/`. SI units everywhere (mm only inside M7 output files and the KiCad files of `scripts/build_pcb.py`).

## Frames and conventions

- Body frame: **x forward, y left, z up**. Origin `O` = frame centre on the top-chord plane of the truss arms (z = 0 at the top chords; the arms point along ±45° and ±135°).
- Quad X: arms at 45°, 135°, 225°, 315° from +x. Motor `i` at `(L/2)·(cos ψ_i, sin ψ_i, 0)` + `z_rotor` for the prop plane,
  with `L = L_wheelbase` (motor-to-motor diagonal). Spin seen from above: 135° (rear-left) and 315° (front-right) CW,
  45° (front-left) and 225° (rear-right) CCW (y points left, so +45° is front-left).
- Gravity along −z (world frame z up, ENU-like: x north, y west, z up). Thrust along +z_body.

## Keys

| Key | Unit | Written by | Meaning |
|---|---|---|---|
| `m_auw` | kg | m1_mass | all-up mass incl. gripper, payload excluded |
| `m_payload` | kg | m1_mass | payload mass (from requirements) |
| `r_cg`, `r_cg_payload` | m | m1_mass | CG without / with payload, body frame [x, y, z] |
| `z_rotor` | m | m1_mass | prop plane height above O (layout); used by M3 CFD and M7 |
| `I_tensor`, `I_tensor_payload` | kg m² | m1_mass | 3×3 inertia about the CG |
| `dz_cg_payload` | m | m1_mass | CG shift when the payload is gripped |
| `mass_table` | — | m1_mass | list of {part, category, material, mass, x, y, z, count} |
| `prop_id`, `motor_id`, `battery_id` | — | m2_propulsion | selected catalog ids |
| `prop_D`, `prop_pitch` | m | m2_propulsion | |
| `L_wheelbase` | m | m2_propulsion, m3_aero, m4_structure | motor-to-motor diagonal (M3 widens it when the canopy does not fit; M4 sets the one its wheelbase trade chose) |
| `L_wheelbase_prop` | m | m2_propulsion | tip-clearance minimum for the chosen prop; M3 restarts its search here |
| `L_wheelbase_canopy` | m | m3_aero | minimum wheelbase at which a lens dome holding the contents clears the prop disks; M4's wheelbase trade starts here |
| `L_wheelbase_frame`, `wheelbase_trade` | m, – | m4_structure | wheelbase with the lowest frame J (chosen truss + hub + dome), and its rows (L_wb, J, ok, mass_arm, download, D_cruise, m_canopy, D_canopy, canopy_W, canopy_H); M2 and M3 use it in the next pass |
| `k_T` | N/(rad/s)² | m2_propulsion | T = k_T ω² (static, hover) |
| `k_Q` | N m/(rad/s)² | m2_propulsion | Q = k_Q ω² |
| `omega_hover`, `omega_max` | rad/s | m2_propulsion | per rotor; `rpm_hover`, `rpm_max` in rpm |
| `T_hover`, `T_max`, `Q_max` | N, N m | m2_propulsion | per rotor (T_hover with payload in `T_hover_payload`) |
| `tau_motor` | s | m2_propulsion | first-order motor+prop speed time constant |
| `motor_kv`, `motor_rm`, `motor_i0` | rpm/V, Ω, A | m2_propulsion | equivalent circuit |
| `motor_outer_d`, `motor_height`, `motor_mass`, `motor_bolt_circle` | m, kg | m2_propulsion | |
| `battery_v_nom`, `battery_capacity`, `battery_r_pack`, `battery_dims` | V, Ah, Ω, m [L,W,H] | m2_propulsion | |
| `P_hover`, `t_hover`, `t_hover_gripper`, `throttle_hover`, `tw_ratio` | W, s, s, –, – | m2_propulsion | |
| `induced_velocity_profile` | {r: m, v_i: m/s} | m2_propulsion | hover, at the disk |
| `FM_bemt` | – | m2_propulsion | figure of merit from BEMT |
| `z_rotor` | m | m2_propulsion | prop plane height above O |
| `canopy_params` | dict, m | m3_aero | lens dome {shape "lens_dome", R (plan radius), c (half-height), L = W = 2R, H = 2c, t_shell, x_center 0, z_center (equator)} |
| `r_canopy_arm` | m | m3_aero | lens-dome wall radius at the top-chord plane (all arms); truss members inboard of it are shielded in forward flight |
| `arm_download`, `thrust_loss_arm`, `arm_download_members` | N, –, [N] | m3_aero | download of one truss arm in its rotor's slipstream (member by member, `truss_aero.py`), fraction of hover thrust, per member in `truss.members` order |
| `marginal_power` | {dPh_dm W/kg, dPc_dm W/kg, dPc_dD W/N, V_cruise} | m3_aero | finite differences of the trim model; M4 weighs mass, download and drag with them |
| `CdA_x`, `CdA_y`, `CdA_z` | m² | m3_aero | body drag areas for M6 (whole vehicle, rotors excluded) |
| `k_H` | N s/m | m3_aero | rotor H-force per rotor ≈ k_H · V_edgewise |
| `V_min_power`, `V_best_range`, `theta_cruise` | m/s, m/s, rad | m3_aero | |
| `P_forward_V`, `D_total_V` | {V, P_elec, P_shaft, theta}, {V, D_body, H_rotors} | m3_aero | trimmed forward-flight sweep |
| `cfd_cases`, `cfd_report` | dict | m3_aero | OpenFOAM case paths; {ran, D_cfd, D_model, V, …} when `--cfd` ran |
| `truss` | dict, m, N, kg | m4_structure | chosen truss arm in the arm frame (x along the arm from the root nodes, z up, top chords at z = 0): option, key, material, joint, n_bays, L, h_root, h_tip, b_root, b_tip, stations, nodes, members, group, sections [{kind rod/strip/airfoil, deep, thin, A, I_min, label}], N_t, N_c, sf_member, slenderness, node_mass, joint_detail, freqs, delta_tip, forces; where it sits: r_root, hub_side, node_r, plate {half_side, r_clip, area}, leg_station, download, download_members |
| `truss_option`, `truss_trade` | –, dict | m4_structure | A (CF plate strips + gussets), B (printed PA-CF, NACA members) or C (CF rods + printed socket nodes); note = the reason. Trade rows (geometry, masses, download, drag, J), best per option, grid_edge, n_evaluated |
| `m_arm_trusses`, `m_hub_webs`, `m_plates`, `m_canopy_ribs`, `m_motor_pods`, `m_leg_fins` | kg | m4_structure | part-group masses (M1 uses them until M7 gives CAD masses) |
| `L_arm`, `r_arm_root` | m | m4_structure | arm length from the root nodes to the motor axis; root-node radius (hub side/2 + t_web/2 + node half-size) |
| `plate_t`, `laminate` | m, Pa | m4_structure | top and base plate (box flanges) thickness; laminate moduli |
| `hub_params` | dict, m, N | m4_structure | box girder: side (web centrelines; each web faces one arm), h_box, h_web, t_web, t_lug, F_flange, shear_flow_torsion, m_webs, SF_min, ok, r_root, board_bay, root_gap |
| `rib_params` | dict, m, Pa | m4_structure | lens-dome latitude ring ribs: spacing (along the meridian), governs, n_ribs, depth, t_rib, R_max, sigma_skin, w_skin, SF_skin, rings [[z above the equator, r_out, r_in]], m_ribs, q |
| `leg_params` | dict, m | m4_structure | {chord, tc, height, notch_depth, z_top, z_bottom, r, station, xy: [[x,y]×4]}: leg fin under the bottom-chord node `station` |
| `fea_report` | dict | m4_structure | CalculiX: {ran, truss: {delta_tip, f1, freqs} (pin-jointed T3D2), frame: {…} (rigid-jointed B31), delta_ratio, f1_ratio, files} or {ran: False, reason} |
| `delta_tip`, `SF_min`, `f1_arm`, `f_arm_modes`, `f1_ratio`, `F_impact`, `drop_ok` | m, –, Hz, Hz, –, N, bool | m4_structure | truss (direct stiffness, unit-load deflection, lumped-mass modes); `SF_items` per check |
| `gripper_type` | – | m5_gripper | `bernoulli` or `vortex` |
| `R_g`, `r_0`, `h_star` | m | m5_gripper | disc radius, inlet radius, operating gap |
| `F_lift_curve` | {h: m, F: N} | m5_gripper | lift vs gap at the blower operating point |
| `k_gap` | N/m | m5_gripper | dF/dh at h* |
| `z_gripper_face` | m | m5_gripper | z of the disc face (negative, below O) |
| `gripper_dims` | dict, m | m5_gripper | {disc_t, fairing_h, blower_d, blower_l} |
| `P_blower`, `blower_id`, `Q_blower`, `dp_blower` | W, –, m³/s, Pa | m5_gripper | |
| `gripper_payload_capacity`, `F_required`, `F_downwash` | kg, N, N | m5_gripper | |
| `F_peak`, `gripper_compare`, `mach_r0` | N, dict, – | m5_gripper | peak lift; Bernoulli vs vortex lift/W (PLAN 5f); inlet Mach number |
| `m_gripper`, `blower_mass` | kg | m5_gripper | gripper total estimate; bought part only (drive + duct + wiring). After M7, M1 uses `cad_parts.gripper_structure` + `blower_mass` |
| `pid_gains`, `margins` | dict | m6_dynamics | gains per loop; {GM_dB, PM_deg, f_c_hz} |
| `a_z_max`, `a_xy_max` | m/s² | m6_dynamics | peak accelerations (feed back to M5) |
| `I_motor_peak` | A | m6_dynamics | feed back to M2 (ESC, battery C) |
| `wind_pos_error` | m | m6_dynamics | R12 |
| `scenario_results` | list | m6_dynamics | {name, metric, value, criterion, pass} |
| `cad_parts` | dict | m7_cad | M1 groups {canopy, canopy_ribs, arm_trusses, hub_webs, plates, motor_pods, leg_fins, gripper_structure}: {volume, mass, cg, members}; per part in `cad_parts_detail` |
| `freecad_ran`, `cad_notes`, `m_cad_structure` | –, list, kg | m7_cad | FreeCAD build status, geometry notes, mass of the CAD solids |
| `m_cad` | kg | m7_cad | sum of CAD solids + bought parts |
| `cad_files` | dict | m7_cad | paths of macro, STL, STEP |
| `pcb_stack` | mm | m7_cad | KiCad boards in the FreeCAD assembly (only once `scripts/build_pcb.py` has written the STEP models): per board {t, h_bot, h_top, z_bottom_face, z_min, z_max}, gap, slack, fits, spacer_lengths, yaw_deg; M9 turns `slack` into a check |
| `pcb_params` | dict, SI | m9_electronics | {power, fc, boards}: every value printed on the PDB / FC (dividers, shunt + INA240 gain, buck L/C, gate resistors, fuse, crystal caps, I2C pull-ups, trace widths, board sides, fab rules); also `outputs/pcb/pcb_params.json`, the input of `scripts/build_pcb.py` |
| `pcb_mass` | kg | m9_electronics | per board {laminate, copper, parts, total, side, side_estimate, courtyard_area, n_parts, n_unplaced} |
| `m_pcb` | kg | m9_electronics | PDB + FC; M1 still books the bought FC + power module from the catalog |
| `electronics_checks` | list | m9_electronics | {name, value, limit, comparator, unit, pass, note}; all must pass for `design_closed` |
| `px4_params` | dict | m9_electronics | PX4 parameter file values: BAT1_* (cells, voltage divider, A per V) and SENS_BOARD_ROT (FC turned with the stack, board arrow = top edge) |
| `requirements_matrix` | list | m8_verify | R1–R12 rows {id, value, target, pass, margin, source} |
| `cross_checks` | list | m8_verify | {check, a, b, value_a, value_b, error, tolerance, status} |
| `sensitivity` | dict | m8_verify | {baseline, rows: [{parameter, level, output, value, change, requirement_met}]} |
| `requirements_passed`, `design_closed`, `report_files` | –, bool, dict | m8_verify | `design_closed` also needs every `electronics_checks` row to pass |

A standalone test value for every key lives in `kestrel/core/reference_state.py`, so each module can be
tested without running the modules before it.
