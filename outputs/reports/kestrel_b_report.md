# KESTREL-B — Design Report

by Afif Cahya Kautsar

Generated 2026-12-08 09:47 by `scripts/run_pipeline.py` (iteration 3). All values SI unless stated. Requirement targets are provisional (PLAN §1).

**Requirements met: 12 of 12.** Design closed: **yes**.

AUW loop: converged after 3 iteration(s) (tolerance 1%).

## Design summary

| Item | Value |
|---|---|
| All-up mass (payload excluded) | 1.767 kg |
| Prop / motor / battery | tm_p13x4_4 / tm_mn3508_kv580 / tattu_4s_5200_35c |
| ESC | hobbywing_xrotor_40a |
| Wheelbase (motor-to-motor) | 517 mm |
| Hover: rpm / throttle / power | 3938 rpm / 0.50 / 141 W |
| Endurance gripper off / on | 25.1 / 18.0 min |
| Thrust / weight (with payload) | 3.29 |
| Figure of merit (BEMT) | 0.723 |
| Hub body frontal area / C_D | 6308 mm² / 1.10 |
| Minimum-power speed / cruise pitch | 7.85 m/s / 9.3 deg |
| Cruise power over the minimum (R7) | 5.2 % |
| Frame: blade arms | option D (Carbon fibre shell, moulded 3K twill/epoxy, quasi-isotropic (blade arms)): NACA 0060 blade, chord 70 -> 28 mm (vertical), wall 0.75 mm, 215 mm from the root clamp, root socket 21 mm (bolt row), 35.9 g blade + 7.8 g socket per arm; SF strength 142.3, buckling 5.4 |
| Frame: hub box girder | 44 mm square (turned to face the arms), 73 mm deep, webs 1.0 mm, root clamp at 44 mm, min SF 20.4 |
| Payload capacity (governing limit) | 0.121 kg, set by gripper (R2) |
| Payload the structure allows (landing gear) | 0.63 kg |
| Tip deflection / f1 / f1 ratio | 0.046 mm / 176 Hz / 1.47 |
| Plates (box flanges) | 1.0 mm CF laminate, top and base |
| Minimum static SF | 2.56 (leg fin (3 g landing)) |
| Gripper | bernoulli, blower sunon_pf97331bx, R_g 48.3 mm, h* 0.73 mm |
| Gripper peak lift / required | 2.63 N / 2.18 N |
| Gripper mass / power | 242 g / 42.0 W |
| Stability margins (roll) | GM 10.6 dB, PM 55 deg, f_c 16.7 Hz |
| Wind 8 m/s position error | 0.032 m |
| Gripper disc / fairing height | 3.0 mm / 45 mm |

## Frame trade: how to build the blade arms

Each option was sized over the geometry grid (root chord, taper, thickness ratio) for the same loads and checks; J is the mission-averaged equivalent mass: arm, socket, pod, hub webs and plates plus hover download and cruise drag converted to mass through the marginal power costs of the M3 trim model.

| Option | Meets all checks | Root chord | Taper | t/c | Wall | Hub box | Arm mass | Download | Cruise drag (4 arms) | J |
|---|---|---|---|---|---|---|---|---|---|---|
| D: moulded CF shell (woven twill/epoxy, quasi-isotropic) | 23 of 47 | 70 mm | 0.40 | 0.60 | 0.75 mm | 44 mm | 35.9 g | 0.032 N | 1.328 N | 380.5 g-eq |
| P: PA-CF printed shell (across-layer strength) | 4 of 47 | 90 mm | 0.70 | 0.60 | 2.00 mm | 56 mm | 109.7 g | 0.052 N | 2.003 N | 787.0 g-eq |

Chosen: D: moulded CF shell (woven twill/epoxy, quasi-isotropic): J = 380.5 g-eq D 380.5, P 787.0; on the grid edge: taper = 0.4 (min), tc = 0.6 (max).
The chosen point lies on the edge of the grid (taper = 0.4 (min), tc = 0.6 (max)); the optimum may lie beyond it.

## Payload capacity: how much the vehicle can lift

Design payload 100 g. Each limit is the payload at which one requirement or one structural check is met exactly; the smallest governs. The frame limit is the strength of the structure; it is only reached if the motors could give that thrust.

| Limit | Payload [kg] | How |
|---|---|---|
| gripper (R2) **(governs)** | 0.121 | bernoulli: F_peak 2.63 N / (SF_g 2 x (g + a_z)) |
| endurance (R4) | 0.434 | t_hover with the blower on = 15 min (M2 operating point, battery tattu_4s_5200_35c) |
| landing gear (3 g landing) | 0.627 | leg fin SF = SF_static at the limit landing load (M4) |
| thrust (R5) | 1.302 | 4 x T_max 15.05 N / (2 g) - m_auw 1.767 kg |
| frame (arms, sockets, hub) | 11.777 | SF 4.41 (root socket tab (bolt bearing)) at k_dyn T_max -> T_max x SF / SF_static 2 per arm |

## Requirements matrix

| ID | Requirement | Value | Target | Status | Computed by |
|---|---|---|---|---|---|
| R1 | All-up mass incl. gripper (payload excluded) | 1.767 kg | <= 2 kg | PASS | m1_mass |
| R2 | Gripper payload capacity (with SF_g on payload x (g + a_z,max)) | 0.121 kg | >= 0.1 kg | PASS | m5_gripper |
| R3 | Hover endurance, gripper off | 25.1 min | >= 25 min | PASS | m2_propulsion |
| R4 | Hover endurance, gripper on (payload held) | 18.0 min | >= 15 min | PASS | m2_propulsion |
| R5 | Thrust-to-weight ratio (with payload) | 3.29  | >= 2 | PASS | m2_propulsion |
| R6 | Hover throttle (gripper off) | 0.497  | 0.4 – 0.55 | PASS | m2_propulsion |
| R7 | Cruise at 10 m/s near minimum power (power at the cruise speed over the minimum) | 0.052  | <= 0.1 | PASS | m3_aero |
| R8 | Arm tip deflection at max thrust (x k_dyn) | 0.046 mm | <= 1 mm | PASS | m4_structure |
| R9 | Arm first natural frequency / max rotor frequency | 1.47  | >= 1.3 | PASS | m4_structure |
| R10 | Static safety factor, all printed and structural parts | 2.56  | >= 2 | PASS | m4_structure |
| R11 | 1 m drop onto leg fins, no structural failure (leg fin is the weak link) | yes  | true | PASS | m4_structure |
| R12 | Hold position in 8 m/s steady wind + turbulence (max horizontal error) | 0.032 m | <= 0.5 m | PASS | m6_dynamics |

## Cross-method checks

| Check | Method A | Method B | Error | Tolerance | Status | Note |
|---|---|---|---|---|---|---|
| Prop disk to hub body (battery, plates) gap in plan | gap = 0.03302 | required = 0.03302 | 0.000 | 0.000 | pass | required: the prop-to-prop tip clearance (tip_clearance_ratio x D) |
| Hover shaft power: momentum (FM seed) vs BEMT | momentum = 121.1 | BEMT = 108.7 | 11.4% | 15% | pass | Phase 2 gate |
| Arm tip deflection: beam model vs CalculiX shell model | FEA = 4.999e-05 | beam = 4.597e-05 | 8.7% | 15% | pass | S4 shell on the mid-surface, root clamped, tip body on a rigid body (mass cluster) |
| Arm first mode: beam model vs CalculiX shell model | FEA = 171 | beam = 175.7 | 2.7% | 15% | pass | S4 shell on the mid-surface, root clamped, tip body on a rigid body (mass cluster) |
| Body drag: build-up vs CFD (OpenFOAM) | CFD = — | build-up = 2.837 | — | 25% | not run | CFD not run (pipeline option --cfd) |
| Structure mass: CAD solids vs sizing estimates (total) | CAD = 0.3425 | M4/M5 = 0.3516 | 2.6% | 5% | pass | CAD/sizing per group: arm_blades 143/144 g, arm_sockets 30/31 g, hub_webs 20/20 g, plates 16/17 g, leg_fins 43/42 g, motor_pods 50/50 g, gripper_structure 40/48 g |
| Worst part group: gripper structure, CAD vs sizing estimate | CAD = 0.03988 | sizing = 0.04839 | 17.6% | 25% | pass | the design uses the CAD mass (M1 after M7) |
| Gripper lift at h*: closed form vs numerical integration | closed form = 1.758 | numeric = 1.758 | 0.0% | 1% | pass |  |
| Hover throttle: 6-DOF simulation vs M2 operating point | M6 = 0.5246 | M2 = 0.4967 | 0.028 | 0.030 | pass |  |
| Hover power: 6-DOF simulation vs M2 | M6 = 134.3 | M2 = 141 | 4.8% | 10% | pass |  |
| Endurance: battery model (Peukert, sag) vs 0.8 C V / P | model = 1509 | formula = 1572 | 4.0% | 15% | pass | different fidelity, informative |

## Sensitivity (one input at a time)

| Input | Case | Output | Value | Change | Requirement met |
|---|---|---|---|---|---|
| All-up mass | -10% | t_hover | 1740 | +15.4% | yes |
| All-up mass | -10% | t_hover_gripper | 1198 | +10.9% | yes |
| All-up mass | -10% | tw_ratio | 3.632 | +10.5% | yes |
| All-up mass | -10% | throttle_hover | 0.4704 | -5.3% | yes |
| All-up mass | -10% | V_min_power | 7.445 | -5.2% | — |
| All-up mass | -10% | cruise_power_excess | 0.08059 | +54.0% | yes |
| Prop efficiency | -10% | t_hover | 1358 | -10.0% | **no** |
| Prop efficiency | -10% | t_hover_gripper | 993.2 | -8.1% | yes |
| Prop efficiency | -10% | tw_ratio | 3.188 | -3.1% | yes |
| Prop efficiency | -10% | throttle_hover | 0.5006 | +0.8% | yes |
| Body drag coefficient | -10% | V_min_power | 8.099 | +3.2% | — |
| Body drag coefficient | -10% | cruise_power_excess | 0.03861 | -26.2% | yes |
| Tube modulus E | -10% | delta_tip | 5.108e-05 | +11.1% | yes |
| Tube modulus E | -10% | f1_ratio | 1.395 | -5.1% | yes |
| Air density | -10% | t_hover | 1421 | -5.8% | **no** |
| Air density | -10% | t_hover_gripper | 1029 | -4.8% | yes |
| Air density | -10% | tw_ratio | 3.028 | -7.9% | yes |
| Air density | -10% | throttle_hover | 0.5234 | +5.4% | yes |
| Air density | -10% | V_min_power | 8.27 | +5.4% | — |
| Air density | -10% | cruise_power_excess | 0.03014 | -42.4% | yes |
| All-up mass | +10% | t_hover | 1328 | -12.0% | **no** |
| All-up mass | +10% | t_hover_gripper | 979.4 | -9.3% | yes |
| All-up mass | +10% | tw_ratio | 3.004 | -8.6% | yes |
| All-up mass | +10% | throttle_hover | 0.5205 | +4.8% | yes |
| All-up mass | +10% | V_min_power | 8.232 | +4.9% | — |
| All-up mass | +10% | cruise_power_excess | 0.03282 | -37.3% | yes |
| Prop efficiency | +10% | t_hover | 1656 | +9.7% | yes |
| Prop efficiency | +10% | t_hover_gripper | 1162 | +7.6% | yes |
| Prop efficiency | +10% | tw_ratio | 3.375 | +2.6% | yes |
| Prop efficiency | +10% | throttle_hover | 0.4936 | -0.6% | yes |
| Body drag coefficient | +10% | V_min_power | 7.627 | -2.8% | — |
| Body drag coefficient | +10% | cruise_power_excess | 0.06718 | +28.4% | yes |
| Tube modulus E | +10% | delta_tip | 4.179e-05 | -9.1% | yes |
| Tube modulus E | +10% | f1_ratio | 1.542 | +4.9% | yes |
| Air density | +10% | t_hover | 1599 | +6.0% | yes |
| Air density | +10% | t_hover_gripper | 1128 | +4.4% | yes |
| Air density | +10% | tw_ratio | 3.535 | +7.5% | yes |
| Air density | +10% | throttle_hover | 0.4723 | -4.9% | yes |
| Air density | +10% | V_min_power | 7.487 | -4.6% | — |
| Air density | +10% | cruise_power_excess | 0.08006 | +53.0% | yes |
| Air density | hot day 35 C | t_hover | 1435 | -4.9% | **no** |
| Air density | hot day 35 C | t_hover_gripper | 1038 | -3.9% | yes |
| Air density | hot day 35 C | tw_ratio | 3.112 | -5.4% | yes |
| Air density | hot day 35 C | throttle_hover | 0.5155 | +3.8% | yes |
| Air density | hot day 35 C | V_min_power | 8.11 | +3.3% | — |
| Air density | hot day 35 C | cruise_power_excess | 0.03733 | -28.7% | yes |

## AUW convergence

| Iteration | m_auw [kg] | change | prop / motor / battery |
|---|---|---|---|
| 1 | 1.7321 | -3.77% | tm_ms1302 / ss_v3508_kv580 / tattu_4s_5200_35c |
| 2 | 1.7667 | +2.00% | tm_p13x4_4 / tm_mn3508_kv580 / tattu_4s_5200_35c |
| 3 | 1.7667 | -0.00% | tm_p13x4_4 / tm_mn3508_kv580 / tattu_4s_5200_35c |

## Mass budget

| Part | Category | Material | Count | Mass each [g] | Total [g] | Source |
|---|---|---|---|---|---|---|
| motor_0 | propulsion | bought | 1 | 103.0 | 103.0 |  |
| prop_0 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_0 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| motor_1 | propulsion | bought | 1 | 103.0 | 103.0 |  |
| prop_1 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_1 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| motor_2 | propulsion | bought | 1 | 103.0 | 103.0 |  |
| prop_2 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_2 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| motor_3 | propulsion | bought | 1 | 103.0 | 103.0 |  |
| prop_3 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_3 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| battery | propulsion | bought | 1 | 436.5 | 436.5 |  |
| avionics | avionics | bought | 1 | 90.3 | 90.3 |  |
| arm_blade_0 | structure | cf_shell | 1 | 35.9 | 35.9 |  |
| arm_blade_1 | structure | cf_shell | 1 | 35.9 | 35.9 |  |
| arm_blade_2 | structure | cf_shell | 1 | 35.9 | 35.9 |  |
| arm_blade_3 | structure | cf_shell | 1 | 35.9 | 35.9 |  |
| arm_socket_0 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| arm_socket_1 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| arm_socket_2 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| arm_socket_3 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| hub_webs | structure | cf_plate | 1 | 19.9 | 19.9 |  |
| plate_base_plate | structure | cf_plate | 1 | 8.2 | 8.2 |  |
| plate_top_plate | structure | cf_plate | 1 | 8.2 | 8.2 |  |
| motor_pod_0 | structure | pa_cf | 1 | 12.6 | 12.6 |  |
| motor_pod_1 | structure | pa_cf | 1 | 12.6 | 12.6 |  |
| motor_pod_2 | structure | pa_cf | 1 | 12.6 | 12.6 |  |
| motor_pod_3 | structure | pa_cf | 1 | 12.6 | 12.6 |  |
| leg_fin_0 | structure | petg | 1 | 10.6 | 10.6 |  |
| leg_fin_1 | structure | petg | 1 | 10.6 | 10.6 |  |
| leg_fin_2 | structure | petg | 1 | 10.6 | 10.6 |  |
| leg_fin_3 | structure | petg | 1 | 10.6 | 10.6 |  |
| gripper | gripper | mixed | 1 | 233.9 | 233.9 |  |
| margin (wiring, fasteners, glue) | margin | - | 1 | 160.6 | 160.6 |  |

## Electronics (M9)

| Check | Value | Limit | Status | Note |
|---|---|---|---|---|
| ESC branch current vs ESC rating | 13.43 A | <= 40 A | PASS |  |
| BEC design current vs LMR33630 rating | 1.8 A | <= 3 A | PASS |  |
| BEC inductor peak current vs Isat (unverified) | 3.439 A | <= 4 A | PASS |  |
| BEC feedback: output voltage error | 0.004 - | <= 0.02 - | PASS |  |
| BEC input voltage vs LMR33630 VIN max | 16.8 V | <= 36 V | PASS |  |
| Battery shunt loss at max battery current vs rating | 1.801 W | <= 3 W | PASS |  |
| Battery sense at max battery current vs ADC range | 1.5 V | <= 2.805 V | PASS |  |
| Gripper sense at max gripper current vs ADC range | 1.591 V | <= 2.805 V | PASS |  |
| Battery divider at full charge vs ADC range | 2.545 V | <= 2.805 V | PASS |  |
| Pack voltage vs INA240 common mode (unverified) | 16.8 V | <= 80 V | PASS |  |
| Gripper P-FET junction temperature | 87.96 C | <= 105 C | PASS |  |
| Gripper P-FET |Vgs| at the cut-off voltage | 10.82 V | >= 10 V | PASS |  |
| Gripper P-FET |Vgs| at full charge | 13.77 V | <= 15 V | PASS |  |
| Gripper current vs P-FET rating | 3.182 A | <= 5.3 A | PASS |  |
| TVS stand-off vs full-charge pack voltage | 20 V | >= 16.8 V | PASS |  |
| Gripper fuse voltage rating (unverified) | 32 V | >= 16.8 V | PASS |  |
| FC 3.3 V regulator junction temperature | 85.1 C | <= 105 C | PASS | tlv75533pdrv chosen of 2 candidates |
| FC OR-diode current vs rating | 0.35 A | <= 1 A | PASS |  |
| Crystal effective load capacitance error | 0.05 - | <= 0.1 - | PASS |  |
| FC (30.5 mm stack) fits the hub box (between the webs) | 35.9 mm | <= 39.4 mm | PASS | board edges face the arms, turned with the box (45 deg to the body axes) |
| PDB outline fits the hub box | 35.9 mm | <= 39.4 mm | PASS | greedy placement of the KiCad footprints |
| PDB: parts that did not fit | 0 - | <= 0 - | PASS | all placed |
| FC outline fits the hub box | 35.9 mm | <= 39.4 mm | PASS | greedy placement of the KiCad footprints |
| FC: parts that did not fit | 0 - | <= 0 - | PASS | all placed |
| Battery trunk width (full current in one 2 oz pour, IPC-2221) vs PDB width | 28.14 mm | <= 34.9 mm | PASS | the top pour must stay this wide across the battery-input section |
| ESC branch width (full current, one layer) vs ESC wire-pad length | 3.569 mm | <= 6 mm | PASS | SolderWirePad_1x01_SMD_3x6mm |
| Stack spacer OD vs mounting-hole keep-out (courtyard) diameter | 5 mm | <= 6.9 mm | PASS | MountingHole_3.2mm_M3 |
| Board stack fits between the plates (slack after the minimum gaps) | 51.25 mm | >= 0 mm | PASS | 2 boards, spacers 19.4 / 27.6 / 22.4 mm |
| Custom boards vs the bought FC + power module they replace (|dm|) | 0.008493 kg | <= 0.01 kg | PASS | boards 18.5 g vs catalog 27.0 g |

- Power / gripper board: 35.9 mm square, 58 parts, 8.8 g (laminate 3.8 g, copper 1.0 g, parts 4.0 g)
- Flight controller: 35.9 mm square, 67 parts, 9.7 g (laminate 3.8 g, copper 1.0 g, parts 4.9 g)
- PX4 parameters: BAT1_V_DIV = 6.6, BAT1_A_PER_V = 40, BAT1_N_CELLS = 4, SENS_BOARD_ROT = 1
- KiCad kestrel_pdb: ERC 0 errors / 0 warnings, DRC 0 errors / 23 warnings, schematic parity clean, 0 connections still to route
  - DRC: silk_over_copper: 22x Silkscreen clipped by solder mask; silk_overlap: 1x Silkscreen overlap
- KiCad kestrel_fc: ERC 0 errors / 0 warnings, DRC 0 errors / 0 warnings, schematic parity clean, 0 connections still to route
  - ERC exclusion (reviewed, in the .kicad_pro): pin_to_pin Symbol U2 Pin 10 [SDO2, Output, Line] / Symbol U2 Pin 15 [SDO1, Output, Line]: BMI088 SDO2 (gyro) and SDO1 (accel) share IMU_MISO: output pins in the KiCad symbol, but each is high-impedance while its own chip select is high (SPI mode), so only one drives the line

## External tools

- FEA (CalculiX): ran
- CFD (OpenFOAM): not run — case files only
- CAD (FreeCAD): macro written; run it in FreeCAD to build the solids
- PCB (KiCad): built by scripts/build_pcb.py (pdb, fc)

## Figures

![Mass budget by part](..\plots\m1_mass\mass_budget.png)

*Mass budget by part*

![Propulsion search: endurance vs all-up mass, Pareto front](..\plots\m2_propulsion\pareto.png)

*Propulsion search: endurance vs all-up mass, Pareto front*

![Rotor thrust and power vs rpm (BEMT)](..\plots\m2_propulsion\thrust_power_vs_rpm.png)

*Rotor thrust and power vs rpm (BEMT)*

![Motor efficiency map with hover and full-throttle points](..\plots\m2_propulsion\motor_map.png)

*Motor efficiency map with hover and full-throttle points*

![Induced velocity along the blade (hover)](..\plots\m2_propulsion\induced_velocity.png)

*Induced velocity along the blade (hover)*

![Blade arm download in the rotor slipstream, segment by segment](..\plots\m3_aero\arm_download.png)

*Blade arm download in the rotor slipstream, segment by segment*

![Electrical power vs forward speed](..\plots\m3_aero\power_vs_speed.png)

*Electrical power vs forward speed*

![Drag breakdown at cruise](..\plots\m3_aero\drag_breakdown.png)

*Drag breakdown at cruise*

![Frame trade: moulded CF vs printed blade arm over the geometry grid](..\plots\m4_structure\arm_trade.png)

*Frame trade: moulded CF vs printed blade arm over the geometry grid*

![The chosen blade arm: chord, wall stress and deflection along the span](..\plots\m4_structure\arm_blade.png)

*The chosen blade arm: chord, wall stress and deflection along the span*

![Campbell diagram of the blade arm](..\plots\m4_structure\campbell.png)

*Campbell diagram of the blade arm*

![Static safety factors](..\plots\m4_structure\safety_factors.png)

*Static safety factors*

![Gripper lift vs gap](..\plots\m5_gripper\lift_vs_gap.png)

*Gripper lift vs gap*

![Pressure distribution in the gap](..\plots\m5_gripper\gap_pressure.png)

*Pressure distribution in the gap*

![Blower operating point](..\plots\m5_gripper\blower_operating_point.png)

*Blower operating point*

![Bernoulli vs vortex gripper (PLAN 5f)](..\plots\m5_gripper\bernoulli_vs_vortex.png)

*Bernoulli vs vortex gripper (PLAN 5f)*

![Flight dynamics: controller comparison](..\plots\m6_dynamics\controller_comparison.png)

*Flight dynamics: controller comparison*

![Flight dynamics: mission 3d](..\plots\m6_dynamics\mission_3d.png)

*Flight dynamics: mission 3d*

![Flight dynamics: mission timeline](..\plots\m6_dynamics\mission_timeline.png)

*Flight dynamics: mission timeline*

![Flight dynamics: pickup transient](..\plots\m6_dynamics\pickup_transient.png)

*Flight dynamics: pickup transient*

![Flight dynamics: rate loop bode](..\plots\m6_dynamics\rate_loop_bode.png)

*Flight dynamics: rate loop bode*

![Flight dynamics: wind hold](..\plots\m6_dynamics\wind_hold.png)

*Flight dynamics: wind hold*

![CAD: assembly three view](..\plots\m7_cad\assembly_three_view.png)

*CAD: assembly three view*

![CAD: render arm](..\plots\m7_cad\render_arm.png)

*CAD: render arm*

![CAD: render below](..\plots\m7_cad\render_below.png)

*CAD: render below*

![CAD: render iso](..\plots\m7_cad\render_iso.png)

*CAD: render iso*

![CAD: render xray](..\plots\m7_cad\render_xray.png)

*CAD: render xray*

![Battery current budget](..\plots\m9_electronics\current_budget.png)

*Battery current budget*

![Payload capacity: every limit, the smallest governs](..\plots\m8_verify\payload_capacity.png)

*Payload capacity: every limit, the smallest governs*

![IPC-2221 conductor widths on the PDB](..\plots\m9_electronics\conductor_width.png)

*IPC-2221 conductor widths on the PDB*

![5 V buck converter design](..\plots\m9_electronics\bec_design.png)

*5 V buck converter design*

![Current-sense transfer](..\plots\m9_electronics\sense_transfer.png)

*Current-sense transfer*

![M9 electrical design checks](..\plots\m9_electronics\electrical_checks.png)

*M9 electrical design checks*

![Board placement (courtyards, top and bottom)](..\plots\m9_electronics\placement.png)

*Board placement (courtyards, top and bottom)*

![Power / gripper board, KiCad 3D render (top)](..\plots\m9_electronics\pdb_render_top.png)

*Power / gripper board, KiCad 3D render (top)*

![Flight controller, KiCad 3D render (top)](..\plots\m9_electronics\fc_render_top.png)

*Flight controller, KiCad 3D render (top)*

![Flight controller, KiCad 3D render (bottom)](..\plots\m9_electronics\fc_render_bottom.png)

*Flight controller, KiCad 3D render (bottom)*

![Requirement margins](..\plots\m8_verify\requirement_margins.png)

*Requirement margins*

![Sensitivity study](..\plots\m8_verify\sensitivity_tornado.png)

*Sensitivity study*

![AUW convergence](..\plots\m8_verify\convergence.png)

*AUW convergence*

