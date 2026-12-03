# KESTREL-B — Design Report

Generated 2026-12-03 06:05 by `scripts/run_pipeline.py` (iteration 3). All values SI unless stated. Requirement targets are provisional (PLAN §1).

**Requirements met: 12 of 12.** Design closed: **no**.

AUW loop: converged after 3 iteration(s) (tolerance 1%).

## Design summary

| Item | Value |
|---|---|
| All-up mass (payload excluded) | 1.684 kg |
| Prop / motor / battery | tm_p13x4_4 / ss_v3508_kv580 / tattu_4s_5200_35c |
| ESC | hobbywing_xrotor_40a |
| Wheelbase (motor-to-motor) | 524 mm |
| Hover: rpm / throttle / power | 3849 rpm / 0.49 / 140 W |
| Endurance gripper off / on | 25.3 / 18.9 min |
| Thrust / weight (with payload) | 3.35 |
| Figure of merit (BEMT) | 0.719 |
| Canopy L × W × H | 263 × 111 × 131 mm |
| Arm fairing | none (round tube is lighter overall) |
| Minimum-power speed / cruise pitch | 9.14 m/s / 6.0 deg |
| Arm tube (CF) | ec_wf_25x23, free length 195 mm |
| Tip deflection / f1 / f1 ratio | 0.142 mm / 169 Hz / 1.43 |
| Base plate | 1.0 mm CF laminate |
| Minimum static SF | 2.66 (leg fin (3 g landing)) |
| Gripper | vortex, blower vortex_impeller, R_g 48.3 mm, h* 0.30 mm |
| Gripper peak lift / required | 5.00 N / 2.18 N |
| Gripper mass / power | 79 g / 33.8 W |
| Stability margins (roll) | GM 10.6 dB, PM 55 deg, f_c 16.6 Hz |
| Wind 8 m/s position error | 0.022 m |
| Gripper disc / fairing height | 3.0 mm / 35 mm |

## Requirements matrix

| ID | Requirement | Value | Target | Status | Computed by |
|---|---|---|---|---|---|
| R1 | All-up mass incl. gripper (payload excluded) | 1.684 kg | <= 2 kg | PASS | m1_mass |
| R2 | Gripper payload capacity (with SF_g on payload x (g + a_z,max)) | 0.229 kg | >= 0.1 kg | PASS | m5_gripper |
| R3 | Hover endurance, gripper off | 25.3 min | >= 25 min | PASS | m2_propulsion |
| R4 | Hover endurance, gripper on (payload held) | 18.9 min | >= 15 min | PASS | m2_propulsion |
| R5 | Thrust-to-weight ratio (with payload) | 3.35  | >= 2  | PASS | m2_propulsion |
| R6 | Hover throttle (gripper off) | 0.491  | 0.4 – 0.55 | PASS | m2_propulsion |
| R7 | Minimum-power speed at the 10 m/s cruise speed | 9.14 m/s | 10 ± 2 m/s | PASS | m3_aero |
| R8 | Arm tip deflection at max thrust (x k_dyn) | 0.142 mm | <= 1 mm | PASS | m4_structure |
| R9 | Arm first natural frequency / max rotor frequency | 1.43  | >= 1.3  | PASS | m4_structure |
| R10 | Static safety factor, all printed and structural parts | 2.66  | >= 2  | PASS | m4_structure |
| R11 | 1 m drop onto leg fins, no structural failure (leg fin is the weak link) | yes  | true | PASS | m4_structure |
| R12 | Hold position in 8 m/s steady wind + turbulence (max horizontal error) | 0.022 m | <= 0.5 m | PASS | m6_dynamics |

## Cross-method checks

| Check | Method A | Method B | Error | Tolerance | Status | Note |
|---|---|---|---|---|---|---|
| Hover shaft power: momentum (FM seed) vs BEMT | momentum = 112.7 | BEMT = 101.6 | 11.0% | 15% | pass | Phase 2 gate |
| Arm tip deflection: beam vs FEA (CalculiX) | FEA = 0.0001473 | beam = 0.0001423 | 3.5% | 15% | pass |  |
| Arm first mode: Rayleigh vs FEA (CalculiX) | FEA = 174.4 | Rayleigh = 168.6 | 3.4% | 15% | pass |  |
| Body drag at 10 m/s: build-up vs CFD (OpenFOAM) | CFD = 1.034 | build-up = 1.195 | 13.4% | 25% | pass | rotors not modelled; coarse mesh, mesh independence (< 3 %) not verified; residuals did not reach the target; C_D scatter 2.0% |
| Arm download in the rotor slipstream: strip model vs CFD case 2 | CFD = 0.1067 | strip model = 0.07858 | 35.7% | 25% | fail | 2-D section, steady RANS averaged over the last writes; coarse mesh, mesh independence (< 3 %) not verified; residuals did not reach the target; C_D scatter 2.7% |
| Structure mass: CAD solids vs sizing estimates (total) | CAD = 0.4507 | M3/M4/M5 = 0.4343 | 3.8% | 5% | pass | CAD/sizing per group: canopy 66/73 g, arm_tubes 122/118 g, plates 45/43 g, leg_fins 12/12 g, arm_clamps 141/59 g, motor_pods 30/84 g, gripper_structure 34/44 g |
| Worst part group: arm clamps, CAD vs sizing estimate | CAD = 0.1415 | sizing = 0.05862 | 141.3% | 25% | fail | the design uses the CAD mass (M1 after M7) |
| Hover throttle: 6-DOF simulation vs M2 operating point | M6 = 0.5176 | M2 = 0.4909 | 0.027 | 0.030 | pass |  |
| Hover power: 6-DOF simulation vs M2 | M6 = 133.5 | M2 = 140.2 | 4.8% | 10% | pass |  |
| Endurance: battery model (Peukert, sag) vs 0.8 C V / P | model = 1517 | formula = 1581 | 4.0% | 15% | pass | different fidelity, informative |

## Sensitivity (one input at a time)

| Input | Case | Output | Value | Change | Requirement met |
|---|---|---|---|---|---|
| All-up mass | -10% | t_hover | 1742 | +14.8% | yes |
| All-up mass | -10% | t_hover_gripper | 1261 | +11.2% | yes |
| All-up mass | -10% | tw_ratio | 3.695 | +10.4% | yes |
| All-up mass | -10% | throttle_hover | 0.465 | -5.3% | yes |
| All-up mass | -10% | V_min_power | 8.662 | -5.2% | yes |
| Prop efficiency | -10% | t_hover | 1372 | -9.6% | **no** |
| Prop efficiency | -10% | t_hover_gripper | 1042 | -8.1% | yes |
| Prop efficiency | -10% | tw_ratio | 3.241 | -3.1% | yes |
| Prop efficiency | -10% | throttle_hover | 0.4951 | +0.8% | yes |
| Body drag C_D | -10% | V_min_power | 9.394 | +2.8% | yes |
| Tube modulus E | -10% | delta_tip | 0.0001581 | +11.1% | yes |
| Tube modulus E | -10% | f1_ratio | 1.357 | -5.1% | yes |
| Air density | -10% | t_hover | 1428 | -5.9% | **no** |
| Air density | -10% | t_hover_gripper | 1079 | -4.8% | yes |
| Air density | -10% | tw_ratio | 3.086 | -7.8% | yes |
| Air density | -10% | throttle_hover | 0.5175 | +5.4% | yes |
| Air density | -10% | V_min_power | 9.621 | +5.3% | yes |
| All-up mass | +10% | t_hover | 1339 | -11.7% | **no** |
| All-up mass | +10% | t_hover_gripper | 1028 | -9.3% | yes |
| All-up mass | +10% | tw_ratio | 3.058 | -8.6% | yes |
| All-up mass | +10% | throttle_hover | 0.5149 | +4.9% | yes |
| All-up mass | +10% | V_min_power | 9.586 | +4.9% | yes |
| Prop efficiency | +10% | t_hover | 1659 | +9.3% | yes |
| Prop efficiency | +10% | t_hover_gripper | 1220 | +7.6% | yes |
| Prop efficiency | +10% | tw_ratio | 3.44 | +2.8% | yes |
| Prop efficiency | +10% | throttle_hover | 0.4876 | -0.7% | yes |
| Body drag C_D | +10% | V_min_power | 8.905 | -2.5% | yes |
| Tube modulus E | +10% | delta_tip | 0.0001294 | -9.1% | yes |
| Tube modulus E | +10% | f1_ratio | 1.5 | +4.9% | yes |
| Air density | +10% | t_hover | 1606 | +5.9% | yes |
| Air density | +10% | t_hover_gripper | 1188 | +4.7% | yes |
| Air density | +10% | tw_ratio | 3.595 | +7.4% | yes |
| Air density | +10% | throttle_hover | 0.4671 | -4.9% | yes |
| Air density | +10% | V_min_power | 8.717 | -4.6% | yes |
| Air density | hot day 35 C | t_hover | 1443 | -4.9% | **no** |
| Air density | hot day 35 C | t_hover_gripper | 1089 | -4.0% | yes |
| Air density | hot day 35 C | tw_ratio | 3.17 | -5.3% | yes |
| Air density | hot day 35 C | throttle_hover | 0.5099 | +3.9% | yes |
| Air density | hot day 35 C | V_min_power | 9.432 | +3.2% | yes |

## AUW convergence

| Iteration | m_auw [kg] | change | prop / motor / battery |
|---|---|---|---|
| 1 | 1.8792 | +4.40% | tm_ms1302 / ss_v3508_kv580 / molicel_p45b_4s2p |
| 2 | 1.6839 | -10.39% | tm_p13x4_4 / ss_v3508_kv580 / tattu_4s_5200_35c |
| 3 | 1.6844 | +0.03% | tm_p13x4_4 / ss_v3508_kv580 / tattu_4s_5200_35c |

## Mass budget

| Part | Category | Material | Count | Mass each [g] | Total [g] | Source |
|---|---|---|---|---|---|---|
| motor_0 | propulsion | bought | 1 | 97.0 | 97.0 |  |
| prop_0 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_0 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| motor_1 | propulsion | bought | 1 | 97.0 | 97.0 |  |
| prop_1 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_1 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| motor_2 | propulsion | bought | 1 | 97.0 | 97.0 |  |
| prop_2 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_2 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| motor_3 | propulsion | bought | 1 | 97.0 | 97.0 |  |
| prop_3 | propulsion | bought | 1 | 14.2 | 14.2 |  |
| esc_3 | propulsion | bought | 1 | 18.5 | 18.5 |  |
| battery | propulsion | bought | 1 | 436.5 | 436.5 |  |
| avionics | avionics | bought | 1 | 90.3 | 90.3 |  |
| arm_tube_0 | structure | cf_tube | 1 | 30.5 | 30.5 |  |
| arm_tube_1 | structure | cf_tube | 1 | 30.5 | 30.5 |  |
| arm_tube_2 | structure | cf_tube | 1 | 30.5 | 30.5 |  |
| arm_tube_3 | structure | cf_tube | 1 | 30.5 | 30.5 |  |
| plate_base_plate | structure | cf_plate | 1 | 22.5 | 22.5 |  |
| plate_top_plate | structure | cf_plate | 1 | 22.5 | 22.5 |  |
| arm_clamp_0 | structure | pa_cf | 1 | 35.4 | 35.4 |  |
| arm_clamp_1 | structure | pa_cf | 1 | 35.4 | 35.4 |  |
| arm_clamp_2 | structure | pa_cf | 1 | 35.4 | 35.4 |  |
| arm_clamp_3 | structure | pa_cf | 1 | 35.4 | 35.4 |  |
| motor_pod_0 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| motor_pod_1 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| motor_pod_2 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| motor_pod_3 | structure | pa_cf | 1 | 7.5 | 7.5 |  |
| leg_fin_0 | structure | petg | 1 | 3.1 | 3.1 |  |
| leg_fin_1 | structure | petg | 1 | 3.1 | 3.1 |  |
| leg_fin_2 | structure | petg | 1 | 3.1 | 3.1 |  |
| leg_fin_3 | structure | petg | 1 | 3.1 | 3.1 |  |
| canopy | structure | petg | 1 | 65.8 | 65.8 |  |
| gripper | gripper | mixed | 1 | 69.3 | 69.3 |  |
| margin (wiring, fasteners, glue) | margin | - | 1 | 153.1 | 153.1 |  |

## Electronics (M9)

| Check | Value | Limit | Status | Note |
|---|---|---|---|---|
| ESC branch current vs ESC rating | 13.29 A | <= 40 A | PASS |  |
| BEC design current vs LMR33630 rating | 1.8 A | <= 3 A | PASS |  |
| BEC inductor peak current vs Isat (unverified) | 3.439 A | <= 4 A | PASS |  |
| BEC feedback: V_out error | 0.004 - | <= 0.02 - | PASS |  |
| BEC input voltage vs LMR33630 VIN max | 16.8 V | <= 36 V | PASS |  |
| Battery shunt loss at I_batt_max vs rating | 1.729 W | <= 3 W | PASS |  |
| Battery sense at I_batt_max vs ADC range | 1.47 V | <= 2.805 V | PASS |  |
| Gripper sense at I_grip,max vs ADC range | 2.561 V | <= 2.805 V | PASS |  |
| Battery divider at full charge vs ADC range | 2.545 V | <= 2.805 V | PASS |  |
| Pack voltage vs INA240 common mode (unverified) | 16.8 V | <= 80 V | PASS |  |
| Gripper P-FET junction temperature | 74.6 C | <= 105 C | PASS |  |
| Gripper P-FET |Vgs| at the cut-off voltage | 10.82 V | >= 10 V | PASS |  |
| Gripper P-FET |Vgs| at full charge | 13.77 V | <= 15 V | PASS |  |
| Gripper current vs P-FET rating | 2.561 A | <= 5.3 A | PASS |  |
| TVS stand-off vs full-charge pack voltage | 20 V | >= 16.8 V | PASS |  |
| Gripper fuse voltage rating (unverified) | 32 V | >= 16.8 V | PASS |  |
| FC 3.3 V regulator junction temperature | 85.1 C | <= 105 C | PASS | tlv75533pdrv chosen of 2 candidates |
| FC OR-diode current vs rating | 0.35 A | <= 1 A | PASS |  |
| Crystal effective load capacitance error | 0.05 - | <= 0.1 - | PASS |  |
| FC (30.5 mm stack) fits the centre bay between the arm tubes | 35.9 mm | <= 39.88 mm | PASS | board edges face the arms (45 deg to the body axes) |
| PDB outline fits the centre bay | 35.9 mm | <= 39.88 mm | PASS | greedy placement of the KiCad footprints |
| PDB: parts that did not fit | 0 - | <= 0 - | PASS | all placed |
| FC outline fits the centre bay | 35.9 mm | <= 39.88 mm | PASS | greedy placement of the KiCad footprints |
| FC: parts that did not fit | 0 - | <= 0 - | PASS | all placed |
| Battery trunk width (full current in one 2 oz pour, IPC-2221) vs PDB width | 27.37 mm | <= 34.9 mm | PASS | the top pour must stay this wide across the battery-input section |
| ESC branch width (full current, one layer) vs ESC wire-pad length | 3.516 mm | <= 6 mm | PASS | SolderWirePad_1x01_SMD_3x6mm |
| Stack spacer OD vs mounting-hole keep-out (courtyard) diameter | 5 mm | <= 6.9 mm | PASS | MountingHole_3.2mm_M3 |
| Board stack fits between the plates (slack after the minimum gaps) | 3.85 mm | >= 0 mm | PASS | 2 boards, spacers 3.6 / 11.8 / 6.6 mm |
| Custom boards vs the bought FC + power module they replace (|dm|) | 0.008359 kg | <= 0.01 kg | PASS | boards 18.6 g vs catalog 27.0 g |

- Power / gripper board: 35.9 mm square, 58 parts, 8.8 g (laminate 3.8 g, copper 1.0 g, parts 4.0 g)
- Flight controller: 35.9 mm square, 69 parts, 9.8 g (laminate 3.8 g, copper 1.0 g, parts 5.1 g)
- PX4 parameters: BAT1_V_DIV = 6.6, BAT1_A_PER_V = 40, BAT1_N_CELLS = 4, SENS_BOARD_ROT = 1
- KiCad kestrel_pdb: ERC 0 errors / 0 warnings, DRC 0 errors / 23 warnings, schematic parity clean, 63 connections still to route
  - DRC: silk_overlap: 1x Silkscreen overlap; silk_over_copper: 22x Silkscreen clipped by solder mask
- KiCad kestrel_fc: ERC 1 errors / 0 warnings, DRC 0 errors / 2 warnings, schematic parity clean, 137 connections still to route
  - ERC: pin_to_pin: 1x Pins of type Output and Output are connected
  - DRC: lib_footprint_mismatch: 1x Footprint 'USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal' does not match copy in library 'Connector_USB'.; isolated_copper: 1x Isolated copper fill
- The FC ERC error is BMI088 SDO1 and SDO2 on one MISO line: both are output pins in the KiCad symbol but tri-state while their chip select is high (SPI mode), so the tie is intended.

## External tools

- FEA (CalculiX): ran
- CFD (OpenFOAM): ran
- CAD (FreeCAD): macro written; run it in FreeCAD to build the solids
- PCB (KiCad): built by scripts/build_pcb.py (pdb, fc)

## Figures

![Mass budget by part](../plots/m1_mass/mass_budget.png)

*Mass budget by part*

![Propulsion search: endurance vs all-up mass, Pareto front](../plots/m2_propulsion/pareto.png)

*Propulsion search: endurance vs all-up mass, Pareto front*

![Rotor thrust and power vs rpm (BEMT)](../plots/m2_propulsion/thrust_power_vs_rpm.png)

*Rotor thrust and power vs rpm (BEMT)*

![Motor efficiency map with hover and full-throttle points](../plots/m2_propulsion/motor_map.png)

*Motor efficiency map with hover and full-throttle points*

![Induced velocity along the blade (hover)](../plots/m2_propulsion/induced_velocity.png)

*Induced velocity along the blade (hover)*

![Canopy optimisation: candidate shapes](../plots/m3_aero/canopy_candidates.png)

*Canopy optimisation: candidate shapes*

![Arm fairing trade: thrust loss vs fairing mass](../plots/m3_aero/arm_fairing_trade.png)

*Arm fairing trade: thrust loss vs fairing mass*

![Electrical power vs forward speed](../plots/m3_aero/power_vs_speed.png)

*Electrical power vs forward speed*

![Drag breakdown at cruise](../plots/m3_aero/drag_breakdown.png)

*Drag breakdown at cruise*

![Arm tube sweep: deflection, frequency, mass](../plots/m4_structure/tube_sweep.png)

*Arm tube sweep: deflection, frequency, mass*

![Campbell diagram of the arm](../plots/m4_structure/campbell.png)

*Campbell diagram of the arm*

![Static safety factors](../plots/m4_structure/safety_factors.png)

*Static safety factors*

![Gripper lift vs gap](../plots/m5_gripper/lift_vs_gap.png)

*Gripper lift vs gap*

![Pressure distribution in the gap](../plots/m5_gripper/gap_pressure.png)

*Pressure distribution in the gap*

![Blower operating point](../plots/m5_gripper/blower_operating_point.png)

*Blower operating point*

![Bernoulli vs vortex gripper (PLAN 5f)](../plots/m5_gripper/bernoulli_vs_vortex.png)

*Bernoulli vs vortex gripper (PLAN 5f)*

![Flight dynamics: controller comparison](../plots/m6_dynamics/controller_comparison.png)

*Flight dynamics: controller comparison*

![Flight dynamics: mission 3d](../plots/m6_dynamics/mission_3d.png)

*Flight dynamics: mission 3d*

![Flight dynamics: mission timeline](../plots/m6_dynamics/mission_timeline.png)

*Flight dynamics: mission timeline*

![Flight dynamics: pickup transient](../plots/m6_dynamics/pickup_transient.png)

*Flight dynamics: pickup transient*

![Flight dynamics: rate loop bode](../plots/m6_dynamics/rate_loop_bode.png)

*Flight dynamics: rate loop bode*

![Flight dynamics: wind hold](../plots/m6_dynamics/wind_hold.png)

*Flight dynamics: wind hold*

![CAD: assembly three view](../plots/m7_cad/assembly_three_view.png)

*CAD: assembly three view*

![Battery current budget](../plots/m9_electronics/current_budget.png)

*Battery current budget*

![IPC-2221 conductor widths on the PDB](../plots/m9_electronics/conductor_width.png)

*IPC-2221 conductor widths on the PDB*

![5 V buck converter design](../plots/m9_electronics/bec_design.png)

*5 V buck converter design*

![Current-sense transfer](../plots/m9_electronics/sense_transfer.png)

*Current-sense transfer*

![M9 electrical design checks](../plots/m9_electronics/electrical_checks.png)

*M9 electrical design checks*

![Board placement (courtyards, top and bottom)](../plots/m9_electronics/placement.png)

*Board placement (courtyards, top and bottom)*

![Power / gripper board, KiCad 3D render (top)](../plots/m9_electronics/pdb_render_top.png)

*Power / gripper board, KiCad 3D render (top)*

![Flight controller, KiCad 3D render (top)](../plots/m9_electronics/fc_render_top.png)

*Flight controller, KiCad 3D render (top)*

![Flight controller, KiCad 3D render (bottom)](../plots/m9_electronics/fc_render_bottom.png)

*Flight controller, KiCad 3D render (bottom)*

![Requirement margins](../plots/m8_verify/requirement_margins.png)

*Requirement margins*

![Sensitivity study](../plots/m8_verify/sensitivity_tornado.png)

*Sensitivity study*

![AUW convergence](../plots/m8_verify/convergence.png)

*AUW convergence*

