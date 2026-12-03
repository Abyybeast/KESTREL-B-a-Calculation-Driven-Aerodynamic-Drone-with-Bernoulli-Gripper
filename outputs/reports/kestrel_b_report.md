# KESTREL-B — Design Report

Generated 2026-12-03 12:02 by `scripts/run_pipeline.py` (iteration 4). All values SI unless stated. Requirement targets are provisional (PLAN §1).

**Requirements met: 12 of 12.** Design closed: **no**.

AUW loop: converged after 4 iteration(s) (tolerance 1%).

## Design summary

| Item | Value |
|---|---|
| All-up mass (payload excluded) | 1.605 kg |
| Prop / motor / battery | tm_p13x4_4 / ss_v3508_kv580 / tattu_4s_5200_35c |
| ESC | hobbywing_xrotor_40a |
| Wheelbase (motor-to-motor) | 514 mm |
| Hover: rpm / throttle / power | 3766 rpm / 0.48 / 133 W |
| Endurance gripper off / on | 26.8 / 19.8 min |
| Thrust / weight (with payload) | 3.49 |
| Figure of merit (BEMT) | 0.715 |
| Canopy (lens dome) diameter × height | 163 × 198 mm |
| Minimum-power speed / cruise pitch | 8.36 m/s / 7.6 deg |
| Frame: truss arms | option C: 3 bays, 211 mm from the hub web, depth 50 -> 35 mm, top-chord spacing 75 -> 19 mm, 27 members (sizes in mm: rod 1.0, rod 1.2, rod 1.5, rod 2.0, rod 2.5, rod 3.0, rod 4.0, rod 5.0), 32.6 g per arm |
| Frame: hub box girder | 82 mm square (turned to face the arms), 58 mm deep, webs 1.0 mm, root nodes at 45 mm, min SF 7.9 |
| Canopy ribs | 3 ring ribs at 71 mm (deflection governs), 4.0 x 1.6 mm |
| Tip deflection / f1 / f1 ratio | 0.165 mm / 159 Hz / 1.35 |
| Plates (box flanges) | 1.0 mm CF laminate, top and base |
| Minimum static SF | 2.17 (truss strut side) |
| Gripper | vortex, blower vortex_impeller, R_g 48.3 mm, h* 0.30 mm |
| Gripper peak lift / required | 5.00 N / 2.23 N |
| Gripper mass / power | 79 g / 33.8 W |
| Stability margins (roll) | GM 10.6 dB, PM 55 deg, f_c 16.6 Hz |
| Wind 8 m/s position error | 0.027 m |
| Gripper disc / fairing height | 3.0 mm / 35 mm |

## Frame trade: how to build the truss arms

Each option was sized over the geometry grid (bays, root depth, taper, root width) for the same loads and checks; J is the mission-averaged equivalent mass: arm, hub and canopy mass plus hover download and cruise drag converted to mass through the marginal power costs of the M3 trim model.

| Option | Meets all checks | Bays | Root depth | Taper | Root width | Hub box | Arm mass | Download | Cruise drag (4 arms) | J |
|---|---|---|---|---|---|---|---|---|---|---|
| A: CF plate strips + bonded CF gussets | 129 of 161 | 3 | 40 mm | 0.55 | 60 mm | 68 mm | 36.2 g | 0.068 N | 1.532 N | 447.7 g-eq |
| B: PA-CF printed in one piece (NACA members) | 71 of 161 | 3 | 60 mm | 0.55 | 90 mm | 110 mm | 42.8 g | 0.011 N | 2.119 N | 640.8 g-eq |
| C: pultruded CF rods + printed PA-CF socket nodes | 91 of 188 | 3 | 50 mm | 0.70 | 75 mm | 82 mm | 32.6 g | 0.060 N | 0.596 N | 398.5 g-eq |

Chosen: C: pultruded CF rods + printed PA-CF socket nodes: J = 398.5 g-eq A 447.7, B 640.8, C 398.5.

## Requirements matrix

| ID | Requirement | Value | Target | Status | Computed by |
|---|---|---|---|---|---|
| R1 | All-up mass incl. gripper (payload excluded) | 1.605 kg | <= 2 kg | PASS | m1_mass |
| R2 | Gripper payload capacity (with SF_g on payload x (g + a_z,max)) | 0.224 kg | >= 0.1 kg | PASS | m5_gripper |
| R3 | Hover endurance, gripper off | 26.8 min | >= 25 min | PASS | m2_propulsion |
| R4 | Hover endurance, gripper on (payload held) | 19.8 min | >= 15 min | PASS | m2_propulsion |
| R5 | Thrust-to-weight ratio (with payload) | 3.49  | >= 2  | PASS | m2_propulsion |
| R6 | Hover throttle (gripper off) | 0.480  | 0.4 – 0.55 | PASS | m2_propulsion |
| R7 | Minimum-power speed at the 10 m/s cruise speed | 8.36 m/s | 10 ± 2 m/s | PASS | m3_aero |
| R8 | Arm tip deflection at max thrust (x k_dyn) | 0.165 mm | <= 1 mm | PASS | m4_structure |
| R9 | Arm first natural frequency / max rotor frequency | 1.35  | >= 1.3  | PASS | m4_structure |
| R10 | Static safety factor, all printed and structural parts | 2.17  | >= 2  | PASS | m4_structure |
| R11 | 1 m drop onto leg fins, no structural failure (leg fin is the weak link) | yes  | true | PASS | m4_structure |
| R12 | Hold position in 8 m/s steady wind + turbulence (max horizontal error) | 0.027 m | <= 0.5 m | PASS | m6_dynamics |

## Cross-method checks

| Check | Method A | Method B | Error | Tolerance | Status | Note |
|---|---|---|---|---|---|---|
| Lens dome to prop-disk gap (plan) on the final wheelbase | gap = 0.01 | required = 0.01 | 0.000 | 0.000 | pass | gap must be at least the required clearance |
| Hover shaft power: momentum (FM seed) vs BEMT | momentum = 105.4 | BEMT = 95.18 | 10.7% | 15% | pass | Phase 2 gate |
| Arm tip deflection: direct stiffness vs CalculiX truss elements (pin joints) | FEA = 0.0001655 | DSM = 0.0001655 | 0.0% | 0% | pass | verifies the M4 solver chain; T3D2, same nodes, sections and loads |
| Arm first mode: direct stiffness vs CalculiX truss elements (pin joints) | FEA = 158.6 | DSM = 159.4 | 0.5% | 0% | fail | lumped node and tip masses in both |
| Arm tip deflection: pin-jointed design vs rigid-jointed frame (CalculiX B32R) | FEA frame = 0.0001666 | DSM = 0.0001655 | 0.7% | 15% | pass | joint rigidity effect; the frame is expected to be stiffer |
| Arm first mode: pin-jointed design vs rigid-jointed frame (CalculiX B32R) | FEA frame = 158.1 | DSM = 159.4 | 0.8% | 15% | pass | joint rigidity effect; the frame is expected to be stiffer |
| Body drag: build-up vs CFD (OpenFOAM) | CFD = — | build-up = 2.095 | — | 25% | not run | CFD not run (pipeline option --cfd) |
| Structure mass: CAD solids vs sizing estimates (total) | CAD = 0.3781 | M3/M4/M5 = 0.4011 | 5.7% | 5% | fail | CAD/sizing per group: canopy 96/98 g, canopy_ribs 10/10 g, arm_trusses 123/130 g, hub_webs 29/29 g, plates 32/32 g, leg_fins 13/14 g, motor_pods 40/44 g, gripper_structure 34/44 g |
| Worst part group: gripper structure, CAD vs sizing estimate | CAD = 0.03428 | sizing = 0.04412 | 22.3% | 25% | pass | the design uses the CAD mass (M1 after M7) |
| Hover throttle: 6-DOF simulation vs M2 operating point | M6 = 0.5057 | M2 = 0.4796 | 0.026 | 0.030 | pass |  |
| Hover power: 6-DOF simulation vs M2 | M6 = 126.3 | M2 = 132.6 | 4.7% | 10% | pass |  |
| Endurance: battery model (Peukert, sag) vs 0.8 C V / P | model = 1610 | formula = 1672 | 3.7% | 15% | pass | different fidelity, informative |

## Sensitivity (one input at a time)

| Input | Case | Output | Value | Change | Requirement met |
|---|---|---|---|---|---|
| All-up mass | -10% | t_hover | 1844 | +14.5% | yes |
| All-up mass | -10% | t_hover_gripper | 1317 | +11.0% | yes |
| All-up mass | -10% | tw_ratio | 3.853 | +10.4% | yes |
| All-up mass | -10% | throttle_hover | 0.4548 | -5.2% | yes |
| All-up mass | -10% | V_min_power | 7.907 | -5.3% | **no** |
| Prop efficiency | -10% | t_hover | 1457 | -9.5% | **no** |
| Prop efficiency | -10% | t_hover_gripper | 1092 | -8.0% | yes |
| Prop efficiency | -10% | tw_ratio | 3.381 | -3.1% | yes |
| Prop efficiency | -10% | throttle_hover | 0.4835 | +0.8% | yes |
| Body drag C_D | -10% | V_min_power | 8.599 | +3.0% | yes |
| Tube modulus E | -10% | delta_tip | 0.0001838 | +11.1% | yes |
| Tube modulus E | -10% | f1_ratio | 1.283 | -5.1% | **no** |
| Air density | -10% | t_hover | 1513 | -6.1% | yes |
| Air density | -10% | t_hover_gripper | 1130 | -4.8% | yes |
| Air density | -10% | tw_ratio | 3.219 | -7.8% | yes |
| Air density | -10% | throttle_hover | 0.5064 | +5.6% | yes |
| Air density | -10% | V_min_power | 8.784 | +5.2% | yes |
| All-up mass | +10% | t_hover | 1419 | -11.9% | **no** |
| All-up mass | +10% | t_hover_gripper | 1077 | -9.2% | yes |
| All-up mass | +10% | tw_ratio | 3.19 | -8.6% | yes |
| All-up mass | +10% | throttle_hover | 0.5039 | +5.1% | yes |
| All-up mass | +10% | V_min_power | 8.769 | +5.0% | yes |
| Prop efficiency | +10% | t_hover | 1759 | +9.2% | yes |
| Prop efficiency | +10% | t_hover_gripper | 1275 | +7.5% | yes |
| Prop efficiency | +10% | tw_ratio | 3.588 | +2.8% | yes |
| Prop efficiency | +10% | throttle_hover | 0.4763 | -0.7% | yes |
| Body drag C_D | +10% | V_min_power | 8.121 | -2.7% | yes |
| Tube modulus E | +10% | delta_tip | 0.0001504 | -9.1% | yes |
| Tube modulus E | +10% | f1_ratio | 1.418 | +4.9% | yes |
| Air density | +10% | t_hover | 1702 | +5.7% | yes |
| Air density | +10% | t_hover_gripper | 1242 | +4.8% | yes |
| Air density | +10% | tw_ratio | 3.749 | +7.4% | yes |
| Air density | +10% | throttle_hover | 0.4568 | -4.8% | yes |
| Air density | +10% | V_min_power | 7.973 | -4.5% | **no** |
| Air density | hot day 35 C | t_hover | 1527 | -5.2% | yes |
| Air density | hot day 35 C | t_hover_gripper | 1139 | -4.0% | yes |
| Air density | hot day 35 C | tw_ratio | 3.306 | -5.3% | yes |
| Air density | hot day 35 C | throttle_hover | 0.4992 | +4.1% | yes |
| Air density | hot day 35 C | V_min_power | 8.607 | +3.1% | yes |

## AUW convergence

| Iteration | m_auw [kg] | change | prop / motor / battery |
|---|---|---|---|
| 1 | 1.7720 | -1.56% | tm_ms1302 / ss_v3508_kv580 / molicel_p45b_4s2p |
| 2 | 1.6065 | -9.34% | tm_p13x4_4 / ss_v3508_kv580 / tattu_4s_5200_35c |
| 3 | 1.6102 | +0.23% | tm_p13x4_4 / ss_v3508_kv580 / tattu_4s_5200_35c |
| 4 | 1.6045 | -0.35% | tm_p13x4_4 / ss_v3508_kv580 / tattu_4s_5200_35c |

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
| arm_truss_0 | structure | truss | 1 | 30.7 | 30.7 |  |
| arm_truss_1 | structure | truss | 1 | 30.7 | 30.7 |  |
| arm_truss_2 | structure | truss | 1 | 30.7 | 30.7 |  |
| arm_truss_3 | structure | truss | 1 | 30.7 | 30.7 |  |
| hub_webs | structure | cf_plate | 1 | 29.3 | 29.3 |  |
| plate_base_plate | structure | cf_plate | 1 | 16.0 | 16.0 |  |
| plate_top_plate | structure | cf_plate | 1 | 16.0 | 16.0 |  |
| motor_pod_0 | structure | pa_cf | 1 | 10.0 | 10.0 |  |
| motor_pod_1 | structure | pa_cf | 1 | 10.0 | 10.0 |  |
| motor_pod_2 | structure | pa_cf | 1 | 10.0 | 10.0 |  |
| motor_pod_3 | structure | pa_cf | 1 | 10.0 | 10.0 |  |
| leg_fin_0 | structure | petg | 1 | 3.4 | 3.4 |  |
| leg_fin_1 | structure | petg | 1 | 3.4 | 3.4 |  |
| leg_fin_2 | structure | petg | 1 | 3.4 | 3.4 |  |
| leg_fin_3 | structure | petg | 1 | 3.4 | 3.4 |  |
| canopy | structure | petg | 1 | 96.4 | 96.4 |  |
| canopy_ribs | structure | petg | 1 | 9.9 | 9.9 |  |
| gripper | gripper | mixed | 1 | 69.3 | 69.3 |  |
| margin (wiring, fasteners, glue) | margin | - | 1 | 145.9 | 145.9 |  |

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
| FC (30.5 mm stack) fits the hub box (between the webs) | 35.9 mm | <= 77.4 mm | PASS | board edges face the arms, turned with the box (45 deg to the body axes) |
| PDB outline fits the hub box | 35.9 mm | <= 77.4 mm | PASS | greedy placement of the KiCad footprints |
| PDB: parts that did not fit | 0 - | <= 0 - | PASS | all placed |
| FC outline fits the hub box | 35.9 mm | <= 77.4 mm | PASS | greedy placement of the KiCad footprints |
| FC: parts that did not fit | 0 - | <= 0 - | PASS | all placed |
| Battery trunk width (full current in one 2 oz pour, IPC-2221) vs PDB width | 27.37 mm | <= 34.9 mm | PASS | the top pour must stay this wide across the battery-input section |
| ESC branch width (full current, one layer) vs ESC wire-pad length | 3.516 mm | <= 6 mm | PASS | SolderWirePad_1x01_SMD_3x6mm |
| Stack spacer OD vs mounting-hole keep-out (courtyard) diameter | 5 mm | <= 6.9 mm | PASS | MountingHole_3.2mm_M3 |
| Board stack fits between the plates (slack after the minimum gaps) | 36.25 mm | >= 0 mm | PASS | 2 boards, spacers 14.4 / 22.6 / 17.4 mm |
| Custom boards vs the bought FC + power module they replace (|dm|) | 0.008359 kg | <= 0.01 kg | PASS | boards 18.6 g vs catalog 27.0 g |

- Power / gripper board: 35.9 mm square, 58 parts, 8.8 g (laminate 3.8 g, copper 1.0 g, parts 4.0 g)
- Flight controller: 35.9 mm square, 69 parts, 9.8 g (laminate 3.8 g, copper 1.0 g, parts 5.1 g)
- PX4 parameters: BAT1_V_DIV = 6.6, BAT1_A_PER_V = 40, BAT1_N_CELLS = 4, SENS_BOARD_ROT = 1
- KiCad kestrel_pdb: ERC 0 errors / 0 warnings, DRC 0 errors / 23 warnings, schematic parity clean, 0 connections still to route
  - DRC: silk_overlap: 1x Silkscreen overlap; silk_over_copper: 22x Silkscreen clipped by solder mask
- KiCad kestrel_fc: ERC 1 errors / 0 warnings, DRC 0 errors / 1 warnings, schematic parity clean, 3 connections still to route
  - ERC: pin_to_pin: 1x Pins of type Output and Output are connected
  - DRC: lib_footprint_mismatch: 1x Footprint 'USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal' does not match copy in library 'Connector_USB'.
- The FC ERC error is BMI088 SDO1 and SDO2 on one MISO line: both are output pins in the KiCad symbol but tri-state while their chip select is high (SPI mode), so the tie is intended.

## External tools

- FEA (CalculiX): ran
- CFD (OpenFOAM): not run — case files only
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

![Truss arm download in the rotor slipstream, member by member](../plots/m3_aero/arm_download.png)

*Truss arm download in the rotor slipstream, member by member*

![Electrical power vs forward speed](../plots/m3_aero/power_vs_speed.png)

*Electrical power vs forward speed*

![Drag breakdown at cruise](../plots/m3_aero/drag_breakdown.png)

*Drag breakdown at cruise*

![Frame trade: three ways to build the truss arm over the geometry grid](../plots/m4_structure/truss_trade.png)

*Frame trade: three ways to build the truss arm over the geometry grid*

![Member forces of the chosen truss arm](../plots/m4_structure/truss_forces.png)

*Member forces of the chosen truss arm*

![Campbell diagram of the truss arm](../plots/m4_structure/campbell.png)

*Campbell diagram of the truss arm*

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

![CAD: render arm](../plots/m7_cad/render_arm.png)

*CAD: render arm*

![CAD: render below](../plots/m7_cad/render_below.png)

*CAD: render below*

![CAD: render iso](../plots/m7_cad/render_iso.png)

*CAD: render iso*

![CAD: render xray](../plots/m7_cad/render_xray.png)

*CAD: render xray*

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

