# KESTREL-B — Calculation-Driven Aerodynamic Drone with Bernoulli Gripper

> Export of the KESTREL-B planning document (revision 17, 2026-12-03), kept in the repository so that
> the code can cite it (`PLAN §n`). The planning document remains the master; update this file when it changes.
> Implementation notes and deviations are in `docs/INTERFACES.md` and `CLAUDE.md`.

## 1. Overview and requirements

KESTREL-B is a 500 mm-class quadcopter in which every dimension of the frame, arms and gripper comes out of a calculation, not a guess. The name joins the kestrel, a bird that hovers almost motionless while it picks its target, with B for Bernoulli, the non-contact gripper it carries.

**Design philosophy**

- One source of truth: all inputs live in `config/requirements.yaml`; no dimension is typed by hand into CAD.
- Each module reads the previous module's JSON output, computes, and writes its own JSON plus a short report with plots.
- Every analytic result is cross-checked by a higher-fidelity method: BEMT against momentum theory, CFD against drag build-up, FEA against beam theory.
- The design loop repeats until the all-up mass (AUW) changes by less than 1% between iterations.
- All code, plots and reports are in English.

**Top-level requirements (provisional targets, to be confirmed in Phase 0)**

| ID | Requirement | Target | Verified by |
|---|---|---|---|
| R1 | All-up mass incl. gripper | ≤ 2.0 kg | Mass budget + scale |
| R2 | Gripper payload | ≥ 100 g (4-inch wafer or light sheet) | Gripper model + bench test |
| R3 | Hover endurance, gripper off | ≥ 25 min | Propulsion model + flight log |
| R4 | Hover endurance, gripper on | ≥ 15 min | Propulsion + blower power |
| R5 | Thrust-to-weight ratio | ≥ 2.0 | Thrust stand |
| R6 | Hover throttle | 40–55 % | Motor map + flight log |
| R7 | Cruise speed | 10 m/s near minimum power: P(10 m/s) / P_min - 1 <= 10 % (was \|V_min_power - 10\| <= 2 m/s; changed 2026-12-07) | Drag build-up + CFD |
| R8 | Arm tip deflection at max thrust | ≤ 1.0 mm | Beam theory + FEA |
| R9 | Arm first natural frequency | ≥ 1.3 × max rotor frequency | Modal FEA + tap test |
| R10 | Static safety factor, all printed parts | ≥ 2.0 | FEA |
| R11 | Drop survival | 1 m drop onto leg fins, no structural failure | Impact estimate + drop test |
| R12 | Wind tolerance | Hold position in 8 m/s steady wind | 6-DOF simulation |

## 2. Repository structure

The repository is a Python package named `kestrel` with one sub-package per calculation module, so Claude Code can build and test one phase at a time.

```
kestrel-b/
├── CLAUDE.md                  # rules for Claude Code (see section 12)
├── README.md
├── pyproject.toml             # numpy, scipy, pandas, matplotlib, pyyaml, pydantic, pytest
├── config/
│   ├── requirements.yaml      # R1–R12 targets, environment (rho, g, temp)
│   ├── materials.yaml         # CF rod, CF plate, PETG, PA-CF, PLA properties
│   └── catalog/               # motors.csv, props.csv, batteries.csv, blowers.csv
├── kestrel/
│   ├── core/                  # units, params schema (pydantic), io, plotting style
│   ├── m1_mass/               # mass budget + CG + inertia tensor
│   ├── m2_propulsion/         # momentum theory, BEMT, motor model, battery, endurance
│   ├── m3_aero/               # blade-arm segment aero, hub body, drag build-up, CFD drivers
│   ├── m4_structure/          # beam theory, laminate, FEA drivers, modal, impact
│   ├── m5_gripper/            # radial-flow Bernoulli model, blower sizing
│   ├── m6_dynamics/           # 6-DOF model, controller design, mission scenarios
│   ├── m7_cad/                # FreeCAD macro generator (reads design_state.json)
│   └── m8_verify/             # requirement checks, report builder
├── cfd/                       # OpenFOAM / SU2 case templates
├── fea/                       # CalculiX input templates
├── scripts/
│   └── run_pipeline.py        # runs M1→M8 with the convergence loop
├── outputs/
│   ├── design_state.json      # the single computed parameter set
│   ├── plots/  reports/  cad/  cfd_results/  fea_results/
└── tests/                     # one test file per module, hand-calc reference values
```

**Key files**

- `design_state.json` holds every computed value with its unit, source module and iteration number. M7 builds CAD only from this file.
- `config/catalog/*.csv` lists real parts with measured or datasheet data, so selection is a search, not a guess.
- `tests/` pins each equation to a hand-calculated value before the module is trusted.

## 3. Calculation chain

The eight modules run in a fixed order, each reading and writing `design_state.json`, and the whole chain repeats until the mass converges.

```mermaid
flowchart LR
    REQ["config/requirements.yaml<br/>materials.yaml, catalog/*.csv"] --> M1["M1 mass, CG, inertia"]
    M1 --> M2["M2 propulsion"]
    M2 --> M3["M3 aero"]
    M2 --> M4["M4 structure"]
    M2 --> M5["M5 gripper"]
    M3 --> M6["M6 dynamics"]
    M4 --> M6
    M5 --> M6
    M6 --> M7["M7 CAD"]
    M7 -. "CAD masses (AUW loop, < 1 %)" .-> M1
    M6 -. "a_z,max, a_xy,max" .-> M5
    M6 -. "peak motor current" .-> M2
    M7 --> M8["M8 verification + report"]
```
*Calculation chain (drawn from the diagram in the original document).*

M3, M4 and M5 all need thrust and induced velocity from M2, so they run after it and in any order. The dashed loop is the convergence check: the mass of the real CAD solids replaces the M1 estimate, and the chain reruns until mass changes by less than 1 % (usually 3–5 iterations). Two smaller loops sit inside it: M6 returns peak accelerations to M5 (gripper margin), and CFD/FEA results from the M7 geometry correct M3 and M4 when they disagree with the analytic values.

## 4. Module 1 — Mass budget, CG and inertia

M1 turns a component list into all-up mass, centre of gravity and the inertia tensor that every later module needs.

**Method**

1. Start from a seed AUW of 1.8 kg; later iterations replace it with the summed component masses.
2. Structural masses come from geometry: volume from M3/M4 × density from `materials.yaml`, with printed parts as shell volume × infill factor.
3. Bought parts (motors, ESCs, battery, FC, blower) come from the catalog.
4. Add a 10 % margin for wiring, fasteners and glue.

$$
m_{AUW} = (1 + k_{margin}) \sum_i m_i, \qquad \mathbf{r}_{CG} = \frac{\sum_i m_i \mathbf{r}_i}{\sum_i m_i}
$$

$$
\mathbf{I} = \sum_i \left[ \mathbf{I}_i + m_i \left( (\mathbf{d}_i \cdot \mathbf{d}_i)\mathbf{E} - \mathbf{d}_i \mathbf{d}_i^T \right) \right], \qquad \mathbf{d}_i = \mathbf{r}_i - \mathbf{r}_{CG}
$$

Each part's own inertia uses primitive shapes: cylinder for motors, slender tapered beams for the blade arms, box for battery and hub box.

**Checks**

- CG offset from the geometric centre ≤ 5 mm in x and y, with and without payload.
- CG height relative to the rotor plane recorded for M6 (a CG below the rotors adds pendulum stability).
- Payload pickup shifts CG by Δz; M6 uses this as a step disturbance.

**Outputs to ****`design_state.json`****:** `m_auw`, `r_cg`, `I_tensor`, `mass_table` (part, material, mass, position).

## 5. Module 2 — Propulsion sizing

M2 picks the prop, motor and battery combination that meets R3–R6 at the lowest mass, and sets the motor-to-motor distance that M3 and M4 build around.

**Step 1 — Ideal hover power (momentum theory).** Gives the lower bound and shows why large, slow props save power.

$$
T = \frac{m_{AUW} g}{n}, \qquad P_{ideal} = \frac{T^{3/2}}{\sqrt{2 \rho A}}, \qquad A = \frac{\pi D^2}{4}
$$

$$
P_{hover} = \frac{n \, P_{ideal}}{FM \, \eta_{motor} \, \eta_{ESC}}
$$

Figure of merit FM starts at 0.65 and is replaced by the BEMT value.

**Step 2 — Blade element momentum theory (BEMT).** Prop geometry (chord and twist vs radius) from the UIUC Propeller Database or measured blades; airfoil polars from XFOIL at the local Reynolds number. Outputs thrust and torque coefficients vs RPM, and the induced velocity profile used by M3 (arm blockage) and M5 (downwash on the gripper).

$$
dT = 4\pi r \rho V_i^2 (1 + a) a \, dr, \qquad dT = \tfrac{1}{2} \rho W^2 c \, (C_l \cos\phi - C_d \sin\phi) \, B \, dr
$$

**Step 3 — Motor model.** Brushless DC equivalent circuit with Kv, internal resistance Rm and no-load current I0 from the catalog.

$$
Q = \frac{I - I_0}{K_v}, \qquad V = I R_m + \frac{\omega}{K_v}, \qquad \eta_{motor} = \frac{Q \omega}{V I}
$$

**Step 4 — Battery and endurance.** Peukert-corrected usable capacity, 80 % depth of discharge, voltage sag from cell internal resistance.

$$
t_{hover} = \frac{0.8 \, C \, V_{nom}}{P_{hover} + P_{avionics} + P_{blower}}
$$

**Step 5 — Catalog search.** Score every prop × motor × battery combination from the CSV files on mass, hover endurance and thrust-to-weight. Reject any that fail R3–R6; keep the Pareto front.

**Geometry this module fixes**

$$
L_{wheelbase} \geq \frac{D + c_{tip}}{\sin(\pi/4)}, \qquad c_{tip} \approx 0.1 D
$$

The 10 % tip clearance keeps tip vortices of neighbouring props from interacting.

**Outputs:** `prop_D`, `prop_pitch`, `motor_id`, `battery_id`, `rpm_hover`, `rpm_max`, `T_max`, `Q_max`, `P_hover`, `t_hover`, `L_wheelbase`, `induced_velocity_profile`.

## 6. Module 3 — Aerodynamics

M3 weighs the blade arms segment by segment in the rotor slipstream and in forward flight, builds up the drag of the open X frame, and writes the CFD cases that check it. There is no canopy: the battery sits on the top plate of the hub box, the boards inside the box (revision 17, after the lens dome and the truss arms were dropped for a lighter X frame of streamlined blade arms).

**3a. Blade arm in the rotor slipstream (hover download).** The arm is cut into straight segments, each a slender body in cross-flow: only the velocity normal to its axis loads it (independence principle). With V_i(r) from M2 and the slipstream growing below the disk,

$$
V(\rho, z) = V_i(\rho) \left(1 + \frac{z}{\sqrt{z^2 + R^2}}\right), \qquad
\frac{dD}{ds} = \tfrac{1}{2} \rho_{air} |V_n|^2 \, c_{d\ell}(\alpha)
$$

- c_dℓ (drag area per length) of a NACA 00xx section: c (c_d0 cos²α + 1.2 sin²α), c_d0 = 2 C_f (1 + 2 t/c + 60 (t/c)⁴) (Hoerner); α is the angle between the chord and V_n. The chord is vertical (leading edge up), so in hover the blade meets the slipstream edge-on. The seed arm of iteration 1 is a constant-chord blade (`arm_c_root`, `arm_t_root`).
- Each segment is cut into pieces; a piece sees the slipstream of the rotor above it (none outside the disk or inside the first BEMT station).
- The same segment model gives the forward-flight drag of the arms at every heading ψ to the arm axis.
- Marginal power costs dP_hover/dm, dP_cruise/dm and dP_cruise/dD (finite differences of the trim model) let M4 trade download and drag against mass.

**3b. Hub body.** Without a canopy the body is the hub box girder (seen corner-on, between the outer plate faces) with the battery on top, a sharp-edged block (C_D = 1.05 on its frontal area, Hoerner 3-16), plus the plate edges beyond the box. Its drag areas along x, y and z (`CdA_x`, `CdA_y`, `CdA_z`) differ because the battery is longer along x.

**3c. Drag build-up at cruise.** Sum every part, with interference factors:

$$
D_{total} = \sum_i \tfrac{1}{2} \rho V^2 C_{D,i} A_i (1 + IF_i) + D_{rotor,H}
$$

The parts are the hub body, the blade arms (3a), the motor pods, the leg fins, the gripper fairing and the payload. The rotor H-force term comes from BEMT in edgewise flow. Forward-flight power vs speed gives the minimum-power speed, the best-range speed and the power at the 10 m/s cruise speed over the minimum (R7).

**3d. Tilt in cruise.** At speed V the body pitches by θ so that

$$
\tan\theta = \frac{D_{total}}{m_{AUW} g}
$$

**3e. CFD verification.**

- Tool: OpenFOAM (`simpleFoam`, k-ω SST), meshed with `snappyHexMesh` from the STL exported by M7.
- Case 1 (`body_arms_cruise`): the wetted vehicle (hub, battery, blade arms with their root sockets, pods, motors, legs, gripper; rotors off) at cruise speed and cruise tilt → C_D on the hub frontal area, CdA and the force on every part group.
- Case 2 (`blade_in_downwash`): 2-D slab of the blade section at the segment with the largest download, in a uniform jet at that segment's effective normal speed → drag per length vs the c_dℓ of 3a.
- Case 3 (`hover_actuator_disks`, written only): rotors as actuator disks to see downwash under the body where the gripper sits.
- Mesh independence on three mesh levels; accept when C_D changes by < 3 %.

**Outputs:** `CD_body`, `body_frontal_area`, `CdA_x`, `CdA_y`, `CdA_z`, `D_total_V`, `P_forward_V`, `theta_cruise`, `arm_download`, `arm_download_segments`, `thrust_loss_arm`, `marginal_power`, `cfd_cases`.

## 7. Module 4 — Structure

M4 sizes the frame like a bridge: each arm is a tapered, thin-walled girder of streamlined section, clamped in a printed root socket between the two plates of a closed box girder at the hub. Every wall, plate, bolt and fin comes from a calculation; the way the arms are built is itself chosen by calculation.

**4a. Blade arms (`blade.py`).** A closed NACA 00xx shell, chord vertical, leading edge straight at the top, tapering from below towards the motor:

$$
c(x) = c_{root}\left(1 - (1 - \lambda)\frac{x}{L}\right), \qquad t_{max} = (t/c)\, c(x), \qquad \text{wall } t \text{ constant}
$$

- Section: the NACA outline minus the same outline eroded by the wall (exact for the convex outline); area, centroid and second moments by polygon integrals (Green's theorem); torsion of the closed cell by Bredt, J = 4 A_m² t / P_m.
- Stresses: Navier for N, M_y, M_z with Bredt shear τ = M_x / (2 A_m t), interaction SF = 1 / √((σ/σ_allow)² + (τ/τ_allow)²) at every point of the outer contour at every station.
- Skin buckling: the longest compressed arc of the contour as a long simply supported plate, σ_cr = 4π²E/(12(1 − ν²)) (t/b)² (conservative: curvature and the stress gradient both raise the real value).
- Stiffness: Euler–Bernoulli beam elements (cubic Hermite), vertical bending for the tip deflection (R8) and modes; sideways bending coupled with torsion, because the motor and the propeller sit above the section.
- Load cases: k_dyn T_max with ±Q_max at the tip (strength), k_dyn T_max alone (R8), and the leg breaking load F_break / SF radial and tangential, both signs, at the leg clamp (the leg is the weak link; the arm must carry what it lets through).
- Root socket: a printed sleeve over the blade with an upper and a lower tab bolted to the top and base plates; its length comes from the bolt row (bearing and shear) or the bond (lap shear). Motor pod: a printed floor and a tip sleeve; leg fin: a NACA fin on a saddle clamp around the blade just outside the payload.

**Two ways to build the shell, chosen by calculation:**

| Option | Shell | Strengths |
|---|---|---|
| D | moulded CF (woven twill/epoxy, quasi-isotropic), stock ply thicknesses | laminate values |
| P | PA-CF printed shell, printed wall steps | across-layer knock-down 0.5 |

Each option is sized over the geometry grid (root chord, taper ratio, thickness ratio; coarse grid, then the neighbours of each option's best). At each point the thinnest wall that passes every check is kept. The winner has the lowest mission-averaged equivalent mass

$$
J = n\,(m_{blade} + m_{socket} + m_{pod}) + m_{webs} + m_{plates}
  + \frac{(1 - f)\,\frac{dP_h}{dm}\,\frac{n D_{hover}}{g} + f \,\frac{dP_c}{dD}\,D_{arms}}{(1 - f)\frac{dP_h}{dm} + f \frac{dP_c}{dm}}
$$

with f the cruise share of flight time (assumption, `cruise_fraction`). The root chord sets the hub box depth and the section width the root socket, so both feed back into the hub. The wheelbase is the shortest M2 allows: the prop-to-prop tip clearance, and the same clearance in plan from each disk to the battery corners and the plates (`L_wheelbase_body`); a longer arm only adds mass, download and drag. The report writes the best of each option and why the winner won; a grid edge on the winner is reported.

**4b. Natural frequency vs rotor speed.** R9: f_1 ≥ 1.3 × f_rotor,max, first mode outside the blade-pass band (2 × f_rotor over the hover band); Campbell diagram of the blade modes vs rotor speed.

**4c. Hub box girder (`box.py`).** The hub is a square box turned so each web faces one arm (a girder framing into a cross-girder). Its side is the board bay (30.5 mm stack boards + clearance); its depth is the root chord between the plates.

- Flanges (top and base plates): F = M/h_box; strength over the web spacing; plate buckling σ_cr = 4π²E/(12(1 − ν²)) (t/a)².
- Webs: τ = V/(h_w t_w) + q, Bredt shear flow q = T/(2A) for torsion; shear buckling k_s = 5.35 + 4(h/a)².
- Socket bolts and tabs: bearing F/(d t), shear F/(π d²/4), printed tab thickness SF R/(d σ_br).
- Plates: octagons, one edge distance past the socket tabs and the box corners, with the socket bolt holes.

**4d. Printed parts.** Root sockets, pods, leg fins and their clamps, gripper fairing in PETG or PA-CF with the across-layer knock-down of 0.5.

**4e. Crash and landing loads (R11).** The leg fin keeps SF_static at the 3 g limit landing load; the payload at which it just does is the landing-gear payload limit (`payload_limit_structure`). Energy method for a 1 m drop onto the leg fins (leg in series with the blade stiffness at the clamp):

$$
F_{impact} \approx m_{AUW} g \left( 1 + \sqrt{1 + \frac{2h}{\delta_{st}}} \right)
$$

The leg fin is the weak link: its breakaway notch lets go at F_break before the blade is overloaded, so a crash costs a cheap printed part.

**4f. FEA verification (CalculiX).** The chosen shell as S4 shell elements on its mid-surface, root clamped, the tip body as a rigid cluster of point masses with the right mass and inertias: the R8 static step must reproduce the beam tip deflection and the modal step its first modes within `fea_tolerance` (the shell adds section distortion, warping restraint and shear lag that the beam leaves out).

**Outputs:** `arm`, `arm_option`, `arm_trade`, `m_arm_blades`, `m_arm_sockets`, `m_motor_pods`, `m_hub_webs`, `m_plates`, `m_leg_fins`, `hub_params`, `plate_t`, `leg_params`, `L_arm`, `r_arm_root`, `delta_tip`, `f1_arm`, `SF_min`, `SF_items`, `campbell_ok`, `F_impact`, `payload_limit_structure`, `fea_report`.

## 8. Module 5 — Bernoulli gripper

M5 sizes the gripper disc, gap and blower so the lift holds the R2 payload with margin, and checks that rotor downwash does not push it off.

**5a. Radial flow in the gap.** Air enters at the centre (radius r_0) and flows outward through a gap h to the rim R_g. Mass conservation gives the radial velocity; Bernoulli with losses gives the pressure.

$$
u(r) = \frac{Q}{2\pi r h}, \qquad p(r) - p_{atm} = \tfrac{1}{2}\rho \left( u(R_g)^2 - u(r)^2 \right) + \Delta p_{visc}(r)
$$

$$
\Delta p_{visc}(r) = \frac{6 \mu Q}{\pi h^3} \ln\frac{R_g}{r}
$$

The inertial term pulls the part up (suction) and the viscous term pushes it away; at small gaps viscosity wins, which creates the stable floating gap. The lift is the net pressure integrated over the disc, minus the stagnation push in the inlet zone:

$$
F_{lift} = -\int_{r_0}^{R_g} \left( p(r) - p_{atm} \right) 2\pi r \, dr \; - \; F_{jet}
$$

- Plot F_lift vs h for several flow rates Q: the curve has a stable equilibrium where dF/dh < 0, which is why the part floats instead of touching.
- Pick the operating gap h* (expected 0.1–0.5 mm) and check stiffness dF/dh so the part stays put when the drone accelerates.

**5b. Required lift.**

$$
F_{required} = SF_g \, m_{payload} \, (g + a_{z,max}), \qquad SF_g = 2
$$

a_z,max comes from M6 (vertical acceleration during climb and pickup).

**5c. Lateral hold.** Bernoulli force is vertical only. Lateral acceleration a_xy from M6 must be held by rim friction pads or a low lip: F_lat = m_payload × a_xy, checked against the pad friction at the operating suction.

**5d. Blower selection.** Required flow Q and pressure Δp_blower = losses in the duct + inlet + gap. Match against fan curves in `blowers.csv` (centrifugal blowers and small EDFs); the operating point is where the system curve crosses the fan curve. Blower electrical power feeds back to M2 endurance (R4).

**5e. Downwash interaction.** Use the induced-velocity field from M2 BEMT (and CFD case 3 from M3) to find the downward air speed at the gripper location. Add its dynamic pressure on the payload's top-exposed area as an extra downward load:

$$
F_{downwash} = \tfrac{1}{2} \rho V_{d}^2 C_D A_{exposed}
$$

If it exceeds 20 % of F_lift, move the gripper deeper under the body or add a shroud skirt.

**5f. Alternative: vortex gripper.** Same module, second model: a rotating impeller in a cup makes a forced-vortex pressure drop Δp = ½ ρ (ω R)². Compare lift per watt with the Bernoulli blower design and keep the better one.

**Outputs:** `R_g`, `h_star`, `Q_blower`, `dp_blower`, `F_lift(h)`, `blower_id`, `P_blower`, `F_downwash`, `gripper_type`.

## 9. Module 6 — Flight dynamics and control

M6 simulates the computed drone in 6-DOF to prove it can hover, cruise, hold position in wind (R12) and survive the payload pickup, before anything is printed.

**6a. Rigid-body model.** Mass and inertia from M1, thrust and torque maps from M2, drag from M3, gripper force from M5.

$$
m \dot{\mathbf{v}} = \mathbf{R}(\mathbf{q}) \begin{bmatrix} 0 \\ 0 \\ \sum T_i \end{bmatrix} - m g \hat{\mathbf{z}} + \mathbf{F}_{drag} + \mathbf{F}_{payload}
$$

$$
\mathbf{I} \dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times \mathbf{I} \boldsymbol{\omega} = \boldsymbol{\tau}_{rotors} + \boldsymbol{\tau}_{drag}
$$

- Quaternion attitude, RK4 integration at 1 kHz.
- Motor dynamics as a first-order lag with time constant from the motor + prop inertia.
- Mixer for quad X; motor saturation at 0 and 100 %.

**6b. Controller design.**

- Cascaded PID (rate → attitude → velocity → position), the same structure as PX4/ArduPilot so gains transfer to the real FC.
- LQR on the linearised hover model as a benchmark; compare step response, overshoot and control effort.
- Gain margin ≥ 6 dB and phase margin ≥ 45° on the rate loop, from the linear model.

**6b-ref. Ideas adopted from ANKA V2** ([source](https://engrprogrammer-shop.fourthwall.com/en-usd/products/quadcopter-pick-and-place-drone-with-vacuum-gripper-in-matlab-simscape-multibody)), a MATLAB Simscape Multibody model of a pick-and-place quadcopter with a vacuum gripper:

- **SO(3) geometric attitude control** in the cascade (position PID → desired attitude → SO(3) attitude → rotor speed). Add it as a third controller beside PID and LQR, and compare at large tilt angles where Euler-angle PID degrades.
- **Payload feed-forward:** add the payload mass to the thrust command the moment the gripper turns on. Directly reduces the altitude dip in the pickup scenario.
- **Minimum-jerk trajectories** with a 25° tilt limit, and **integrators that run only in the air**, to avoid wind-up on the ground.
- **Gripper as equal and opposite forces** on drone and payload, with grasp when the pad is close. M6 replaces their simple attach rule with the F_lift(h) curve from M5.
- **Contact forces** for legs on ground and payload on table, so take-off, landing and pickup are simulated, not assumed.
- **Mass and inertia from CAD** (theirs: 1.126 kg), the same idea as the M7 → M1 loop.
- **New scenario: full pick-and-place mission** (take off, fly to the payload, descend, grip, carry about 2 m, release, return, land), modelled on their 29 s mission.

Limits: it is a paid product ($9), it needs Simulink, Simscape and Simscape Multibody, and its vacuum gripper is an idealised attach/release rule, not Bernoulli flow physics. KESTREL-B stays in Python; if Da-Yeh's MATLAB licence includes Simscape Multibody, ANKA V2 can serve as an independent benchmark for M6 by flying the same mission in both tools.

**6c. Scenarios.**

| Scenario | What it checks | Pass criterion |
|---|---|---|
| Hover, no wind | Trim throttle, power | Throttle within R6 |
| Step in 8 m/s wind + Dryden turbulence | Position hold | Error ≤ 0.5 m |
| Cruise 10 m/s | Tilt, power vs M3 | Within 10 % of M3 |
| Payload pickup (step mass + CG shift) | Altitude dip, attitude kick | Dip ≤ 0.1 m, tilt ≤ 5° |
| Payload release | Climb transient | No overshoot > 0.2 m |
| One motor at 70 % | Control authority margin | Stays controllable |

**6d. Feedback to other modules.** Peak vertical and lateral accelerations go back to M5 (gripper lift and lateral hold). Peak motor current goes back to M2 (ESC and battery C-rating).

**Outputs:** `pid_gains`, `margins`, `a_z_max`, `a_xy_max`, `scenario_results`, flight-log CSVs in the same format as a real FC log so later test flights can be overlaid.

## 10. Module 7 — Parametric CAD in FreeCAD

M7 writes a FreeCAD macro from `design_state.json`, so the CAD always matches the latest calculation and can be rebuilt in seconds after any change.

**How it works**

1. `kestrel/m7_cad/generate.py` reads `design_state.json` and fills a Jinja2 template of the macro (`templates/kestrel_b.FCMacro.j2`).
2. The macro creates a FreeCAD Spreadsheet named `Params` with every value and alias, then builds each part with expressions that point at the spreadsheet. A change in the spreadsheet updates the model even without re-running Python.
3. It runs headless with `freecadcmd` in CI, so a broken geometry fails the pipeline.

**Parts and how each is built**

| Part | Method | Driven by |
|---|---|---|
| Blade arm × 4 | Tapered hollow NACA 00xx shell: outer and wall-offset inner sections lofted root to tip, chord vertical | M4 `arm` |
| Root socket × 4 | Printed sleeve over the blade root with an upper and a lower tab, 2 bolts to the plates | M4 `arm` (socket) |
| Hub box webs × 4 | Plates on the box sides, each facing one arm | M4 `hub_params` |
| Motor pod × 4 | Printed floor under the motor and a tip sleeve over the blade end | M2 motor diameter, M4 `arm` (pod) |
| Leg fin × 4 | NACA 00xx fin extruded down from a saddle clamp around the blade, with breakaway notch | M4 `leg_params` |
| Top and base plates | Octagonal laminate (box flanges) with the socket bolt holes | M4 `plate_t`, layout plate outline |
| Gripper fairing + disc | Revolved profile, inlet channel, rim pads | M5 `R_g`, `h_star`, blower size |
| Reference bodies | Prop disks (swept volume), battery (pack with rounded edges, on a pad one bolt head high), FC, payload | M1, M2 catalog dimensions |
| Motors (detail, FreeCAD) | Base with 4 threaded M3 holes on the catalog bolt circle, bearing tube, slotted stator (catalog slots), one coil per tooth, bell with magnets (catalog poles), prop seat and shaft | M2 catalog envelope (bell and stator diameter, stator height, total height, slots, poles) split by the `motor_*` ratios of `kestrel/m7_cad/params.py` |
| Props (detail, FreeCAD) | Hub with shaft bore and the blades lofted through M2's BEMT sections (planform chord, twist atan(pitch / 2 pi r), NACA 4410), CW or CCW per arm as the M6 mixer | M2 `prop_D`, `prop_pitch`, `prop_hub_d`, `prop_blades` |
| Fasteners (FreeCAD) | M3 socket cap screws and nuts of the root sockets (through both plates), M3 screws from under the pod floor into the motor base (spot-faced) | `frame.bolt_d`, `bolt_head_h`, `nut_h` (ISO 4762 / 4032) |

**Outputs**

- `outputs/cad/kestrel_b.FCStd` (full parametric model)
- `kestrel_b_assembly.step` for M4 FEA and design review
- One STL per printed part for slicing, plus a combined STL for M3 CFD meshing
- Mass properties of every solid fed back to M1 (closing the mass loop with real geometry)
- 2D drawings of the plates and the blade arm for cutting or ordering

**Rule for Claude Code:** never edit the generated macro by hand. Change the template or the calculation, then regenerate.

## 11. Module 8 — Verification, report and physical tests

M8 checks every requirement against the computed values, writes one design report, and lists the bench and flight tests that confirm the numbers on real hardware.

**Automated checks (****`kestrel/m8_verify`****)**

- A requirements matrix: R1–R12, target, computed value, margin, pass/fail, source module.
- Cross-method agreement: momentum vs BEMT, beam vs FEA, drag build-up vs CFD, analytic gripper vs bench data once available. Flag any disagreement above the tolerance set for that pair.
- Payload capacity (`payload.py`): the heaviest payload the finished design can pick up and carry, limit by limit (gripper R2, thrust-to-weight R5, endurance R4 with M2's operating point, frame strength at SF_static, landing gear at 3 g); the smallest governs.
- Sensitivity study: ±10 % on key inputs (AUW, prop efficiency, C_D, E of the arm material) and the effect on endurance and margins, shown as a tornado chart.
- Report built as Markdown + PDF with all plots, in English, MATLAB-style figures.

**Physical test plan (after the build)**

| Test | Equipment | Compares against |
|---|---|---|
| Thrust stand, one motor + prop | Load cell, wattmeter, tachometer | M2 thrust, power, RPM maps |
| Arm blockage | Thrust stand with and without a blade arm under the prop | M3 arm download |
| Arm stiffness | Hanging weights + dial gauge at the tip | M4 deflection |
| Tap test | Phone accelerometer or IMU, FFT | M4 first natural frequency |
| Gripper bench | Load cell, feeler gauges, flow meter | M5 lift vs gap, flow |
| Mass and CG | Scale, hanging test | M1 |
| Tethered hover | Flight log | M6 trim, M2 power |
| Free flight + pickup | Flight log | M6 scenarios |

Each test result goes into `outputs/test_data/` and the verification report shows calculation and measurement on the same plot. Where they disagree, the model is corrected, not the data.

## 12. Build order and Claude Code workflow

Build one phase per Claude Code session, and do not start the next phase until the current one passes its gate.

**Phases and gates**

1. **Phase 0 — Setup.** Repo skeleton, `pyproject.toml`, pydantic parameter schema, units helper, plotting style, CI with pytest. Gate: `pytest` green on an empty pipeline.
2. **Phase 1 — Requirements + catalog.** Fill `requirements.yaml`, `materials.yaml` and the catalog CSVs with real parts you can buy in Taiwan. Gate: every catalog row has a source link.
3. **Phase 2 — M1 + M2.** Mass budget and propulsion, first convergence loop. Gate: momentum and BEMT agree within 15 % on hover power; one Pareto-best combination chosen.
4. **Phase 3 — M4 beam + M5 analytic.** Tube selection and gripper curves. Gate: R8, R9, R2 pass on paper.
5. **Phase 4 — M3 analytic + optimiser.** Blade-arm segment aero and hub body. Gate: drag build-up done, arm download plotted.
6. **Phase 5 — M7 CAD.** Headless FreeCAD build from `design_state.json`. Gate: STEP and STL export with no errors; CAD mass within 5 % of M1.
7. **Phase 6 — CFD + FEA.** OpenFOAM and CalculiX cases on the CAD. Gate: cross-method agreement within tolerance.
8. **Phase 7 — M6 simulation.** 6-DOF and all scenarios. Gate: all scenario criteria pass.
9. **Phase 8 — M8 report, then build and test.** Gate: requirements matrix all green, then the physical test plan.

**Suggested ****`CLAUDE.md`**

```markdown
# KESTREL-B — rules for Claude Code

## Project
Calculation-driven aerodynamic quadcopter (500 mm class) with a Bernoulli gripper.
Plan: see docs/PLAN.md (export of the KESTREL-B planning doc).

## Hard rules
- Every dimension comes from a calculation. Never hard-code a geometry number in CAD code.
- Single source of truth: outputs/design_state.json (values + unit + source module + iteration).
- Every equation gets a pytest with a hand-calculated reference value before it is used.
- SI units internally (m, kg, s, N, Pa, W). Convert to mm only at the CAD boundary.
- All code comments, plots, and reports in English. Plots MATLAB-style
  (white background, grid on, boxed axes, labelled units).
- Never edit generated files (FreeCAD macros, CFD/FEA inputs). Change the template or the model.
- When two methods disagree beyond tolerance, stop and report; do not tune numbers to match.

## Commands
- pip install -e .[dev]
- pytest
- python scripts/run_pipeline.py --until m2
- freecadcmd outputs/cad/kestrel_b.FCMacro

## Current phase
Phase 0 — setup (update this line each session)
```

**Starter prompts**

- Phase 0: "Read CLAUDE.md and docs/PLAN.md. Set up Phase 0: repo skeleton, pydantic schema for requirements and design_state, units helper, MATLAB-style plot module, pytest CI. Stop at the gate."
- Phase 2: "Implement M1 and M2 as in PLAN sections 4–5. Start with tests from hand calculations, then the code, then the convergence loop. Show me the Pareto plot and the chosen combination."
- Phase 5: "Implement M7: Jinja2 template for the FreeCAD macro with a Params spreadsheet, headless build with freecadcmd, STEP + STL export, and mass feedback to M1."

## 13. Risks, assumptions and open questions

The biggest technical risk is the gripper: rotor downwash and a low-pressure blower may not give enough lift, so M5 is built early (Phase 3) to fail fast.

**Risks**

| Risk | Effect | Mitigation |
|---|---|---|
| Blower too weak at drone-legal mass | R2 fails | Vortex gripper option (5f); shroud skirt; smaller payload target |
| Downwash pushes payload off | Dropped part in flight | CFD case 3 early; gripper deeper under body |
| A bare X frame has more body drag than a faired one | Lower cruise endurance | M4 J weighs cruise drag and hover download against mass with the M3 marginal power costs; the blade arms meet the rotor stream edge-on |
| Printed parts creep in sun or near motors | Loose root sockets, warped pods | PA-CF or PETG only, never PLA; creep knock-down in M4 |
| Catalog data wrong or missing | Bad selection | Thrust-stand tests early; source link per row |
| CFD and FEA setup time | Schedule slip | Analytic models first; CFD/FEA only verify, never block early phases |
| Arm resonance with rotor | IMU noise, fatigue | Campbell diagram in M4; soft-mounted FC |

**Assumptions to confirm**

- Sea-level standard air (ρ = 1.225 kg/m³); Changhua summer temperatures may need a hot-day case.
- Two-blade props; three-blade would change BEMT inputs and blade-pass frequency.
- Flight controller is your own PCB running PX4 or ArduPilot, so PID structure in M6 matches.

**Open questions for you**

- Which payload exactly: a 4-inch wafer dummy (CD/acrylic), paper, or something else, and its mass?
- Which 3D printer and bed size, and can it print PA-CF (hardened nozzle, enclosure)?
- Budget ceiling for carbon parts, motors and battery?
- Access to a load cell / thrust stand at Da-Yeh, or build one in Phase 1?
- Can you run OpenFOAM and CalculiX on your laptop, or use a lab machine?
- Is flight legal at your test site under Taiwan's drone rules for a 2 kg aircraft (registration, licence)?

## 14. References

| Reference | Type | Used in | Why |
|---|---|---|---|
| [ANKA V2: Quadcopter Pick-and-Place Drone with Vacuum Gripper](https://engrprogrammer-shop.fourthwall.com/en-usd/products/quadcopter-pick-and-place-drone-with-vacuum-gripper-in-matlab-simscape-multibody) (Engr Programmer) | MATLAB Simscape Multibody model, paid | M6, M1 | SO(3) control, payload feed-forward, minimum-jerk mission, contact model, CAD-derived inertia |
