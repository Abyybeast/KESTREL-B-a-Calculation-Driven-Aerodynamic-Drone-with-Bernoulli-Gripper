# KESTREL-B — Calculation-Driven Aerodynamic Drone with Bernoulli Gripper

> Export of the KESTREL-B planning document (revision 17, 2026-12-03), kept in the repository so that
> the code can cite it (`PLAN §n`). The planning document remains the master; update this file when it changes.
> Implementation notes and deviations are in `docs/INTERFACES.md` and `CLAUDE.md`.

## 1. Overview and requirements

KESTREL-B is a 500 mm-class quadcopter in which every dimension of the frame, canopy and gripper comes out of a calculation, not a guess. The name joins the kestrel, a bird that hovers almost motionless while it picks its target, with B for Bernoulli, the non-contact gripper it carries.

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
| R7 | Cruise speed | 10 m/s at minimum power | Drag build-up + CFD |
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
│   ├── m3_aero/               # canopy optimiser, truss member aero, drag build-up, CFD drivers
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
    M3 -. "wheelbase for canopy" .-> M2
    M4 -. "wheelbase trade" .-> M2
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

Each part's own inertia uses primitive shapes: cylinder for motors, lumped node masses for the truss arms, box for battery, thin shell for the canopy.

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

M3 shapes the canopy, weighs the open truss arms member by member, and proves the result with CFD.

**3a. Truss arm in the rotor slipstream (hover download).** Each member is a slender body in cross-flow: only the velocity normal to its axis loads it (independence principle). With V_i(r) from M2 and the slipstream growing below the disk,

$$
V(\rho, z) = V_i(\rho) \left(1 + \frac{z}{\sqrt{z^2 + R^2}}\right), \qquad
\frac{dD}{ds} = \tfrac{1}{2} \rho_{air} |V_n|^2 \, c_{d\ell}(\alpha)
$$

- c_dℓ (drag area per length) for a rod 1.1 d; for a strip on edge 2.0 (w |sin α| + t |cos α|) + 2 C_f w |cos α|; for a NACA member c (c_d0 cos²α + 1.2 sin²α). In a vertical stream this is the classic sin³φ law of an inclined member.
- Members are cut into segments; each sees the slipstream of the rotor above it (none outside the disk or inside the first BEMT station); no shielding by the members above (conservative).
- The same member model gives the forward-flight drag of the arms; members inside the canopy wall (`r_canopy_arm`) are shielded.
- Marginal power costs dP_hover/dm, dP_cruise/dm and dP_cruise/dD (finite differences of the trim model) let M4 trade download and drag against mass.

**3b. Canopy shape — lens dome.** The canopy is an oblate spheroid about the vertical axis: a circle of radius R in plan, an ellipse R × c in every vertical section through the axis, equator at z_c. The X frame is symmetric, so the dome is too: its drag is the same for flight in every direction, and every vertical cut along the flow is a symmetric elliptic section of thickness ratio c/R. (The earlier teardrop body of revolution was dropped: it favoured one flight direction and had to be tilted to the cruise attitude.)

$$
V = \tfrac{4}{3}\pi R^2 c, \qquad S_{wet} = 2\pi R^2\left[1 + \frac{1-e^2}{e}\,\operatorname{artanh} e\right],\; e^2 = 1 - \frac{c^2}{R^2}\;(c<R), \qquad A_{front} = \pi R c
$$

$$
D_{body} = \tfrac{1}{2} \rho V^2 C_{D,body} A_{front}, \qquad C_{D,body} = C_f \left[ 1 + \frac{1.5}{(l/d)^{1.5}} + \frac{7}{(l/d)^{3}} \right] \frac{S_{wet}}{A_{front}}, \quad l = 2R,\; d = 2\sqrt{Rc}
$$

- Fit: each part of the contents (battery prism, hub box diamond) fits when its farthest plan corner at its highest or lowest level lies inside the inner skin (R − t, c − t) with the clearance added. For a radius R this gives the smallest half-height c(R) and the best equator height, so the search is one-dimensional, from the widest part to the prop-disk limit R ≤ L_wb/2 − R_prop − gap.
- Objective: cruise drag power + hover power of the shell mass, J(R) = D V + (1.5 P_hover / m_AUW) ρ_shell S_wet t. M3 widens the wheelbase in 5 mm steps when no dome fits between the disks, and sizes the dome for the wider frame M4's wheelbase trade chose (4a′) when there is one.
- Validity: the drag relation is fitted to streamlined bodies of fineness 2–10; a dome around this stack has l/d ≈ 1.0–1.5, so its drag is an extrapolation (low for a near-sphere: a sphere at Re ≈ 10⁵ has C_D ≈ 0.47). The dome sits level on the frame, so in cruise it meets the flow at −θ; its down-force and induced drag are not in the relation. CFD case 1 (at θ_cruise) is the check.

**3c. Drag build-up at cruise.** Sum every part, with interference factors:

$$
D_{total} = \sum_i \tfrac{1}{2} \rho V^2 C_{D,i} A_i (1 + IF_i) + D_{rotor,H}
$$

The rotor H-force term comes from BEMT in edgewise flow. Forward-flight power vs speed gives the minimum-power speed and the best-range speed (R7).

**3d. Tilt in cruise.** At speed V the body pitches by θ so that

$$
\tan\theta = \frac{D_{total}}{m_{AUW} g}
$$

The lens dome stays level on the frame (it is round in plan, so no single incidence suits every flight direction); in cruise it meets the flow at −θ.

**3e. CFD verification.**

- Tool: OpenFOAM (`simpleFoam`, k-ω SST), meshed with `snappyHexMesh` from the STL exported by M7.
- Case 1: canopy + arms at cruise speed and cruise tilt, rotors off → C_D, pressure map.
- Case 2: 2-D slab of the truss member with the largest download, in the slipstream speed at its position → drag per length vs the cross-flow c_dℓ of 3a.
- Case 3 (later): rotors as actuator disks (`actuationDiskSource`) to see downwash under the body where the gripper sits.
- Mesh independence on three mesh levels; accept when C_D changes by < 3 %.

**Outputs:** `canopy_params`, `r_canopy_arm`, `CD_body`, `D_total(V)`, `P_forward(V)`, `theta_cruise`, `arm_download`, `thrust_loss_arm`, `marginal_power`.

## 7. Module 4 — Structure

M4 sizes the frame like a bridge: each arm is a tapered space truss, the hub is a closed box girder and the canopy is a non-structural skin held in shape by ring ribs. Every member, joint, plate and rib comes from a calculation; the way the arms are built is itself chosen by calculation.

**4a. Truss arms (`truss.py`).** A tri-chord cantilever truss: two top chords (spacing b, from b_root at the hub to the motor bolt circle at the tip), one bottom chord at depth h (h_root at the hub, h_tip = taper × h_root), Warren diagonals in the three faces and a section strut at every station. With 9 members per bay and 3 fixed root nodes it is statically determinate (m + 9 = 3j), so member forces follow from statics alone and do not depend on member sizes.

- Analysis: direct stiffness method for a pin-jointed space truss; tip deflection by the unit-load method δ = Σ N n L / (E A); modes from the lumped-mass eigenproblem (joint masses, half of each member, motor + prop + pod at the tip).
- Load cases: k_dyn T_max with ±Q_max at the tip (strength), k_dyn T_max alone (R8), and the leg breaking load F_break / SF radial and tangential, both signs, at the leg node (the leg is the weak link, the truss must carry what it lets through).
- Member checks: strength with SF; column buckling with the Euler–Johnson curve (K = 1, pin ends); slenderness KL/r ≤ 200 in compression and 300 in tension (AISC 360-22 E2/D1 user notes); local member mode f = π/(2L²)√(EI/ρA) above R9 and outside the blade-pass band.
- Fully stressed design, then members grow along their admissible section lists for R8 (exact unit-load sensitivity) and R9 (Rayleigh sensitivity dK − ω²dM).
- Joints: socket nodes (embedment l_e = max(3d, SF N/(τ π d)), wall from the node stress), bonded gussets (overlap max(12.5 mm lap-shear coupon overlap, SF N/(2τw)); setback also from members ≥ 90° apart) or integral (printed); joint masses are part of the design; each member runs only between its two joints (its mass is ρA(L − s_a − s_b)), and where the sleeves or cheeks of its two ends meet they are counted once.

**Three ways to build the arm, chosen by calculation:**

| Option | Members | Joints |
|---|---|---|
| A | strips cut from CF plate (on edge to the rotor stream) | bonded CF gussets |
| B | PA-CF printed in one piece, NACA members turned into the rotor stream | integral; across-layer strength (knock-down 0.5) |
| C | pultruded CF rods from the catalog | bonded into printed PA-CF socket nodes |

Each option is sized over the geometry grid (bays, h_root, taper, b_root; coarse grid, then the neighbours of each option's best). The winner has the lowest mission-averaged equivalent mass

$$
J = n\,m_{arm} + m_{webs} + m_{plates} + m_{canopy}(box)
  + \frac{(1 - f)\,\frac{dP_h}{dm}\,\frac{n D_{hover}}{g} + f \,\frac{dP_c}{dD}\,(D_{arms} + D_{canopy}(box))}{(1 - f)\frac{dP_h}{dm} + f \frac{dP_c}{dm}}
$$

with f the cruise share of flight time (assumption, `cruise_fraction`). m_canopy(box) and D_canopy(box) come from the M3 canopy optimiser run on what the candidate puts inside the canopy (battery + hub box of that side and depth), cached per box size; a candidate whose box no lens dome can hold between the prop disks, at the largest wheelbase, is not feasible. The report writes the best of each option and why the winner won.

**4a′. Wheelbase.** The prop tip clearance sets the shortest frame, and at that frame the prop disks may leave the dome too little plan radius: it then has to grow tall to hold the battery and the hub box. A wider frame lengthens every arm (more mass, download and arm drag) but lets the dome grow wider and flatter (less drag). The chosen option is sized again on every wheelbase from the shortest one the dome allows (`L_wheelbase_canopy`) to `wheelbase_max` in 5 mm steps, with the same J; at each wheelbase the trade's best geometry and its grid neighbours (one step in bays, root depth, taper and root width) are tried, so a longer arm is not held to a geometry picked for a shorter one. The cheapest frame that passes is kept (`L_wheelbase_frame`); M3 sizes the dome for it in the next pass. Each row shields the arm members inboard of its own dome wall.

**4b. Natural frequency vs rotor speed.** R9: f_1 ≥ 1.3 × f_rotor,max, first mode outside the blade-pass band (2 × f_rotor over the hover band); Campbell diagram of the truss modes vs rotor speed.

**4c. Hub box girder and canopy ribs (`box.py`).** The hub is a square box turned so each web faces one arm (a girder framing into a cross-girder). Its side is the larger of the board bay (30.5 mm stack boards + clearance) and the arm root (b_root + 2 node half-sizes); root nodes sit just outboard of the webs, so a wide root also means a bigger box and a shorter arm.

- Flanges (top and base plates): F = M/h_box; strength over the chord spacing; plate buckling σ_cr = 4π²E/(12(1 − ν²)) (t/a)².
- Webs: τ = V/(h_w t_w) + q, Bredt shear flow q = T/(2A) for torsion; shear buckling k_s = 5.35 + 4(h/a)².
- Bolts and lugs: bearing F/(d t), shear F/(π d²/4), printed lug thickness SF R/(d σ_br).
- Plates: octagons, one edge distance past the root nodes and the box corners.
- Canopy ribs: flat latitude rings inside the lens dome, at equal arc spacing along the meridian from pole to pole. The skin between two ribs as a clamped strip under the suction peak (σ = q s²/(2t²), w = (1 − ν²) q s⁴/(32 E t³) ≤ t) gives the spacing; ring buckling p_cr = 3EI/R³ at the equator radius gives the rib depth.

**4d. Printed parts.** Canopy shell, pods, leg fins, socket nodes and gripper fairing in PETG or PA-CF with the across-layer knock-down of 0.5.

**4e. Crash and landing loads (R11).** Energy method for a 1 m drop onto the leg fins (leg in series with the truss stiffness at the leg node):

$$
F_{impact} \approx m_{AUW} g \left( 1 + \sqrt{1 + \frac{2h}{\delta_{st}}} \right)
$$

The leg fin is the weak link: it breaks before the truss, so a crash costs a cheap printed part.

**4f. FEA verification (CalculiX).** The chosen arm twice: pin-jointed truss elements (T3D2) must reproduce the direct stiffness method (solver-chain check), and a rigid-jointed frame (B31, real sections) shows how much the bonded joints stiffen it. Modal step with the same lumped masses.

**Outputs:** `truss`, `truss_option`, `truss_trade`, `m_arm_trusses`, `hub_params`, `plate_t`, `rib_params`, `leg_params`, `delta_tip`, `f1_arm`, `SF_min`, `campbell_ok`, `F_impact`, `fea_report`.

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
| Canopy shell | Lens dome: outer spheroid (R, c) minus inner spheroid (R − t, c − t) | M3 `canopy_params` |
| Canopy ring ribs | Flat latitude rings, outer edge on the inner skin | M4 `rib_params` (rings) |
| Truss arm × 4 | One solid per member (rod, strip or NACA prism, turned to the rotor stream) and per node | M4 `truss` |
| Hub box webs × 4 | Plates on the box sides, each facing one arm | M4 `hub_params` |
| Motor pod × 4 | Revolved streamlined profile with motor seat | M2 motor diameter, bolt pattern |
| Leg fin × 4 | NACA 00xx sketch extruded down, with breakaway notch | M4 impact sizing |
| Top and base plates | Octagonal laminate (box flanges) | M4 `plate_t`, layout plate outline |
| Gripper fairing + disc | Revolved profile, inlet channel, rim pads | M5 `R_g`, `h_star`, blower size |
| Reference bodies | Motors, props (disk), battery, FC, payload | M1, M2 catalog dimensions |

**Outputs**

- `outputs/cad/kestrel_b.FCStd` (full parametric model)
- `kestrel_b_assembly.step` for M4 FEA and design review
- One STL per printed part for slicing, plus a combined STL for M3 CFD meshing
- Mass properties of every solid fed back to M1 (closing the mass loop with real geometry)
- 2D drawings of the plates and the truss arm for cutting or ordering

**Rule for Claude Code:** never edit the generated macro by hand. Change the template or the calculation, then regenerate.

## 11. Module 8 — Verification, report and physical tests

M8 checks every requirement against the computed values, writes one design report, and lists the bench and flight tests that confirm the numbers on real hardware.

**Automated checks (****`kestrel/m8_verify`****)**

- A requirements matrix: R1–R12, target, computed value, margin, pass/fail, source module.
- Cross-method agreement: momentum vs BEMT, beam vs FEA, drag build-up vs CFD, analytic gripper vs bench data once available. Flag any disagreement above the tolerance set for that pair.
- Sensitivity study: ±10 % on key inputs (AUW, prop efficiency, C_D, E of the arm material) and the effect on endurance and margins, shown as a tornado chart.
- Report built as Markdown + PDF with all plots, in English, MATLAB-style figures.

**Physical test plan (after the build)**

| Test | Equipment | Compares against |
|---|---|---|
| Thrust stand, one motor + prop | Load cell, wattmeter, tachometer | M2 thrust, power, RPM maps |
| Arm blockage | Thrust stand with and without a truss arm under the prop | M3 truss download |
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
5. **Phase 4 — M3 analytic + optimiser.** Canopy shape and truss member aero. Gate: drag build-up done, lens-dome trade J(R) plotted.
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
| An open truss has more drag than a faired tube | Lower cruise endurance | M4 J weighs cruise drag and hover download against mass with the M3 marginal power costs; option B turns NACA members into the stream |
| Printed parts creep in sun or near motors | Loose socket nodes, warped canopy | PA-CF or PETG only, never PLA; creep knock-down in M4 |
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
