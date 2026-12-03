# KESTREL-B — Calculation-Driven Aerodynamic Drone with Bernoulli Gripper

KESTREL-B is a 500 mm-class quadcopter in which every dimension of the frame, fairing and gripper
comes out of a calculation, not a guess. The name joins the kestrel, a bird that hovers almost
motionless while it picks its target, with B for Bernoulli, the non-contact gripper it carries.

The plan is in [docs/PLAN.md](docs/PLAN.md); the data contract between modules is in
[docs/INTERFACES.md](docs/INTERFACES.md).

## How it works

Eight modules read and write one file, `outputs/design_state.json` (every value with its unit,
source module and iteration). The chain repeats until the all-up mass changes by less than 1 %.

| Module | Computes | Main methods |
|---|---|---|
| `m1_mass` | AUW, CG, inertia tensor | part list, parallel-axis theorem; CAD masses when M7 has run |
| `m2_propulsion` | prop × motor × battery choice | momentum theory, BEMT with NeuralFoil polars, motor circuit, battery sag + Peukert, Pareto search over the catalog |
| `m3_aero` | canopy, arm fairings, drag, P(V) | body-of-revolution optimiser (SLSQP), Hoerner drag, fairing thrust-loss trade, trimmed forward flight with edgewise BEMT; OpenFOAM case writer |
| `m4_structure` | arm tube, plates, clamps, legs | beam + Rayleigh tip-mass frequency, Campbell, classical laminate theory, clamp preload, energy-method drop; CalculiX cross-check |
| `m5_gripper` | disc, inlet, gap, blower | radial-flow Bernoulli model (closed form), fan/system operating point, stability branch, vortex-gripper alternative |
| `m6_dynamics` | controller, scenarios | 6-DOF with rotor lag, Dryden turbulence, payload contact; loop shaping, 9 mission scenarios |
| `m7_cad` | FreeCAD macro, preview mesh | Jinja2 macro with a Params spreadsheet, STEP/STL export, CAD masses back to M1 |
| `m8_verify` | requirements, report | R1–R12 matrix, cross-method checks, ±10 % sensitivity, Markdown/HTML/PDF report |

## Quick start

```bash
pip install -e ".[dev,aero]"
```

```bash
pytest
```

```bash
python scripts/run_pipeline.py
```

Results: `outputs/design_state.json`, plots in `outputs/plots/`, the report in
`outputs/reports/kestrel_b_report.pdf`, the FreeCAD macro in `outputs/cad/`.

Useful options: `--until m3` (stop early), `--fast` (coarser grids), `--cfd` (also run the
OpenFOAM cases), `--no-external` (no CalculiX/OpenFOAM/FreeCAD), `--catalog DIR`, `--verify-only`
(re-run M8 on the saved design state).

Pack the results into a static, MATLAB-style web preview (rotatable 3-D assembly, the 6-DOF
pick-and-place mission, requirements, cross-checks and every plot) in `outputs/preview/`:

```bash
python scripts/export_preview.py
```

```bash
python -m http.server -d outputs/preview 8000
```

Build the solids where FreeCAD is installed:

```bash
freecadcmd outputs/cad/kestrel_b.FCMacro
```

## Catalog

`config/catalog/*.csv` lists real parts (T-Motor, SunnySky, APC, Master Airscrew, Tattu, CNHL, Molicel,
Delta, Sunon, Wonsmart, Easy Composites, Rock West, Holybro, Matek, Hobbywing) with a
`source_url` and `data_status` per row (`datasheet` or `derived`; see the `notes` column).
Prices are as listed by the shops when the catalog was compiled; check availability in Taiwan
before buying. `tests/data/catalog_min/` is a synthetic fixture for the tests only.

## Requirements

Targets R1–R12 live in `config/requirements.yaml` and are still provisional (PLAN §1).
