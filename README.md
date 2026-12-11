# KESTREL-B — Calculation-Driven Aerodynamic Drone with Bernoulli Gripper

KESTREL-B is a 500 mm-class quadcopter in which every dimension of the frame, fairing and gripper
comes out of a calculation, not a guess. The name joins the kestrel, a bird that hovers almost
motionless while it picks its target, with B for Bernoulli, the non-contact gripper it carries.

The plan is in [docs/PLAN.md](docs/PLAN.md); the data contract between modules is in
[docs/INTERFACES.md](docs/INTERFACES.md).

## Demo video

![KESTREL-B demo preview](media/demo_video/preview.gif)

[Full demo (84.7 s, MP4)](media/demo_video/KESTREL-B_demo.mp4) · [5 s teaser](media/demo_video/KESTREL-B_demo_cuplikan_5detik.mp4).
The video, its Blender/ffmpeg program and the sources of every number on screen are in
[media/demo_video/](media/demo_video/). By Afif Cahya Kautsar.

## How it works

Nine modules read and write one file, `outputs/design_state.json` (every value with its unit,
source module and iteration). M1–M7 repeat until the all-up mass changes by less than 1 %; then M9
sizes the electronics and M8 verifies the whole design.

| Module | Computes | Main methods |
|---|---|---|
| `m1_mass` | AUW, CG, inertia tensor | part list, parallel-axis theorem; CAD masses when M7 has run |
| `m2_propulsion` | prop × motor × battery choice | momentum theory, BEMT with NeuralFoil polars, motor circuit, battery sag + Peukert, Pareto search over the catalog |
| `m3_aero` | lens-dome canopy, truss arm aero, drag, P(V) | lens dome (oblate spheroid) sized to hold the hub box and battery between the prop disks at the least drag-power + mass cost, Hoerner drag, member-by-member truss download and drag, trimmed forward flight with edgewise BEMT; OpenFOAM case writer |
| `m4_structure` | truss arms, hub box girder, canopy ribs, legs | tri-chord truss arms (three ways to build them compared), fully stressed design, direct-stiffness modes and Campbell, box girder, latitude ring ribs, energy-method drop; CalculiX cross-check |
| `m5_gripper` | disc, inlet, gap, blower | radial-flow Bernoulli model (closed form), fan/system operating point, stability branch, vortex-gripper alternative |
| `m6_dynamics` | controller, scenarios | 6-DOF with rotor lag, Dryden turbulence, payload contact; loop shaping, 9 mission scenarios |
| `m7_cad` | FreeCAD macro, preview mesh | Jinja2 macro with a Params spreadsheet, STEP/STL export, CAD masses back to M1 |
| `m9_electronics` | power/gripper board (PDB), PX4 flight controller | IPC-2221 conductors, shunt + INA240 sensing, LMR33630 buck (L, C_in, C_out), P-MOSFET gripper switch, fuse, LDO thermal, crystal and I2C sizing, footprint placement for the board outlines; KiCad 9 schematic + PCB through `scripts/build_pcb.py` |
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
(re-run M9 and M8 on the saved design state).

Pack the results into a static, MATLAB-style web preview (rotatable 3-D assembly, the 6-DOF
pick-and-place mission, requirements, cross-checks and every plot) in `outputs/preview/`:

```bash
python scripts/export_preview.py
```

```bash
python -m http.server -d outputs/preview 8000
```

Build the KiCad 9 projects of both boards (schematic, placed PCB with pours, ERC/DRC, PDF/SVG,
3-D renders and a STEP model per board) in `outputs/pcb/`; needs KiCad 9 (`kicad-cli` and a Python
with `pcbnew`). With Java 25 and the Freerouting 2.x jar (kept outside git: `FREEROUTING_JAR`, else
`~/.cache/kestrel/freerouting/freerouting.jar`) it also routes the copper headless with the M9 net
classes, imports the session, refills the zones and runs the DRC again (`--no-route` skips this).
Gerber, drill, placement and BOM files go to `outputs/pcb/<board>/gerbers/` only for a board with
every connection routed and no DRC errors. The power board is there (0 unrouted, 0 DRC errors, 0 ERC
errors; the battery nets GND, VBAT, VBAT_IN are carried by copper pours tied to their pads with vias).
The flight controller is not yet: the last Freerouting run timed out with 3 connections unrouted.
`outputs/pcb/build_report.json` lists what is open.

```bash
python scripts/build_pcb.py
```

Build the solids where FreeCAD is installed:

```bash
freecadcmd outputs/cad/kestrel_b.FCMacro
```

Shaded renders made by FreeCAD's own 3-D view from that build (iso, x-ray, top, below, side and one
arm) go to `outputs/renders/`; this needs the FreeCAD GUI (on a headless Linux box run it under
`xvfb-run -a`):

```bash
freecad scripts/render_freecad.py
```

The macro also imports the two KiCad board STEP models and stacks them between the frame plates on
M3 spacers (`pcb_stack` in the design state). 2-D manufacturing drawings (DXF, PDF, PNG) are in
`outputs/drawings/`, drawn with AutoCAD MCP from the FreeCAD and KiCad geometry; each folder holds a
`manifest.json` and an `acceptance.md` with every dimension measured on the delivered DXF against the
value in the design files (see `outputs/drawings/README.md`).

## Catalog

`config/catalog/*.csv` lists real parts (T-Motor, SunnySky, APC, Master Airscrew, Tattu, CNHL, Molicel,
Delta, Sunon, Wonsmart, Easy Composites, Rock West, Holybro, Matek, Hobbywing) with a
`source_url` and `data_status` per row (`datasheet` or `derived`; see the `notes` column).
Prices are as listed by the shops when the catalog was compiled; check availability in Taiwan
before buying. `tests/data/catalog_min/` is a synthetic fixture for the tests only.

## Requirements

Targets R1–R12 live in `config/requirements.yaml` and are still provisional (PLAN §1).
