# Continue KESTREL-B on a Windows PC

The pipeline was developed and tested on Linux (the cloud container). On Windows the same commands
should work once the tool paths below are set; where a path or a tool call fails, fix it in the code
(or ask Claude Code to) rather than editing generated files.

## Tools

| tool | used for | notes |
|---|---|---|
| Git | clone the repository | enable long paths (deep `outputs/` folders) |
| Python 3.10–3.12 | the pipeline (`kestrel`), tests | `pip install -e ".[dev,aero]"` |
| FreeCAD 1.0 or later (≥ 0.21) | 3-D solids, STEP/STL, renders | `freecadcmd.exe` for the build, `freecad.exe` for renders |
| KiCad 9 | PDB and FC boards | `kicad-cli.exe`, KiCad's own `python.exe` (has `pcbnew`), its libraries |
| Java 25 + Freerouting 2.6 jar | routing the boards | jar outside git, path in `FREEROUTING_JAR` |
| Claude Code + AutoCAD MCP Pro plugin | 2-D drawings (DXF) | headless `ezdxf` backend works without AutoCAD; live AutoCAD over COM if installed |
| OpenFOAM (optional, WSL2 Ubuntu) | CFD cases written by M3 | `outputs/cfd_results/*/coarse/Allrun` |

## Clone and install (PowerShell)

```powershell
git config --global core.longpaths true
cd $HOME\Documents
git clone --branch claude/eloquent-thompson-m3na3o https://github.com/Abyybeast/KESTREL-B-a-Calculation-Driven-Aerodynamic-Drone-with-Bernoulli-Gripper.git kestrel-b
cd kestrel-b
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,aero]"
```

If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Tool paths (PowerShell, per session; adjust the version folders)

```powershell
$env:KESTREL_FREECADCMD = "C:\Program Files\FreeCAD 1.0\bin\freecadcmd.exe"
$env:KESTREL_CCX = "C:\Program Files\FreeCAD 1.0\bin\ccx.exe"      # CalculiX shipped with FreeCAD (M4 FEA check)
$env:KICAD_CLI = "C:\Program Files\KiCad\9.0\bin\kicad-cli.exe"
$env:KICAD_PYTHON = "C:\Program Files\KiCad\9.0\bin\python.exe"
$env:KICAD9_SYMBOL_DIR = "C:\Program Files\KiCad\9.0\share\kicad\symbols"
$env:KICAD9_FOOTPRINT_DIR = "C:\Program Files\KiCad\9.0\share\kicad\footprints"
$env:KICAD9_3DMODEL_DIR = "C:\Program Files\KiCad\9.0\share\kicad\3dmodels"
$env:FREEROUTING_JAR = "$HOME\tools\freerouting-2.6.0.jar"
$env:PYTHONIOENCODING = "utf-8"
```

FreeCAD installed for one user lives under `$env:LOCALAPPDATA\Programs\FreeCAD 1.0\bin`. Without
`FREEROUTING_JAR` the build looks for `$HOME\.cache\kestrel\freerouting\freerouting.jar`; the jar is the
`freerouting-2.6.0.jar` asset of the official GitHub release (check its SHA-256 against the release page).
Java 25 (for example Eclipse Temurin JRE 25) must be the `java` on the `PATH`.

What was fixed for Windows (so it is not fixed twice): the generated FreeCAD macro writes next to itself
instead of to the Linux path it was generated on; subprocess output and reports are read as UTF-8, not
the cp1252 code page; plots are written again when a virus scanner holds the PNG for a moment;
`render_freecad.py` runs inside `freecad.exe` (no `xvfb-run`); the PDF report finds Chrome or Edge in the
usual install folders; `kicad_board.py` and `kicad_route.py` call `wx.DisableAsserts()`, because a wx assert
about the date stamp of the DRC report otherwise opens a dialog that hangs the headless KiCad run.

## Commands

| step | command |
|---|---|
| tests | `pytest` |
| full design loop (M1–M7 until settled, then M9, M8; builds the FreeCAD model when `KESTREL_FREECADCMD` is set) | `python scripts/run_pipeline.py` |
| rebuild the solids only | `& $env:KESTREL_FREECADCMD outputs\cad\kestrel_b.FCMacro` |
| FreeCAD renders to `outputs/renders/` | `& "C:\Program Files\FreeCAD 1.0\bin\freecad.exe" scripts\render_freecad.py` |
| boards (schematic, PCB, routing, ERC/DRC, Gerbers when complete) | `python scripts/build_pcb.py` (one board: `--board fc`; longer routing: `--route-timeout 3600`) |
| plate section for the drawing | `& $env:KESTREL_FREECADCMD scripts\drawings\plate_extract.py` then `python scripts\drawings\plate_layout.py` |
| web preview | `python scripts/export_preview.py` then `python -m http.server -d outputs/preview 8000` |

## Open work

- FC board: fully routed (0 unrouted, ERC 0), but DRC keeps 4 hole-clearance errors inside the J1 USB-C
  footprint (NPTH peg to pad 0.194 mm against the 0.25 mm board rule); no FC Gerbers until that is settled
  (fab-house limit with a source, another connector, or a USB header). PDB is complete with Gerbers.
- 2-D drawings in `outputs/drawings/` (see its README): add the blade-arm section and socket drawings.
- CFD case 1 (vehicle at cruise) and case 2 (blade section in the slipstream) are written, not run.
- Physical tests of PLAN §11; confirm the provisional targets (PLAN §1).
