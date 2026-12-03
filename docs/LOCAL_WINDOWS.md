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
$env:KICAD_CLI = "C:\Program Files\KiCad\9.0\bin\kicad-cli.exe"
$env:KICAD_PYTHON = "C:\Program Files\KiCad\9.0\bin\python.exe"
$env:KICAD9_SYMBOL_DIR = "C:\Program Files\KiCad\9.0\share\kicad\symbols"
$env:KICAD9_FOOTPRINT_DIR = "C:\Program Files\KiCad\9.0\share\kicad\footprints"
$env:FREEROUTING_JAR = "$HOME\tools\freerouting-2.6.0.jar"
```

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

- FC board: 3 connections unrouted after the last Freerouting run; no FC Gerbers yet (PDB is complete).
- 2-D drawings in `outputs/drawings/` are snapshots of an earlier frame (see its README): redraw the
  base/top plate and the board outlines for the current design with the AutoCAD MCP plugin, and add the
  truss arm and dome drawings.
- CFD case 1 (dome + arms, cruise) and case 2 (member in the slipstream) are written, not run.
- Physical tests of PLAN §11; confirm the provisional targets (PLAN §1).
