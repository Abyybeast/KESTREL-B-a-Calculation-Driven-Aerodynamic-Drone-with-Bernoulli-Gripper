# 2-D drawings

Manufacturing drawings of the flat parts, drawn with the AutoCAD MCP Pro plugin (headless `ezdxf`
backend, no AutoCAD licence) from the geometry that FreeCAD (frame) and KiCad (boards) built. Each
folder is one delivery:

| file | content |
|---|---|
| `drawing.dxf` | the drawing (DXF R2010, mm, ISO layers) |
| `drawing.pdf`, `preview.png` | plot of the A3 sheet |
| `acceptance.md`, `acceptance.json` | every required dimension **measured on the delivered DXF** against its value in the design files |
| `manifest.json`, `validation.json` | hashes, export parity (DXF read back and compared), drafting critique |

| folder | part | source of the geometry | requirements |
|---|---|---|---|
| `base_top_plate/` (KB-STR-001) | base plate and top plate (the same CF plate, 2 per drone) | section of the `base_plate` solid in `outputs/cad/kestrel_b.FCStd` | `base_top_plate_requirements.json` |
| `pcb_outline/` | outline and stack holes of the PDB and the FC (both 35.9 mm square) | `outputs/pcb/pcb_params.json` (M9) | `pcb_outline_requirements.json` |

Both deliveries passed 8 of 8 measured requirements, with a drafting score of 100 and DXF parity ok.
Their targets are full precision (rounded to 1e-9 mm), so the check would show a rounding or
transcription error.

## How the plate drawing is made

1. `freecadcmd scripts/drawings/plate_extract.py` slices the FreeCAD plate solid at mid-thickness. It
   writes the outline, the hole circles, the tight bounding box and the `Params` spreadsheet values to
   `outputs/drawings/work/plate_section.json`.
2. `python scripts/drawings/plate_layout.py` places that geometry on the sheet (plan, edge and side
   views, first angle). It checks that the top and base plates have the same outline and that the
   solid thickness equals `plate_t`, then writes the requirement set to
   `outputs/drawings/work/plate_layout.json`.
3. The AutoCAD MCP session draws the entities from that file and checks the geometry against the
   requirements before any dimension is added. It then dimensions the read-back feature points, applies
   the title block, runs critique and declutter, and delivers (`drawing_deliver`). The deliver step
   measures the requirements again on the written DXF.

The free-form outline is a polyline of the FreeCAD section, simplified with a maximum chord deviation of
0.7 µm. The STEP model stays the master for the outline.

## Limits (read before using a drawing)

- **DXF, not DWG.** The headless backend writes DXF; AutoCAD, DraftSight and LibreCAD open it directly.
- **Snapshots.** The pipeline does not redraw these drawings. They match the design state of this
  commit: plate L = 221.627 mm, W = 96.006 mm, t = 1 mm; boards 35.9 mm square on the 30.5 mm stack
  pattern. After a design change, run the two scripts again and redraw. A changed requirement target
  shows up in `acceptance.md`.
- **The plate drawing shows only what the CAD models.** That is the outline and the four board-stack
  holes. The arm-clamp, canopy and battery-strap holes are not in the CAD model yet, so they are not on
  the drawing.
- **No arm-clamp drawing yet.** In the current CAD the clamp bosses are full-height boxes that touch the
  ring along a line, so each clamp is 3 separate solids. The CAD mass is also 141 g against a sizing
  estimate of 59 g (cross-check `arm clamps, CAD vs sizing` fails). The clamp must be fixed in M7
  before a drawing of it means anything.
- No tolerances are given: the design model does not produce them (`tolerance_policy: none`), so the
  fabricator's standard tolerances apply.
- `outputs/cad/drawing_base_plate.dxf` and `drawing_arm_clamp.dxf` are raw FreeCAD TechDraw projections
  written by the macro. They have no dimensions or title block and are not checked.
