# 2-D drawings

Manufacturing drawings of the flat parts, drawn with the AutoCAD MCP Pro plugin from the geometry that
FreeCAD (frame) and KiCad (boards) built. `pcb_outline/` was drawn on the headless `ezdxf` backend;
`base_top_plate/` (rev B) was drawn in live AutoCAD 2026 over COM. Each folder is one delivery:

| file | content |
|---|---|
| `drawing.dxf` | the drawing (DXF R2010, mm, ISO layers) |
| `drawing.pdf`, `preview.png` | plot of the A3 sheet (`base_top_plate/`: plotted from the delivered `drawing.dxf` by `scripts/drawings/plot_sheet.py`, hashes in `plot.json`) |
| `acceptance.md`, `acceptance.json` | every required dimension **measured on the delivered DXF** against its value in the design files |
| `manifest.json`, `validation.json` | hashes, export parity (DXF read back and compared), drafting critique |

| folder | part | source of the geometry | requirements |
|---|---|---|---|
| `base_top_plate/` (KB-STR-001) | base plate and top plate (the same CF plate, 2 per drone) | section of the `base_plate` solid in `outputs/cad/kestrel_b.FCStd` | `base_top_plate_requirements.json` |
| `pcb_outline/` | outline and stack holes of the PDB and the FC (both 35.9 mm square) | `outputs/pcb/pcb_params.json` (M9) | `pcb_outline_requirements.json` |

Every requirement passes on the delivered DXF: base_top_plate 15/15 (outline 76.205296 mm, across flats
87.4 mm, t = 1 mm, 12 holes of 3.2 mm, bolt and stack-pattern spacings), pcb_outline as in its own
`acceptance.md`. DXF export parity is ok for both. The pcb_outline delivery has a drafting score of 100.
The base_top_plate manifest says `failed_validation`: in the live AutoCAD session the plugin's full-drawing
scan stopped on a COM error, so the drafting critique did not run on the final sheet (score 0 means "not
checked", not "bad"). Before the last change the critique reported 0 issues; the last change only moved four
dimension lines out of the plan view, and every dimension's text was then checked against its measured
value on the DXF (no overrides).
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
4. `python scripts/drawings/plot_sheet.py outputs/drawings/base_top_plate --sheet A3` plots the delivered
   DXF at 1:1 (the A3 frame is drawn in model space from the origin). It needs `ezdxf`. Its renderer can
   run two MTEXT paragraphs together in the notes; the DXF itself has the paragraph break.

The outline is the octagon of `kestrel.m1_mass.layout.plate_outline`: the section is made of straight edges
only, so it is drawn as exact line segments, and every pair of opposite edges that faces the arms gets an
across-flats requirement against `2 x plate_half_side`. The STEP model stays the master for the outline.

## Limits (read before using a drawing)

- **DXF, not DWG.** Both deliveries are DXF (R2018 for the plate, written by AutoCAD's export); AutoCAD,
  DraftSight and LibreCAD open it directly.
- **Snapshots.** The pipeline does not redraw these drawings. They match the design state of this
  commit: plate octagon in a 76.205296 mm square box, 87.4 mm across flats, t = 1 mm, 12 holes of 3.2 mm; boards 35.9 mm square on the 30.5 mm stack pattern. After a design change, run
  the two scripts again and redraw. A changed requirement target shows up in `acceptance.md`.
- **The plate drawing shows what the CAD models:** the octagonal outline, the four board-stack holes and
  the eight socket bolt holes (two per arm, on the arm axis). Battery-strap and cable holes are not in the
  CAD model, so they are not on the drawing.
- **No blade-arm drawing yet.** The blade arm is a moulded CF shell (tapered NACA 00xx section); its mould
  and the printed root socket are given by the STEP model and `cad_params.json`, not by a 2-D drawing.
- No tolerances are given: the design model does not produce them (`tolerance_policy: none`), so the
  fabricator's standard tolerances apply.
- `outputs/cad/drawing_base_plate.dxf` is a raw FreeCAD TechDraw projection written by the macro. It has
  no dimensions or title block and is not checked.
