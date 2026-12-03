# Acceptance report

Status: **pass** - accepted: **yes**

| required | pass | fail | unknown | unsupported | ambiguous |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 0 | 0 | 0 | 0 |

| id | quantity | target | measured | delta | basis | status | handles | source |
|---|---|---|---:|---:|---|---|---|---|
| D1 | diameter | 3.2 mm | 3.2 | +0 | verification_epsilon | pass | 44 | document=outputs/pcb/pcb_params.json, label=boards.hole_d = 0.0032 m (M3 clearance) |
| E1 | distance | 2.7 mm | 2.7 | -4.44089e-15 | verification_epsilon | pass | 43, 44 | document=outputs/pcb/pcb_params.json, label=(side - stack_pattern) / 2 = (35.9 - 30.5) / 2 |
| N1 | count | exactly 4 | 4 | +0 | verification_epsilon | pass | 44, 47, 4A, 4D | document=kestrel/m9_electronics/boards.py, label=4 stack holes (MountingHole_3.2mm_M3) |
| P1 | distance | 30.5 mm | 30.5 | +0 | verification_epsilon | pass | 44, 47 | document=outputs/pcb/pcb_params.json, label=boards.stack_pattern = 0.0305 m |
| P2 | distance | 30.5 mm | 30.5 | +1.42109e-14 | verification_epsilon | pass | 44, 4A | document=outputs/pcb/pcb_params.json, label=boards.stack_pattern = 0.0305 m |
| T1 | distance | 1.6 mm | 1.6 | -5.77316e-15 | verification_epsilon | pass | 50, 52 | document=outputs/pcb/pcb_params.json, label=boards.fab.thickness = 1.6e-3 m |
| W1 | distance | 35.9 mm | 35.9 | +7.10543e-15 | verification_epsilon | pass | 3F, 42 | document=outputs/pcb/pcb_params.json, label=boards.pdb_side = boards.fc_side = 0.0359 m (M9 placement) |
| W2 | distance | 35.9 mm | 35.9 | +0 | verification_epsilon | pass | 41, 43 | document=outputs/pcb/pcb_params.json, label=boards.pdb_side = boards.fc_side = 0.0359 m (square board) |
