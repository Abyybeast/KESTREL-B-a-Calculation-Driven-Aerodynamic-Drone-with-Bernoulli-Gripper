# Acceptance report

Status: **pass** - accepted: **yes**

| required | pass | fail | unknown | unsupported | ambiguous |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 0 | 0 | 0 | 0 |

| id | quantity | target | measured | delta | basis | status | handles | source |
|---|---|---|---:|---:|---|---|---|---|
| D1 | diameter | 3.2 mm | 3.2 | +0 | verification_epsilon | pass | 40 | document=outputs/cad/cad_params.json, label=stack_hole_d (M9 board stack, M3 clearance) |
| L1 | distance | 221.627 mm | 221.627 | +9.99989e-10 | verification_epsilon | pass | 46, 47 | document=outputs/cad/kestrel_b.FCStd, label=base_plate solid, optimal bounding box, x extent |
| N1 | count | exactly 4 | 4 | +0 | verification_epsilon | pass | 40, 41, 42, 43 | document=kestrel/m7_cad/templates/kestrel_b.FCMacro.j2, label=stack_holes(): four holes of the board stack |
| P1 | distance | 30.5 mm | 30.5 | -2.68294e-10 | verification_epsilon | pass | 40, 41 | document=outputs/cad/cad_params.json, label=stack_pattern (square side, M9) |
| P2 | distance | 43.1335 mm | 43.1335 | -2.13163e-14 | verification_epsilon | pass | 40, 42 | document=outputs/cad/cad_params.json, label=stack_pattern * sqrt(2): diagonal of the square turned by pcb_yaw = 225 deg |
| P3 | distance | 43.1335 mm | 43.1335 | -2.13163e-14 | verification_epsilon | pass | 41, 43 | document=outputs/cad/cad_params.json, label=stack_pattern * sqrt(2) |
| T1 | distance | 1 mm | 1 | +0 | verification_epsilon | pass | 44, 45 | document=outputs/cad/cad_params.json, label=plate_t (M4 plate sizing) |
| W1 | distance | 96.0063 mm | 96.0063 | -1.42109e-14 | verification_epsilon | pass | 4A, 4B | document=outputs/cad/kestrel_b.FCStd, label=base_plate solid, optimal bounding box, y extent |
