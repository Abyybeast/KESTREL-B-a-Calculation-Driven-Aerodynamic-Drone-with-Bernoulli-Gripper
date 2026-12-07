# Acceptance report

Status: **pass** - accepted: **yes**

| required | pass | fail | unknown | unsupported | ambiguous |
|---:|---:|---:|---:|---:|---:|
| 15 | 15 | 0 | 0 | 0 | 0 |

| id | quantity | target | measured | delta | basis | status | handles | source |
|---|---|---|---:|---:|---|---|---|---|
| B1 | distance | 9 mm | 9 | -4.79616e-14 | verification_epsilon | pass | C3, C6 | document=outputs/cad/cad_params.json, label=\|bolt_x1 - bolt_x2\|: the two socket bolts of one arm (bolt_pitch x bolt_d) |
| B2 | distance | 75.4 mm | 75.4 | +1.42109e-14 | verification_epsilon | pass | C3, CF | document=outputs/cad/cad_params.json, label=2 (r_root + bolt_x1): outer socket bolts of opposite arms (45 / 225 deg) |
| B3 | distance | 57.4 mm | 57.4 | +0 | verification_epsilon | pass | C6, D2 | document=outputs/cad/cad_params.json, label=2 (r_root + bolt_x2): inner socket bolts of opposite arms |
| B4 | distance | 75.4 mm | 75.4 | +1.42109e-14 | verification_epsilon | pass | C9, D5 | document=outputs/cad/cad_params.json, label=2 (r_root + bolt_x1): outer socket bolts of the other pair of arms (135 / 315 deg) |
| D1 | diameter | 3.2 mm | 3.2 | +0 | verification_epsilon | pass | B7 | document=outputs/cad/cad_params.json, label=stack_hole_d (M9 board stack, M3 clearance) |
| D2 | diameter | 3.2 mm | 3.2 | +0 | verification_epsilon | pass | C3 | document=outputs/cad/cad_params.json, label=bolt_hole_d (M4 socket bolts, M3 clearance) |
| F1 | distance | 87.4 mm | 87.4 | -2.84217e-14 | verification_epsilon | pass | A7, AB | document=outputs/cad/cad_params.json, label=2 x plate_half_side: across the edges normal to the arms (edge normal 45 deg) |
| F2 | distance | 87.4 mm | 87.4 | +2.84217e-14 | verification_epsilon | pass | A9, AD | document=outputs/cad/cad_params.json, label=2 x plate_half_side: across the edges normal to the arms (edge normal 135 deg) |
| L1 | distance | 76.2053 mm | 76.2053 | -1.42109e-14 | verification_epsilon | pass | B1, B2 | document=outputs/cad/kestrel_b.FCStd, label=base_plate solid, optimal bounding box, x extent |
| N1 | count | exactly 12 | 12 | +0 | verification_epsilon | pass | B7, BA, BD, C0, C3, C6, C9, CC, CF, D2, D5, D8 | document=kestrel/m7_cad/templates/kestrel_b.FCMacro.j2, label=4 board-stack holes (stack_holes() in the macro) + 8 socket bolt holes (2 per arm, socket_bolts() in the macro) |
| P1 | distance | 30.5 mm | 30.5 | +3.55271e-15 | verification_epsilon | pass | B7, BA | document=outputs/cad/cad_params.json, label=stack_pattern (square side, M9) |
| P2 | distance | 43.1335 mm | 43.1335 | +3.79409e-10 | verification_epsilon | pass | B7, BD | document=outputs/cad/cad_params.json, label=stack_pattern * sqrt(2): diagonal of the square turned by pcb_yaw = 225 deg |
| P3 | distance | 43.1335 mm | 43.1335 | +3.79409e-10 | verification_epsilon | pass | BA, C0 | document=outputs/cad/cad_params.json, label=stack_pattern * sqrt(2) |
| T1 | distance | 1 mm | 1 | +0 | verification_epsilon | pass | AF, B0 | document=outputs/cad/cad_params.json, label=plate_t (M4 plate sizing) |
| W1 | distance | 76.2053 mm | 76.2053 | -2.84217e-14 | verification_epsilon | pass | B3, B4 | document=outputs/cad/kestrel_b.FCStd, label=base_plate solid, optimal bounding box, y extent |
