"""Freerouting stage helpers (scripts/pcb_route.py): pure functions, checked by hand."""

import hashlib
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pcb_route as pr  # noqa: E402


def test_pour_only_class_is_the_one_wider_than_every_pad():
    classes = {
        # PDB battery trunk: 27.366 mm track, largest pad 5 mm (5 x 10 mm wire pad) -> a pour
        "Battery": {"track_mm": 27.365914, "max_pad_min_side_mm": 5.0, "nets": ["/GND", "/VBAT"]},
        # 5 V rail: 0.223 mm into a 1.18 mm pad -> routable
        "5V": {"track_mm": 0.223187, "max_pad_min_side_mm": 1.18, "nets": ["/+5V"]},
        # FC power: 0.446 mm, largest pad 0.8 mm (0603) -> routable even if the LQFP pins are 0.3 mm
        "Power": {"track_mm": 0.446375, "max_pad_min_side_mm": 0.8, "nets": ["/+3V3"]},
        # a class with no pads (only zones): never flagged
        "Empty": {"track_mm": 10.0, "max_pad_min_side_mm": 0.0, "nets": []},
    }
    out = pr.pour_only_classes(classes)
    assert set(out) == {"Battery"}
    assert "27.366 mm" in out["Battery"] and "5.000 mm" in out["Battery"]


def test_via_drills_from_kicad_padstack_names():
    ses = ('(padstack "Via[0-1]_600:300_um" (shape (circle F.Cu 600)))\n'
           '(padstack "Via[0-1]_800:400_um" (shape (circle F.Cu 800)))\n'
           '(padstack Via[0-3]_1000:500_um (shape (circle F.Cu 1000)))')
    # 600 um -> 300 um, in nm (KiCad internal units): 600000 -> 300000
    assert pr.via_drills(ses) == {600000: 300000, 800000: 400000, 1000000: 500000}
    # the same diameter with two drills is ambiguous
    amb = ses + '\n(padstack "Via[0-1]_600:250_um" (shape (circle F.Cu 600)))'
    assert pr.via_drills(amb)[600000] is None
    assert pr.via_drills("") == {}


def test_hms_and_command():
    assert pr.hms(3725) == "01:02:05"        # 1 h + 2 min + 5 s
    assert pr.hms(0) == "00:00:00"
    cmd = pr.freerouting_cmd("java", Path("fr.jar"), Path("b.dsn"), Path("b.ses"), [Path("b.kicad_pro")],
                             passes=50, threads=1, ignore_classes={"Battery", "A"}, job_timeout_s=600)
    assert cmd[:6] == ["java", "-jar", "fr.jar", "-de", "b.dsn", "b.kicad_pro"]
    assert cmd[cmd.index("-do") + 1] == "b.ses" and cmd[cmd.index("-mp") + 1] == "50"
    assert "--router.autorouter.ignore_net_classes=A,Battery" in cmd
    assert "--router.job_timeout=00:10:00" in cmd and "--gui.enabled=false" in cmd
    plain = pr.freerouting_cmd("java", Path("fr.jar"), Path("b.dsn"), Path("b.ses"))
    assert not any(c.startswith("--router.") for c in plain)
    repair = pr.freerouting_cmd("java", Path("fr.jar"), Path("b.dsn"), Path("b.ses"), optimize=False)
    assert repair[-1] == "--router.optimizer.enabled=false"


def test_log_summary():
    log = ("2026-12-03 INFO   Using the KiCad project '/tmp/x/kestrel_pdb.kicad_pro': minimum track width 127.0 um\n"
           "INFO pass #1 ... with score 900.00 (9 unrouted and 2 violations), using ...\n"
           "INFO pass #2 ... with score 1000.00 (0 unrouted and 0 violations), using ...\n"
           "INFO Job 'X' finished with state: COMPLETED (elapsed: 8.82 seconds)\n")
    s = pr.log_summary(log)
    assert s == {"unrouted": 0, "violations": 0, "preexisting_violations": 0,
                 "kicad_rules_used": ["kestrel_pdb.kicad_pro"], "state": "COMPLETED"}
    assert pr.log_summary("")["unrouted"] is None
    # FC-style log: 16 pad-to-pad violations reported on the fixed LQFP pins before routing,
    # then a pass with one new violation (17 in total) and the singular "violation"
    fc = ("WARN   Design Warning: Board has 16 pre-existing clearance violation(s) in the loaded design\n"
          "INFO pass #3 ... with score 980.49 (3 unrouted and 16 violations), using ...\n"
          "INFO pass #4 ... with score 986.94 (2 unrouted and 17 violations), using ...\n")
    s = pr.log_summary(fc)
    assert (s["unrouted"], s["violations"], s["preexisting_violations"]) == (2, 17, 16)


def test_jar_info(tmp_path):
    jar = tmp_path / "fr.jar"
    with zipfile.ZipFile(jar, "w") as z:
        z.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\nImplementation-Version: 2.6.0\n")
    info = pr.jar_info(jar)
    assert info["version"] == "2.6.0"
    assert info["sha256"] == hashlib.sha256(jar.read_bytes()).hexdigest()


def test_site_offsets_nearest_first_then_counter_clockwise_from_x():
    # unit lattice within 2: four at 1 (angles 0, 90, 180, 270 deg), four at sqrt 2 (45, 135, 225, 315),
    # four at 2; the centre itself is not a site
    assert pr.site_offsets(2.0, 1.0) == [(1, 0), (0, 1), (-1, 0), (0, -1),
                                         (1, 1), (-1, 1), (-1, -1), (1, -1),
                                         (2, 0), (0, 2), (-2, 0), (0, -2)]
    assert pr.site_offsets(1.0, 1.0) == [(1, 0), (0, 1), (-1, 0), (0, -1)]
    # the lattice scales with the step: 0.1 mm pitch within 0.12 mm -> the four at 0.1 mm (the
    # diagonals are at sqrt 2 x 0.1 = 0.1414 mm, outside); within 0.15 mm the diagonals come in
    # compared flat: pytest >= 9 refuses approx on nested sequences
    got = pr.site_offsets(0.12, 0.1)
    assert len(got) == 4
    assert [c for xy in got for c in xy] == pytest.approx([0.1, 0, 0, 0.1, -0.1, 0, 0, -0.1])
    assert len(pr.site_offsets(0.15, 0.1)) == 8
    assert pr.site_offsets(0.5, 1.0) == []


def test_grid_sites_cell_centres_nearest_the_box_centre_first():
    # 2 x 1 box, unit cells: centres (0.5, 0.5) and (1.5, 0.5), both 0.5 from (1, 0.5): smaller x first
    assert pr.grid_sites(0, 0, 2, 1, 1) == [(0.5, 0.5), (1.5, 0.5)]
    # 3 x 3: the middle cell, then the four edge cells at 1 (smaller y, then smaller x), the corners at sqrt 2
    assert pr.grid_sites(0, 0, 3, 3, 1) == [(1.5, 1.5), (1.5, 0.5), (0.5, 1.5), (2.5, 1.5), (1.5, 2.5),
                                            (0.5, 0.5), (2.5, 0.5), (0.5, 2.5), (2.5, 2.5)]
    assert pr.grid_sites(0, 0, 0.5, 0.5, 1) == []   # no whole cell fits
