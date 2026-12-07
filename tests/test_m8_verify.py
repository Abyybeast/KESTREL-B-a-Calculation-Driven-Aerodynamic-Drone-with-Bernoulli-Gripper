"""M8 verification: requirements matrix, cross-checks, report."""

import math

import pytest

import kestrel.m8_verify as m8
from kestrel.core.reference_state import reference_state


def test_matrix_on_reference(ctx_min):
    st = reference_state()
    rows = m8.requirements_matrix(st, ctx_min)
    assert [r["id"] for r in rows] == [f"R{i}" for i in range(1, 13)]
    r1 = rows[0]
    assert r1["pass"] is (st["m_auw"] <= 2.0)
    for r in rows:
        assert r["source"] != "not computed", r["id"]


def test_matrix_missing_value_fails(ctx_min):
    st = reference_state()
    del st.values["wind_pos_error"]
    r12 = next(r for r in m8.requirements_matrix(st, ctx_min) if r["id"] == "R12")
    assert r12["pass"] is False and r12["source"] == "not computed"


def test_check_helper():
    assert m8._check("x", "a", 1.05, "b", 1.0, 0.10)["status"] == "pass"
    assert m8._check("x", "a", 1.20, "b", 1.0, 0.10)["status"] == "fail"
    assert m8._check("x", "a", None, "b", 1.0, 0.10)["status"] == "not run"
    c = m8._check("x", "a", 0.52, "b", 0.50, 0.03, kind="abs")
    assert c["error"] == pytest.approx(0.02) and c["status"] == "pass"


def test_disk_gap_check_hand_values(ctx_min):
    from kestrel.m1_mass.layout import layout

    # battery 130 x 43 mm, disk centre on the 45 deg arm at 260 mm: (183.848, 183.848) mm
    # nearest battery corner (65, 21.5): hypot(118.848, 162.348) = 201.200 mm; the plates end at 260 - 50 = 210 mm
    # gap = 201.200 - 165.1 = 36.100 mm
    c45 = 0.26 / math.sqrt(2)
    g = m8.disk_body_gap(0.52, 0.3302, (0.13, 0.043, 0.03), 0.05)
    assert g == pytest.approx(math.hypot(c45 - 0.065, c45 - 0.0215) - 0.1651, rel=1e-12)
    assert g == pytest.approx(0.036100, rel=1e-4)
    # plates reaching 100 mm govern: 160 - 165.1 = -5.1 mm (the disk overlaps the plate)
    assert m8.disk_body_gap(0.52, 0.3302, (0.13, 0.043, 0.03), 0.10) == pytest.approx(-0.0051)
    st = reference_state()
    c = m8.disk_gap_check(st, ctx_min)
    lay = layout(st, ctx_min)
    assert c["value_a"] == pytest.approx(m8.disk_body_gap(st["L_wheelbase"], st["prop_D"], lay["battery_dims"],
                                                          lay["plate"]["half_side"]))
    assert c["value_b"] == pytest.approx(ctx_min.di.tip_clearance_ratio * st["prop_D"])
    assert c["status"] == ("pass" if c["value_a"] >= c["value_b"] else "fail")


def test_targets_formatting(ctx_min):
    req = ctx_min.req.requirements
    assert m8.fmt_target(req["R3"]) == ">= 25 min"
    assert m8.fmt_target(req["R6"]) == "0.4 – 0.55"
    assert m8.fmt_target(req["R7"]) == "10 ± 2 m/s"
    assert m8.fmt_target(req["R8"]) == "<= 1 mm"


def test_full_verify_on_fixture(state_m1_m5, ctx_min):
    import copy

    st = copy.deepcopy(state_m1_m5)
    r = m8.run(st, ctx_min)
    assert r["total"] == 12
    assert "R12" in r["failed"]  # M6 did not run in this fixture
    sens = st["sensitivity"]
    assert sens.get("error") is None
    # the frozen re-evaluation reproduces the M2 operating point
    assert sens["reconstruction_error"]["t_hover"] < 1e-6
    assert sens["reconstruction_error"]["throttle_hover"] < 1e-6
    # +10 % mass: less endurance, more throttle
    rows = {(x["parameter"], x["level"], x["output"]): x for x in sens["rows"]}
    assert rows[("All-up mass", "+10%", "t_hover")]["change"] < 0
    assert rows[("All-up mass", "+10%", "throttle_hover")]["change"] > 0
    assert rows[("Tube modulus E", "+10%", "delta_tip")]["change"] == pytest.approx(1 / 1.1 - 1)
    for p in r["report"].values():
        from pathlib import Path

        assert Path(p).exists()


def test_cad_mass_checks_hand_values(ctx_min):
    """CAD vs sizing masses: blades 66/73 g, hub webs 140/60 g, gripper 34/(79-35) g."""
    from kestrel.core.state import DesignState

    st = DesignState()
    st.set("cad_parts", {"arm_blades": {"mass": 0.066}, "hub_webs": {"mass": 0.140},
                         "gripper_structure": {"mass": 0.034}}, "kg", "test")
    st.set("m_arm_blades", 0.073, "kg", "test")
    st.set("m_hub_webs", 0.060, "kg", "test")
    st.set("m_gripper", 0.079, "kg", "test")
    st.set("blower_mass", 0.035, "kg", "test")
    pairs = m8.cad_mass_pairs(st)
    assert pairs["gripper_structure"] == pytest.approx((0.034, 0.044))
    tot, worst = m8.cad_mass_checks(st, ctx_min.di)
    # total: (66 + 140 + 34) / (73 + 60 + 44) - 1 = 240 / 177 - 1 = 0.3559
    assert tot["error"] == pytest.approx(240 / 177 - 1, rel=1e-9)
    assert tot["status"] == "fail"
    # worst group: hub webs, 140 / 60 - 1 = 1.333
    assert "hub webs" in worst["check"] and worst["error"] == pytest.approx(140 / 60 - 1)
    assert m8.cad_mass_checks(DesignState(), ctx_min.di)[0]["status"] == "not run"
