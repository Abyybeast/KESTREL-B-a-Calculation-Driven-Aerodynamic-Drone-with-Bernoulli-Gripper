"""M8 verification: requirements matrix, cross-checks, report."""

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
