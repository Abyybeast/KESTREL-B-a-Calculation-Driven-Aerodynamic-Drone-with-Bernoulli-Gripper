"""Payload capacity (kestrel.m8_verify.payload): every limit against a hand calculation."""

import math

import pytest

from kestrel.m8_verify import payload as pl

G = 9.80665


def test_thrust_limit():
    # R5: 4 x 12 N / ((1.6 + m) g) >= 2  ->  m <= 48 / (2 g) - 1.6 = 2.44732 - 1.6 = 0.84732 kg
    assert pl.thrust_limit(4, 12.0, 1.6, 2.0, G) == pytest.approx(48.0 / (2 * G) - 1.6)
    assert pl.thrust_limit(4, 12.0, 1.6, 2.0, G) == pytest.approx(0.84732, rel=1e-5)
    # a vehicle that already misses R5 empty has no payload at all (negative)
    assert pl.thrust_limit(4, 6.0, 1.6, 2.0, G) < 0


def test_frame_limit():
    # the frame carries k_dyn T_max at SF 3 against SF_static 2: at SF_static it carries 1.5 x; in hover with the
    # same dynamic factor that is 1.5 T_max per arm: m <= 4 x 12 x 3 / (2 g) - 1.6 = 7.34196 - 1.6 = 5.74196 kg
    assert pl.frame_limit(4, 12.0, 3.0, 2.0, 1.6, G) == pytest.approx(4 * 12 * 3 / (2 * G) - 1.6)
    assert pl.frame_limit(4, 12.0, 3.0, 2.0, 1.6, G) == pytest.approx(5.74196, rel=1e-5)
    # SF exactly at the target: the frame holds the thrust the motors give at full throttle, no more
    assert pl.frame_limit(4, 12.0, 2.0, 2.0, 1.6, G) == pytest.approx(48 / G - 1.6)


def test_frame_safety_factor():
    items = {"blade skin strength": 5.0, "hub web shear": 4.2, "root socket tab (bolt bearing)": 3.1,
             "motor pod (screw bearing)": 6.0, "leg fin (3 g landing)": 2.1}
    cases = {"thrust +Q": 3.5, "thrust -Q": 3.6, "R8": 3.7, "leg radial +": 1.0}
    # the leg items scale with the landing load, not with thrust: left out; the socket tab governs
    sf, item = pl.frame_safety_factor(items, cases)
    assert sf == 3.1 and item == "root socket tab (bolt bearing)"
    sf, item = pl.frame_safety_factor({"hub web shear": 4.2}, {"thrust +Q": 3.5, "R8": 3.7})
    assert sf == 3.5 and item == "blade, thrust +Q"


def test_endurance_limit_bisection():
    # t(m) = 1800 (1 - m / 2): t = 900 s at m = 1 kg
    t = lambda m: 1800.0 * (1 - m / 2.0)
    m, ok = pl.endurance_limit(t, 900.0, 1.8)
    assert ok and m == pytest.approx(1.0, abs=1e-6)
    # still above the target at the upper bound: the bound is returned
    m, ok = pl.endurance_limit(t, 100.0, 1.0)
    assert ok and m == 1.0
    # below the target with no payload: nothing to carry
    m, ok = pl.endurance_limit(t, 2000.0, 1.0)
    assert not ok and m == 0.0


def test_hover_endurance_model():
    """With the M2 operating point: more payload, more power, less time (monotonic)."""
    import numpy as np

    from kestrel.m2_propulsion.battery import Battery
    from kestrel.m2_propulsion.motor import Motor
    from kestrel.m2_propulsion.search import PropMap

    w = np.linspace(100.0, 1200.0, 30)
    pm = PropMap(None, w, 1.2e-5 * w**2, 1.6e-7 * w**2)
    motor = Motor(kv_rpm=900.0, rm=0.1, i0=0.5, mass=0.06, i_max=30.0, p_max=400.0, name="m")
    batt = Battery(cells_s=4, cells_p=1, capacity_ah=3.0, v_nom=14.8, mass=0.35, c_cont=30.0, ir_cell=0.01,
                   v_min_cell=3.3, name="b", dims=(0.1, 0.03, 0.03))
    t = pl.hover_time_function(pm, motor, batt, n=4, m_auw=1.2, g=G, eta_esc=0.95, p_extra=10.0, dod=0.8, peukert_k=1.05)
    assert t(0.0) > t(0.2) > t(0.5) > 0
    # the same number as M2's own formula at zero payload
    from kestrel.m2_propulsion.search import operating_point
    op = operating_point(pm, motor, batt, 1.2 * G / 4, 4, 0.95, 10.0)
    assert t(0.0) == pytest.approx(batt.endurance(op.P_elec_total, 0.8, 1.05))


def test_capacity_governing():
    lim = {"gripper (R2)": 0.12, "thrust (R5)": 0.85, "frame": 5.7, "landing gear": 1.9, "endurance (R4)": 0.30}
    r = pl.summarise(lim)
    assert r["governing"] == "gripper (R2)" and r["m_max"] == 0.12
    assert list(r["limits"]) == sorted(lim, key=lim.get)
    assert r["limits"]["frame"] == 5.7


def test_capacity_on_fixture(state_m1_m5, ctx_min):
    st, di = state_m1_m5, ctx_min.di
    r = pl.capacity(st, ctx_min)
    lim = r["limits"]
    assert lim["gripper (R2)"] == pytest.approx(st["gripper_payload_capacity"])
    assert lim["thrust (R5)"] == pytest.approx(pl.thrust_limit(di.n_rotors, st["T_max"], st["m_auw"], 2.0, G))
    assert lim["landing gear (3 g landing)"] == pytest.approx(st["payload_limit_structure"])
    sf, _ = pl.frame_safety_factor(st["SF_items"], st["arm"]["SF_case"])
    assert lim["frame (arms, sockets, hub)"] == pytest.approx(
        pl.frame_limit(di.n_rotors, st["T_max"], sf, di.sf_static, st["m_auw"], G))
    # the frame is sized with SF >= SF_static at k_dyn T_max: it holds at least what the motors can lift at T/W 1
    assert lim["frame (arms, sockets, hub)"] >= di.n_rotors * st["T_max"] / G - st["m_auw"] - 1e-9
    assert r["m_max"] == min(lim.values()) and r["governing"] in lim
    # endurance at the design payload: M2's own number (M2 sized with its m_auw estimate; M1 closes it later)
    chk = r["t_hover_gripper_check"]
    assert chk["here"] == pytest.approx(chk["M2"], rel=0.05)
