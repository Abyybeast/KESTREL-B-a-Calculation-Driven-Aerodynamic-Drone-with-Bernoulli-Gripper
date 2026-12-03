"""M3 aerodynamics: canopy geometry and drag, fairing trade, drag build-up, forward-flight trim."""

import math

import numpy as np
import pytest

from kestrel.m3_aero import canopy as cn
from kestrel.m3_aero import fairing as fr
from kestrel.m3_aero import min_power_speed

RHO, MU = 1.225, 1.789e-5


@pytest.fixture()
def body():
    return cn.Canopy(L=0.30, W=0.10, H=0.12, x_max_frac=0.35, n_nose=2.0, n_tail=1.8, t_shell=0.0008)


def test_canopy_geometry(body):
    assert body.A_front == pytest.approx(math.pi * 0.10 * 0.12 / 4)
    assert body.d_eq == pytest.approx(math.sqrt(0.10 * 0.12))
    assert body.fineness == pytest.approx(0.30 / math.sqrt(0.012))
    # profile: zero at the ends, 1 at the maximum section
    assert body.f(np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-9)
    assert body.f(np.array([0.35 * 0.30]))[0] == pytest.approx(1.0)
    assert body.f(np.array([0.30]))[0] == pytest.approx(0.0, abs=1e-9)
    # volume and wetted area below the enclosing elliptic cylinder
    assert 0 < body.volume < body.A_front * body.L
    assert body.S_wet < math.pi * 0.11 * body.L


def test_canopy_drag_hoerner(body):
    V = 10.0
    re = RHO * V * body.L / MU
    cf = 0.455 / math.log10(re) ** 2.58
    f = body.fineness
    cd = cf * (1 + 1.5 / f**1.5 + 7 / f**3) * body.S_wet / body.A_front
    assert body.cd_front(V, RHO, MU) == pytest.approx(cd, rel=1e-12)
    assert body.drag(V, RHO, MU) == pytest.approx(0.5 * RHO * V**2 * cd * body.A_front)
    assert 0.04 < cd < 0.2  # streamlined body of revolution


def test_box_fits(body):
    small = {"L": 0.10, "W": 0.04, "H": 0.04}
    big = {"L": 0.10, "W": 0.12, "H": 0.04}
    assert cn.box_fits(body, small, 0.003) > 0
    assert cn.box_fits(body, big, 0.003) < 0
    # the same box written as one part gives the same margin
    part = {"hx": 0.05, "hy": 0.02, "hd": math.inf, "z_lo": -0.02, "z_hi": 0.02}
    assert cn.box_fits(body, {"parts": [part]}, 0.003) == pytest.approx(cn.box_fits(body, small, 0.003))
    # a diamond (corners on the axes) needs less room than its bounding square
    sq = {"hx": 0.04, "hy": 0.04, "hd": math.inf, "z_lo": -0.01, "z_hi": 0.01}
    dia = dict(sq, hd=0.04)
    assert cn.box_fits(body, {"parts": [dia]}, 0.003) > cn.box_fits(body, {"parts": [sq]}, 0.003)


def test_box_fits_corner_hand_calc():
    # cylinder-like canopy section at the max station: a = W/2 - t, b = H/2 - t;
    # a point (y, z) = (0.02 + 0.003, 0.01 + 0.003) -> 1 - (0.023/a)^2 - (0.013/b)^2
    c = cn.Canopy(L=0.30, W=0.10, H=0.08, x_max_frac=0.5, n_nose=2.0, n_tail=2.0, t_shell=0.001)
    part = {"hx": 1e-6, "hy": 0.02, "hd": math.inf, "z_lo": 0.0, "z_hi": 0.01}
    a, b = 0.049, 0.039
    assert cn.box_fits(c, {"parts": [part]}, 0.003) == pytest.approx(1 - (0.023 / a) ** 2 - (0.013 / b) ** 2, rel=1e-6)


def test_fairing_formulas():
    # Hoerner 2D section drag on chord: 2 Cf (1 + 2 t/c + 60 (t/c)^4), returned on thickness
    re = 10.0 * 0.03 / 1.5e-5
    cf = 0.074 / re**0.2
    assert fr.naca_cd_thickness(0.25, 10.0, 0.03, 1.5e-5) == pytest.approx(2 * cf * (1 + 0.5 + 60 * 0.25**4) / 0.25)
    # slipstream contraction: 1 at the disk, 2 far downstream
    assert fr.slipstream_factor(0.0, 0.15) == pytest.approx(1.0)
    assert fr.slipstream_factor(100.0, 0.15) == pytest.approx(2.0, abs=1e-5)
    # a body with no drag removes no thrust
    r = np.linspace(0.02, 0.15, 20)
    assert fr.thrust_loss(r, np.full(20, 5.0), 0.03, 0.15, 0.03, RHO, 0.0, 0.02) == pytest.approx(0.0)


def test_min_power_speed_parabola():
    V = np.arange(0.0, 20.1, 1.0)
    P = 0.8 * (V - 10.3) ** 2 + 150.0
    assert min_power_speed({"V": V, "P_elec": P}) == pytest.approx(10.3, rel=1e-9)


def test_run_on_fixture(state_m1_m5, ctx_min):
    st = state_m1_m5
    cp = st["canopy_params"]
    assert cp["L"] > cp["W"] and cp["L"] > cp["H"]
    assert cp["incidence_deg"] == pytest.approx(math.degrees(st["theta_cruise"]))
    # forward-flight power curve has an interior minimum: the "bucket"
    P = np.array(st["P_forward_V"]["P_elec"])
    assert P.min() < P[0] and P.min() < P[-1]
    assert 4.0 < st["V_min_power"] < 16.0
    # drag areas: the vehicle seen from above is the largest
    assert st["CdA_z"] > st["CdA_x"] > 0
    # trim: tan(theta) = (D_body + n H) / (W - ...) — positive nose-down tilt at cruise
    assert 0 < st["theta_cruise"] < math.radians(20)
    # the frame was not shrunk below the prop tip clearance
    assert st["L_wheelbase"] >= st["L_wheelbase_prop"] - 1e-12
