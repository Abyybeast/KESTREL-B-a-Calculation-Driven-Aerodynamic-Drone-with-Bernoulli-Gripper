"""M3 aerodynamics: hub body, fairing formulas, drag build-up, forward-flight trim."""

import math

import numpy as np
import pytest

from kestrel.m3_aero import fairing as fr
from kestrel.m3_aero import cruise_power_excess, min_power_point, min_power_speed

RHO = 1.225


def test_body_frontal_hand_calc():
    from kestrel.m3_aero import body_frontal

    lay = {"battery_dims": (0.13, 0.043, 0.030), "t_plate": 0.002, "hub_side": 0.050, "t_web": 0.0015,
           "h_box": 0.060, "plate": {"half_side": 0.045, "r_clip": 0.055}}
    fa = body_frontal(lay)
    # battery across the flow: 43 x 30 mm
    assert fa["battery"] == pytest.approx(0.043 * 0.030)
    # box corner-on: diagonal 51.5 sqrt 2 = 72.832 mm, 62 mm between the outer plate faces -> 4515.6 mm^2
    assert fa["hub box"] == pytest.approx(0.0515 * math.sqrt(2) * 0.062)
    assert fa["hub box"] == pytest.approx(4.51558e-3, rel=1e-5)
    # plates: 2 min(45 sqrt 2, 55) = 110 mm wide, edges beyond the box: 2 x 2 x (110 - 72.832) = 148.67 mm^2
    assert fa["plate edges"] == pytest.approx(2 * 0.002 * (0.110 - 0.0515 * math.sqrt(2)))
    assert fa["plate edges"] == pytest.approx(1.48672e-4, rel=1e-4)
    # plates no wider than the box: no edges show
    lay["plate"] = {"half_side": 0.02, "r_clip": 0.03}
    assert body_frontal(lay)["plate edges"] == pytest.approx(0.0)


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


def test_cruise_power_excess_hand_calc():
    """R7.  P = 0.8 (V - 10.3)^2 + 150 W: the parabola refit gives P_min = 150 W at 10.3 m/s.
    On the grid: P(12) = 0.8 * 1.7^2 + 150 = 152.312 W -> 152.312 / 150 - 1 = 0.0154133;
    between grid points: P(12.5) = (152.312 + 155.832) / 2 = 154.072 W -> 0.0271467."""
    V = np.arange(0.0, 20.1, 1.0)
    ff = {"V": V, "P_elec": 0.8 * (V - 10.3) ** 2 + 150.0}
    assert min_power_point(ff) == pytest.approx((10.3, 150.0), rel=1e-9)
    assert cruise_power_excess(ff, 12.0) == pytest.approx(0.0154133333, rel=1e-8)
    assert cruise_power_excess(ff, 12.5) == pytest.approx(0.0271466667, rel=1e-8)


def test_run_on_fixture(state_m1_m5, ctx_min):
    st = state_m1_m5
    # hub body: battery + box + plate edges, drag coefficient on that area of the order of a blunt block
    assert st["body_frontal_area"] > 0 and 0.5 < st["CD_body"] < 2.0
    # the arm download is the sum of its segments
    assert st["arm_download"] == pytest.approx(sum(st["arm_download_segments"]))
    # symmetric X frame: x and y differ only by the battery, longer along x (its long side faces a y stream)
    from kestrel.m1_mass.layout import layout
    from kestrel.m3_aero import CD_BLOCK, IF

    bd = layout(st, ctx_min)["battery_dims"]
    assert st["CdA_y"] == pytest.approx(st["CdA_x"] + CD_BLOCK * (bd[0] - bd[1]) * bd[2] * (1 + IF["body"]))
    # forward-flight power curve has an interior minimum: the "bucket"
    P = np.array(st["P_forward_V"]["P_elec"])
    assert P.min() < P[0] and P.min() < P[-1]
    assert 4.0 < st["V_min_power"] < 16.0
    assert st["cruise_power_excess"] >= 0.0
    # drag areas: the blades (chord vertical) meet a vertical stream edge-on and a horizontal one broadside, and
    # with no dome the plan area is small, so there is no general order between CdA_z and CdA_x
    assert st["CdA_x"] > 0 and st["CdA_z"] > 0
    # trim: tan(theta) = (D_body + n H) / (W - ...) — positive nose-down tilt at cruise
    assert 0 < st["theta_cruise"] < math.radians(20)
    # the frame was not shrunk below the prop tip clearance
    assert st["L_wheelbase"] >= st["L_wheelbase_prop"] - 1e-12
