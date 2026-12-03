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
    return cn.Canopy(R=0.10, c=0.06, t_shell=0.0008)


def test_lens_geometry(body):
    # oblate spheroid R = 100, c = 60 mm
    assert (body.L, body.W, body.H) == (pytest.approx(0.20), pytest.approx(0.20), pytest.approx(0.12))
    assert body.A_front == pytest.approx(math.pi * 0.10 * 0.06)            # 0.018850 m^2, edgewise
    assert body.A_plan == pytest.approx(math.pi * 0.01)
    assert body.d_eq == pytest.approx(2 * math.sqrt(0.006))                 # sqrt(4 A / pi) = 154.92 mm
    assert body.fineness == pytest.approx(math.sqrt(0.10 / 0.06))           # 1.2910
    assert body.tau == pytest.approx(0.6)
    assert body.volume == pytest.approx(4 / 3 * math.pi * 0.01 * 0.06)     # 2.5133e-3 m^3
    # e = 0.8: S = 2 pi R^2 [1 + (0.36 / 0.8) artanh 0.8] = 2 pi 0.01 (1 + 0.45 x 1.098612) = 0.0938944 m^2
    assert body.S_wet == pytest.approx(0.0938944, rel=1e-6)
    assert body.shell_volume == pytest.approx(0.0938944 * 0.0008, rel=1e-6)
    # c > R (prolate about z), e = sqrt(0.75): S = 2 pi 0.05^2 [1 + 2 / e asin e] = 0.0536961 m^2
    assert cn.Canopy(R=0.05, c=0.10).S_wet == pytest.approx(0.0536961, rel=1e-6)
    # sphere, and continuity on both sides of it
    assert cn.Canopy(R=0.1, c=0.1).S_wet == pytest.approx(4 * math.pi * 0.01)
    assert cn.Canopy(R=0.1, c=0.1 * (1 - 1e-5)).S_wet == pytest.approx(4 * math.pi * 0.01, rel=1e-4)
    assert cn.Canopy(R=0.1, c=0.1 * (1 + 1e-5)).S_wet == pytest.approx(4 * math.pi * 0.01, rel=1e-4)
    # side view through the axis: zero at the rim, 1 at the axis
    assert body.f(np.array([0.0, 0.10, 0.20])) == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    assert body.half_width_at_x(0.06) == pytest.approx(0.08)                 # 0.1 sqrt(1 - 0.36)
    # wall: 0.1 sqrt(1 - (0.03 / 0.06)^2) = 86.603 mm at 30 mm above the equator, in any direction
    assert body.wall_radius(0.03) == pytest.approx(0.0866025, rel=1e-6)
    # inner skin (99.2, 59.2 mm) at 30 mm: 99.2 sqrt(1 - 0.256803) = 99.2 x 0.862089 = 85.519 mm
    assert body.inner_radius_at(0.03) == pytest.approx(0.0992 * math.sqrt(1 - (0.03 / 0.0592) ** 2), rel=1e-12)
    assert body.inner_radius_at(0.03) == pytest.approx(0.085519, rel=1e-5)


def test_lens_meridian_and_rings(body):
    # half the R x c ellipse perimeter (Ramanujan II): h = (40/160)^2, pi 0.16 (1 + 3h / (10 + sqrt(4 - 3h))) / 2
    assert body.meridian_length == pytest.approx(0.255272, rel=1e-5)
    assert cn.Canopy(R=0.1, c=0.1).meridian_length == pytest.approx(math.pi * 0.1, rel=1e-6)
    r, z = body.ring_at_arc(np.array([0.0, body.meridian_length / 2, body.meridian_length]))
    assert r == pytest.approx([0.0, 0.10, 0.0], abs=1e-9) and z == pytest.approx([0.06, 0.0, -0.06], abs=1e-9)
    # two bays: one ring, on the equator, outer edge on the inner skin (R - t), 4 mm wide
    rings = body.rib_rings(body.meridian_length / 2, 1, 0.004)
    assert rings == [[pytest.approx(0.0, abs=1e-9), pytest.approx(0.0992), pytest.approx(0.0952)]]


def test_lens_drag_hoerner(body):
    V = 10.0
    re = RHO * V * 0.20 / MU                       # flow length 2R
    cf = 0.455 / math.log10(re) ** 2.58
    f = math.sqrt(0.10 / 0.06)
    cd = cf * (1 + 1.5 / f**1.5 + 7 / f**3) * 0.0938944 / (math.pi * 0.10 * 0.06)
    assert body.cd_front(V, RHO, MU) == pytest.approx(cd, rel=1e-6)
    assert body.drag(V, RHO, MU) == pytest.approx(0.5 * RHO * V**2 * cd * body.A_front, rel=1e-6)


def test_plan_radius():
    assert cn.plan_radius({"hx": 0.03, "hy": 0.04, "hd": math.inf}) == pytest.approx(0.05)
    assert cn.plan_radius({"hx": 0.04, "hy": 0.04, "hd": 0.04}) == pytest.approx(0.04)       # diamond
    # octagon: corners (40, 20) and (20, 40) mm -> 44.721 mm
    assert cn.plan_radius({"hx": 0.04, "hy": 0.04, "hd": 0.06}) == pytest.approx(math.hypot(0.04, 0.02))


def test_box_fits_corner_hand_calc():
    # inner skin a = 99, b = 59 mm; corner plan radius 50 mm, 3 mm clearance:
    # 1 - (53/99)^2 - (23/59)^2 = 0.561429 with the equator on the box centre
    c = cn.Canopy(R=0.10, c=0.06, t_shell=0.001, z_center=0.0)
    part = {"hx": 0.03, "hy": 0.04, "hd": math.inf, "z_lo": -0.01, "z_hi": 0.02}
    box = {"z_center": 0.0, "parts": [part]}
    assert cn.box_fits(c, box, 0.003) == pytest.approx(1 - (0.053 / 0.099) ** 2 - (0.023 / 0.059) ** 2, rel=1e-12)
    assert cn.box_fits(c, box, 0.003) == pytest.approx(0.561429, rel=1e-5)
    # equator 5 mm above the box centre: |z| = 15 mm both ways -> 1 - (53/99)^2 - (18/59)^2 = 0.620320
    c.z_center = 0.005
    assert cn.box_fits(c, box, 0.003) == pytest.approx(0.620320, rel=1e-5)
    # a plain box without parts is one part centred on the box
    plain = {"L": 0.06, "W": 0.08, "H": 0.03}
    c.z_center = 0.0
    sym = {"hx": 0.03, "hy": 0.04, "hd": math.inf, "z_lo": -0.015, "z_hi": 0.015}
    assert cn.box_fits(c, plain, 0.003) == pytest.approx(cn.box_fits(c, {"parts": [sym]}, 0.003))


def test_lens_for_radius_hand_calc():
    # symmetric part, plan radius 50 mm, |z| 20 mm, 3 mm clearance, 1 mm shell, R = 100 mm:
    # c - t = 23 / sqrt(1 - (53/99)^2) = 27.231 mm -> c = 28.231 mm, equator on the box centre
    box = {"z_center": 0.01, "parts": [{"hx": 0.03, "hy": 0.04, "hd": math.inf, "z_lo": -0.02, "z_hi": 0.02}]}
    lens = cn.lens_for_radius(0.10, box, 0.003, 0.001)
    assert lens.c == pytest.approx(0.023 / math.sqrt(1 - (0.053 / 0.099) ** 2) + 0.001, rel=1e-6)
    assert lens.c == pytest.approx(0.028231, rel=1e-4)
    assert lens.z_center == pytest.approx(0.01, abs=1e-6)
    assert cn.box_fits(lens, box, 0.003) == pytest.approx(0.0, abs=1e-6)
    # a part wider than the dome: no lens
    assert cn.lens_for_radius(0.05, box, 0.003, 0.001) is None


def test_disk_clearance_and_optimise():
    lens = cn.Canopy(R=0.09, c=0.06)
    # disks on the diagonals at 250 mm: 250 - 127 - 90 - 10 = 23 mm
    assert cn.disk_clearance(lens, 0.50, 0.127, 0.010) == pytest.approx(0.023)
    assert cn.max_radius(0.50, 0.127, 0.010) == pytest.approx(0.113)
    box = {"z_center": 0.0, "parts": [
        {"hx": 0.043, "hy": 0.035, "hd": math.inf, "z_lo": 0.003, "z_hi": 0.046},
        {"hx": 0.045, "hy": 0.045, "hd": 0.045, "z_lo": -0.046, "z_hi": 0.003}]}
    kw = dict(V=10.0, rho=RHO, mu=MU, t_shell=0.0008, rho_shell=1240.0, w_per_kg=120.0, clearance=0.004, disk_gap=0.010)
    res = cn.optimise(box, 0.50, 0.127, **kw)
    assert res and all(J1 <= J2 for (J1, _), (J2, _) in zip(res, res[1:]))
    J, best = res[0]
    assert cn.box_fits(best, box, 0.004) >= -1e-9 and cn.disk_clearance(best, 0.50, 0.127, 0.010) >= -1e-9
    # a local minimum of J(R): no better neighbour at +-1 mm
    def J_of(R):
        c = cn.lens_for_radius(R, box, 0.004, 0.0008)
        return c.drag(10.0, RHO, MU) * 10.0 + 120.0 * c.shell_volume * 1240.0
    assert J == pytest.approx(J_of(best.R), rel=1e-9)
    if best.R + 0.001 <= 0.113:
        assert J <= J_of(best.R + 0.001) + 1e-9
    assert J <= J_of(best.R - 0.001) + 1e-9
    # a frame too narrow for the contents: disk limit 190 - 127 - 10 = 53 mm < battery corner 55.4 + 4.8 mm
    assert cn.optimise(box, 0.38, 0.127, **kw) == []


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
    assert cp["shape"] == "lens_dome"
    assert cp["L"] == pytest.approx(2 * cp["R"]) and cp["W"] == pytest.approx(2 * cp["R"]) and cp["H"] == pytest.approx(2 * cp["c"])
    # the dome clears the prop disks (it holds the M3-time contents; M4 may resize the hub box after it)
    lens = cn.Canopy.from_params(cp)
    assert cn.disk_clearance(lens, st["L_wheelbase"], st["prop_D"] / 2, ctx_min.di.disk_clearance) >= -1e-9
    # round in plan, symmetric X: the same drag area along x and y
    assert st["CdA_y"] == pytest.approx(st["CdA_x"])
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
