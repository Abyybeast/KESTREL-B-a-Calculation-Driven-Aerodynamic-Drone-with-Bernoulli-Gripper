"""Segment-by-segment arm aerodynamics (kestrel.m3_aero.arm_aero): hand calculations."""

import math

import numpy as np
import pytest

from kestrel.m3_aero import arm_aero as aa

RHO, NU = 1.225, 1.5e-5
UNIFORM = (np.array([0.0, 2.0]), np.array([10.0, 10.0]))   # 10 m/s everywhere inside R = 2 m


def rod(d: float) -> aa.Section:
    return aa.Section("rod", math.pi * d * d / 4, math.pi * d**4 / 64, d, d, f"rod {d * 1e3:.0f}")


def airfoil(c: float, tc: float) -> aa.Section:
    return aa.Section("airfoil", 0.0, 0.0, c, tc * c, f"NACA c{c * 1e3:.0f}")


def test_deep_direction():
    assert aa.deep_direction(np.array([1.0, 0, 0])) == pytest.approx([0, 0, 1])
    d = aa.deep_direction(np.array([1.0, 0, 1.0]))
    assert d == pytest.approx([-1 / math.sqrt(2), 0, 1 / math.sqrt(2)])
    assert aa.deep_direction(np.array([0, 0, 2.0])) == pytest.approx([1, 0, 0])   # vertical segment


def test_section_drag_areas():
    assert aa.section_cdl(rod(0.002), 0.3, 10.0, NU) == pytest.approx(1.1 * 0.002)
    a = airfoil(0.010, 0.25)
    # chord along the flow: c * c_d0, c_d0 = 2 C_f (1 + 0.5 + 0.234) = 0.04412 at Re_c = 6667
    assert aa.section_cdl(a, 1.0, 10.0, NU) == pytest.approx(4.41187e-4, rel=1e-4)
    assert aa.section_cdl(a, 0.0, 10.0, NU) == pytest.approx(1.2 * 0.010)          # broadside
    # 45 deg: the mean of the two
    assert aa.section_cdl(a, math.sqrt(0.5), 10.0, NU) == pytest.approx(0.5 * (4.41187e-4 + 0.012), rel=1e-4)
    with pytest.raises(ValueError):
        aa.section_cdl(aa.Section("plate", 0, 0, 0.01, 0.001, ""), 1.0, 10.0, NU)


def test_blade_segments():
    nodes, m, secs = aa.blade_segments(np.array([0.0, 0.1, 0.2]), np.array([0.06, 0.04, 0.02]), 0.5)
    # mid-chord line under the leading edge (z = 0): z = -c/2
    assert nodes == pytest.approx(np.array([[0.0, 0, -0.03], [0.1, 0, -0.02], [0.2, 0, -0.01]]))
    assert m.tolist() == [[0, 1], [1, 2]]
    # mid-length chord of each segment: 50 and 30 mm, thickness tc c
    assert [s.deep for s in secs] == pytest.approx([0.05, 0.03])
    assert [s.thin for s in secs] == pytest.approx([0.025, 0.015])
    assert secs[0].kind == "airfoil" and secs[0].label == "NACA 0050 c50"


def test_blade_download_hand_calc():
    # constant 40 mm chord, NACA 0050, 100 mm long, mid-chord at z = -0.02 m with the disk there (factor 1):
    # chord along the stream, c_d0 = 2 C_f (1 + 2 x 0.5 + 60 x 0.5^4) = 11.5 C_f, C_f = 0.074 / Re^0.2,
    # Re = 10 x 0.04 / 1.5e-5 = 26 667 -> C_f = 0.0096391, c_d0 = 0.110850
    # D = 1/2 rho V^2 c c_d0 L = 61.25 x 0.04 x 0.110850 x 0.1 = 0.027158 N
    nodes, m, secs = aa.blade_segments(np.array([0.0, 0.1]), np.array([0.04, 0.04]), 0.5)
    D, per = aa.download(nodes, m, secs, (0.05, 0.0), -0.02, 2.0, *UNIFORM, RHO, NU)
    cf = 0.074 / (10 * 0.04 / NU) ** 0.2
    assert D == pytest.approx(0.5 * RHO * 100 * 0.04 * 11.5 * cf * 0.1, rel=1e-9)
    assert D == pytest.approx(0.027158, rel=1e-4)
    assert per.sum() == pytest.approx(D)


def test_download_horizontal_and_inclined_rod():
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0, -0.1]])
    # 1/2 rho V^2 C_D d L = 0.5 * 1.225 * 100 * 1.1 * 0.002 * 0.1 = 0.013475 N (z = 0: factor 1)
    D, _ = aa.download(nodes, np.array([[0, 1]]), [rod(0.002)], (0.05, 0.0), 0.0, 2.0, *UNIFORM, RHO, NU)
    assert D == pytest.approx(0.013475, rel=1e-9)
    # a segment at 45 deg to the vertical: sin^3(45) of a horizontal one of the same length
    D45, _ = aa.download(nodes, np.array([[0, 2]]), [rod(0.002)], (0.05, 0.0), 0.0, 2.0, *UNIFORM, RHO, NU)
    L = math.hypot(0.1, 0.1)
    # z below the disk varies from 0 to 0.1 m: mean of (1 + z / sqrt(z^2 + 4))^2 over the segment
    z = (np.arange(24) + 0.5) / 24 * 0.1
    fac = np.mean((1 + z / np.sqrt(z * z + 4)) ** 2)
    assert D45 == pytest.approx(0.5 * RHO * 100 * 1.1 * 0.002 * L * math.sin(math.pi / 4) ** 3 * fac, rel=1e-9)
    # a vertical segment carries nothing
    D0, _ = aa.download(np.array([[0.0, 0, 0], [0, 0, -0.1]]), np.array([[0, 1]]), [rod(0.002)],
                        (0.0, 0.0), 0.0, 2.0, *UNIFORM, RHO, NU)
    assert D0 == pytest.approx(0.0, abs=1e-15)


def test_slipstream_speed():
    r_vi, v_i = np.array([0.02, 0.1]), np.array([5.0, 9.0])
    v = aa.slipstream_speed(np.array([0.01, 0.06, 0.1, 0.11]), np.array([0.1, 0.1, 0.0, 0.0]), 0.1, r_vi, v_i)
    # hub (rho < first station) and outside R: 0;  rho = 0.06: v_i = 7, z = R -> factor 1 + 1/sqrt 2
    assert v == pytest.approx([0.0, 7.0 * (1 + 1 / math.sqrt(2)), 9.0, 0.0])


def test_download_outside_disk_is_zero():
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    D, _ = aa.download(nodes, np.array([[0, 1]]), [rod(0.002)], (0.5, 0.0), 0.0, 0.2, *UNIFORM, RHO, NU)
    assert D == 0.0


def test_forward_drag_area():
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    m = np.array([[0, 1]])
    # flow normal to the rod: C_D d L = 1.1 * 0.002 * 0.1
    assert aa.forward_drag_area(nodes, m, [rod(0.002)], math.pi / 2, RHO, NU, 10.0) == pytest.approx(2.2e-4)
    # 45 deg in plan: sin^3
    assert aa.forward_drag_area(nodes, m, [rod(0.002)], math.pi / 4, RHO, NU, 10.0) == pytest.approx(
        2.2e-4 * math.sin(math.pi / 4) ** 3)
    # a blade with its chord vertical is broadside to a horizontal stream: 1.2 c L
    assert aa.forward_drag_area(nodes, m, [airfoil(0.01, 0.25)], math.pi / 2, RHO, NU, 10.0) == pytest.approx(
        1.2 * 0.01 * 0.1)


def test_member_force_direction():
    F = aa.member_force(np.zeros(3), np.array([0.1, 0, 0]), rod(0.002), np.array([3.0, 0, -4.0]), RHO, NU)
    # only the normal component (0, 0, -4) loads the segment
    assert F == pytest.approx([0, 0, -0.5 * RHO * 16 * 1.1 * 0.002 * 0.1])


def test_vertical_drag_area():
    # vertical stream on a horizontal rod: C_D d L; on a vertical rod: nothing
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0, -0.1]])
    m = np.array([[0, 1], [1, 2]])
    cda = aa.drag_area(nodes, m, [rod(0.002)] * 2, np.array([0, 0, -1.0]), RHO, NU, 10.0)
    assert cda == pytest.approx(1.1 * 0.002 * 0.1)


def test_exposed_fraction():
    assert aa.exposed_fraction(0.0, 0.1, -1.0) == 1.0
    assert aa.exposed_fraction(0.0, 0.1, 0.2) == 0.0
    assert aa.exposed_fraction(0.1, 0.0, 0.025) == pytest.approx(0.75)        # (0.1 - 0.025) / 0.1
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    m = np.array([[0, 1]])
    # three quarters of the rod outboard of x_min: 0.75 * 1.1 * 0.002 * 0.1
    assert aa.forward_drag_area(nodes, m, [rod(0.002)], math.pi / 2, RHO, NU, 10.0, x_min=0.025) == pytest.approx(
        0.75 * 2.2e-4)
