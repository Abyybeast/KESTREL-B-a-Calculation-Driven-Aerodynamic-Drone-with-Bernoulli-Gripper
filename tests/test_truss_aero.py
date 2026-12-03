"""Member-by-member truss aerodynamics (kestrel.m3_aero.truss_aero): hand calculations."""

import math

import numpy as np
import pytest

from kestrel.m3_aero import truss_aero as ta
from kestrel.m4_structure import truss as tr

RHO, NU = 1.225, 1.5e-5
UNIFORM = (np.array([0.0, 2.0]), np.array([10.0, 10.0]))   # 10 m/s everywhere inside R = 2 m


def test_deep_direction():
    assert ta.deep_direction(np.array([1.0, 0, 0])) == pytest.approx([0, 0, 1])
    d = ta.deep_direction(np.array([1.0, 0, 1.0]))
    assert d == pytest.approx([-1 / math.sqrt(2), 0, 1 / math.sqrt(2)])
    assert ta.deep_direction(np.array([0, 0, 2.0])) == pytest.approx([1, 0, 0])   # vertical member


def test_section_drag_areas():
    rod = tr.rod(0.002)
    assert ta.section_cdl(rod, 0.3, 10.0, NU) == pytest.approx(1.1 * 0.002)
    s = tr.strip(0.001, 0.010)
    # edge-on: 2.0 t + 2 (1.328 / sqrt(Re_w)) w, Re_w = 10 * 0.01 / 1.5e-5 = 6667 -> 0.0023253 m
    assert ta.section_cdl(s, 1.0, 10.0, NU) == pytest.approx(0.00232529, rel=1e-5)
    assert ta.section_cdl(s, 0.0, 10.0, NU) == pytest.approx(0.020)                 # broadside: 2.0 w
    a = tr.airfoil(0.010, 0.25)
    # chord along the flow: c * c_d0, c_d0 = 2 C_f (1 + 0.5 + 0.234) = 0.04412 at Re_c = 6667
    assert ta.section_cdl(a, 1.0, 10.0, NU) == pytest.approx(4.41187e-4, rel=1e-4)
    assert ta.section_cdl(a, 0.0, 10.0, NU) == pytest.approx(1.2 * 0.010)


def test_download_horizontal_and_inclined_rod():
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0, -0.1]])
    # 1/2 rho V^2 C_D d L = 0.5 * 1.225 * 100 * 1.1 * 0.002 * 0.1 = 0.013475 N (z = 0: factor 1)
    D, per = ta.download(nodes, np.array([[0, 1]]), [tr.rod(0.002)], (0.05, 0.0), 0.0, 2.0, *UNIFORM, RHO, NU)
    assert D == pytest.approx(0.013475, rel=1e-9)
    # a member at 45 deg to the vertical: sin^3(45) of a horizontal one of the same length
    D45, _ = ta.download(nodes, np.array([[0, 2]]), [tr.rod(0.002)], (0.05, 0.0), 0.0, 2.0,
                         np.array([0.0, 2.0]), np.array([10.0, 10.0]), RHO, NU)
    L = math.hypot(0.1, 0.1)
    # z below the disk varies from 0 to 0.1 m: mean of (1 + z / sqrt(z^2 + 4))^2 over the member
    z = (np.arange(24) + 0.5) / 24 * 0.1
    fac = np.mean((1 + z / np.sqrt(z * z + 4)) ** 2)
    assert D45 == pytest.approx(0.5 * RHO * 100 * 1.1 * 0.002 * L * math.sin(math.pi / 4) ** 3 * fac, rel=1e-9)
    # a vertical member carries nothing
    D0, _ = ta.download(np.array([[0.0, 0, 0], [0, 0, -0.1]]), np.array([[0, 1]]), [tr.rod(0.002)],
                        (0.0, 0.0), 0.0, 2.0, *UNIFORM, RHO, NU)
    assert D0 == pytest.approx(0.0, abs=1e-15)


def test_slipstream_speed():
    r_vi, v_i = np.array([0.02, 0.1]), np.array([5.0, 9.0])
    v = ta.slipstream_speed(np.array([0.01, 0.06, 0.1, 0.11]), np.array([0.1, 0.1, 0.0, 0.0]), 0.1, r_vi, v_i)
    # hub (rho < first station) and outside R: 0;  rho = 0.06: v_i = 7, z = R -> factor 1 + 1/sqrt 2
    assert v == pytest.approx([0.0, 7.0 * (1 + 1 / math.sqrt(2)), 9.0, 0.0])


def test_download_outside_disk_is_zero():
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    D, _ = ta.download(nodes, np.array([[0, 1]]), [tr.rod(0.002)], (0.5, 0.0), 0.0, 0.2, *UNIFORM, RHO, NU)
    assert D == 0.0


def test_forward_drag_area():
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    m = np.array([[0, 1]])
    # flow normal to the rod: C_D d L = 1.1 * 0.002 * 0.1
    assert ta.forward_drag_area(nodes, m, [tr.rod(0.002)], math.pi / 2, RHO, NU, 10.0) == pytest.approx(2.2e-4)
    # 45 deg in plan: sin^3
    assert ta.forward_drag_area(nodes, m, [tr.rod(0.002)], math.pi / 4, RHO, NU, 10.0) == pytest.approx(
        2.2e-4 * math.sin(math.pi / 4) ** 3)
    # an airfoil member with its chord vertical is broadside to a horizontal stream: 1.2 c L
    assert ta.forward_drag_area(nodes, m, [tr.airfoil(0.01, 0.25)], math.pi / 2, RHO, NU, 10.0) == pytest.approx(
        1.2 * 0.01 * 0.1)


def test_member_force_direction():
    F = ta.member_force(np.zeros(3), np.array([0.1, 0, 0]), tr.rod(0.002), np.array([3.0, 0, -4.0]), RHO, NU)
    # only the normal component (0, 0, -4) loads the member
    assert F == pytest.approx([0, 0, -0.5 * RHO * 16 * 1.1 * 0.002 * 0.1])


def test_vertical_drag_area():
    # vertical stream on a horizontal rod: C_D d L; on a vertical rod: nothing
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0, -0.1]])
    m = np.array([[0, 1], [1, 2]])
    cda = ta.drag_area(nodes, m, [tr.rod(0.002)] * 2, np.array([0, 0, -1.0]), RHO, NU, 10.0)
    assert cda == pytest.approx(1.1 * 0.002 * 0.1)


def test_shielded_inside_canopy():
    assert ta.exposed_fraction(0.0, 0.1, -1.0) == 1.0
    assert ta.exposed_fraction(0.0, 0.1, 0.2) == 0.0
    assert ta.exposed_fraction(0.1, 0.0, 0.025) == pytest.approx(0.75)        # (0.1 - 0.025) / 0.1
    nodes = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    m = np.array([[0, 1]])
    # three quarters of the rod outside the wall: 0.75 * 1.1 * 0.002 * 0.1
    assert ta.forward_drag_area(nodes, m, [tr.rod(0.002)], math.pi / 2, RHO, NU, 10.0, x_min=0.025) == pytest.approx(
        0.75 * 2.2e-4)
