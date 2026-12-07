"""Blade arm mechanics (kestrel.m4_structure.blade): every equation against a hand calculation."""

import math

import numpy as np
import pytest

from kestrel.m4_structure import blade as bl

RECT = np.array([[0.0, -0.005], [0.04, -0.005], [0.04, 0.005], [0.0, 0.005]])   # b = 40 mm (u), h = 10 mm (v)


def circle(R: float, n: int = 720) -> np.ndarray:
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([R + R * np.cos(a), R * np.sin(a)])


def test_polygon_integrals_rectangle():
    p = bl.polygon_props(RECT)
    assert p["A"] == pytest.approx(4e-4)                      # b h
    assert p["S_u"] == pytest.approx(8e-6)                    # h b^2 / 2
    assert p["I_uu"] == pytest.approx(2.13333e-7, rel=1e-5)   # h b^3 / 3
    assert p["I_vv"] == pytest.approx(3.33333e-9, rel=1e-5)   # b h^3 / 12
    assert p["perimeter"] == pytest.approx(0.1)


def test_erode_rectangle():
    # every edge moves in by 1 mm: 38 x 8 mm
    q = bl.erode(RECT, 0.001)
    assert bl.polygon_props(q)["A"] == pytest.approx(3.04e-4)
    assert len(bl.erode(RECT, 0.006)) == 0                    # thicker than half the height: nothing left


def test_hollow_rectangle_section():
    s = bl.hollow_section(RECT, 0.001)
    assert s.A == pytest.approx(9.6e-5)                       # 4e-4 - 3.04e-4
    assert s.u_c == pytest.approx(0.02)
    # (b^3 h - b_i^3 h_i) / 12 = (6.4e-7 - 0.038^3 * 0.008) / 12
    assert s.I_yy == pytest.approx(1.67520e-8, rel=1e-4)
    # (b h^3 - b_i h_i^3) / 12 = (4e-8 - 0.038 * 0.008^3) / 12
    assert s.I_zz == pytest.approx(1.71200e-9, rel=1e-4)
    # Bredt on the mean of the outer and inner contours: A_m = 3.52e-4, P_m = 0.096, J = 4 A_m^2 t / P_m
    assert s.A_m == pytest.approx(3.52e-4)
    assert s.P_m == pytest.approx(0.096)
    assert s.J == pytest.approx(5.16267e-9, rel=1e-4)
    assert s.tau(2.0) == pytest.approx(2.0 / (2 * 3.52e-4 * 0.001))
    # the midline rectangle 39 x 9 mm gives 5.1334e-9: the mean contour is within 1 %
    assert s.J == pytest.approx(5.1334e-9, rel=0.01)


def test_hollow_circle_section():
    R, t = 0.010, 0.001
    s = bl.hollow_section(circle(R), t)
    assert s.A == pytest.approx(math.pi * (R**2 - (R - t) ** 2), rel=1e-3)           # 5.969e-5
    assert s.I_yy == pytest.approx(2.70098e-9, rel=1e-3)                             # pi/64 (20^4 - 18^4) mm^4
    assert s.I_zz == pytest.approx(2.70098e-9, rel=1e-3)
    Rm = R - t / 2
    assert s.J == pytest.approx(2 * math.pi * Rm**3 * t, rel=0.01)                   # thin tube 2 pi R^3 t


def test_naca_outline():
    # closed trailing edge: int_0^1 y/(5 tc) = 0.2969 (2/3) - 0.126/2 - 0.3516/3 + 0.2843/4 - 0.1036/5 = 0.068088
    # outer area = 2 * 5 * 0.068088 tc c^2 = 0.68088 tc c^2
    s = bl.section(0.1, 0.3, 0.001)
    assert s.A_out == pytest.approx(0.68088 * 0.3 * 0.01, rel=3e-3)
    up = bl.naca_upper(0.3)
    assert up[0, 1] == 0.0 and up[-1, 1] == 0.0
    assert up[:, 1].max() == pytest.approx(0.15, rel=2e-3)                          # half the thickness
    P = bl.outline(0.1, 0.3)
    assert bl.polygon_props(P)["A"] > 0                                              # counter-clockwise
    # thin wall: material area ~ wall x outer perimeter (slightly less, the inner contour is shorter)
    assert s.A == pytest.approx(0.001 * s.P_out, rel=0.03)
    # a wall thicker than the section: solid, the whole outline
    solid = bl.section(0.1, 0.3, 0.05)
    assert solid.solid and solid.A == pytest.approx(solid.A_out)


def test_section_fast_matches_exact():
    for c, tc, t in ((0.05, 0.3, 0.0007), (0.08, 0.5, 0.0005), (0.03, 0.2, 0.0015)):
        a, b = bl.section(c, tc, t), bl.section_fast(c, tc, t)
        for k in ("A", "u_c", "I_yy", "I_zz", "J"):
            assert getattr(b, k) == pytest.approx(getattr(a, k), rel=5e-3), (c, tc, t, k)


def test_chord_taper():
    assert bl.chord(0.0, 0.2, 0.06, 0.5) == pytest.approx(0.06)
    assert bl.chord(0.2, 0.2, 0.06, 0.5) == pytest.approx(0.03)
    assert bl.chord(0.1, 0.2, 0.06, 0.5) == pytest.approx(0.045)


def test_internal_forces():
    up = bl.Load(np.array([0.2, 0.0, 0.03]), np.array([0.0, 0.0, 10.0]), np.zeros(3))
    # at x = 0.05 about (0.05, 0, -0.01): r = (0.15, 0, 0.04), M = r x F = (0, -1.5, 0)
    assert bl.internal(0.05, -0.01, [up]) == pytest.approx([0.0, 0.0, -1.5, 0.0])
    side = bl.Load(np.array([0.1, 0.0, -0.08]), np.array([0.0, 5.0, 0.0]), np.array([0.0, 0.0, 0.2]))
    # at x = 0 about (0, 0, -0.02): r = (0.1, 0, -0.06), r x F = (0.3, 0, 0.5); couple adds 0.2 to M_z
    assert bl.internal(0.0, -0.02, [side]) == pytest.approx([0.0, 0.3, 0.0, 0.7])
    assert bl.internal(0.15, -0.02, [side]) == pytest.approx([0.0, 0.0, 0.0, 0.0])   # outboard of the load


def test_point_stress_and_strength():
    sec = bl.Section(0.05, 0.3, 0.001, 1e-4, 0.02, 2e-9, 1e-10, 3e-4, 0.1, 1e-9, 7e-4, 0.11)
    # 100 / 1e-4 + (-1.5)(0.02) / 2e-9 - 0.5 (0.003) / 1e-10 = 1e6 - 1.5e7 - 1.5e7
    s = bl.point_stress(sec, np.array([100.0, 0.0, -1.5, 0.5]), np.array([0.003]), np.array([0.02]))
    assert s[0] == pytest.approx(-2.9e7)
    # SF = 1 / sqrt((s / s_allow)^2 + (tau / tau_allow)^2): 100 MPa tension -> 0.559, 200 MPa compression -> 0.8333
    assert bl.strength_sf(np.array([100e6, -200e6]), 40e6, 400e6, 300e6, 80e6) == pytest.approx(1.2)
    # 4 pi^2 50e9 / (12 * 0.91) * (1/90)^2 = 22.32 MPa
    assert bl.plate_buckling_stress(50e9, 0.3, 0.001, 0.090) == pytest.approx(22.316e6, rel=1e-4)


def test_compressed_arc():
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    # points 2, 3 compressed; zero crossings at the middle of edges 1-2 and 3-0: 0.5 + 1 + 0.5
    assert bl.compressed_arc(sq, np.array([1.0, 1.0, -1.0, -1.0])) == pytest.approx((2.0, 1.0))
    # points 1-3: (1 - 1/3) + 1 + 1 + 2/3
    assert bl.compressed_arc(sq, np.array([1.0, -2.0, -2.0, -2.0])) == pytest.approx((10.0 / 3.0, 2.0))
    assert bl.compressed_arc(sq, np.array([1.0, 1.0, 1.0, 1.0])) == (0.0, 0.0)


def test_tip_deflection():
    x = np.linspace(0.0, 0.2, 9)
    # F L^3 / (3 EI) = 10 * 0.008 / 150
    assert bl.tip_deflection(x, np.full(8, 50.0), 10.0) == pytest.approx(5.33333e-4, rel=1e-6)
    # EI 100 on the root half, 25 on the tip half: F L^3 / 3 (7/8 / EI_1 + 1/8 / EI_2) = 3.6667e-4
    assert bl.tip_deflection(np.array([0.0, 0.1, 0.2]), np.array([100.0, 25.0]), 10.0) == pytest.approx(3.66667e-4,
                                                                                                         rel=1e-6)
    # a load at x = 0.1 (node 4): F a^3 / (3 EI) = 10 * 0.001 / 150
    assert bl.tip_deflection(x, np.full(8, 50.0), 10.0, node=4) == pytest.approx(6.66667e-5, rel=1e-6)


def test_bending_modes():
    L, EI, mu = 0.2, 50.0, 0.05
    x = np.linspace(0.0, L, 25)
    # 1.875104^2 / (2 pi L^2) sqrt(EI / mu) = 442.4 Hz
    f = bl.vertical_modes(x, np.full(24, EI), np.full(24, mu), 0.0, 0.0)
    assert f[0] == pytest.approx(1.875104**2 / (2 * math.pi * L**2) * math.sqrt(EI / mu), rel=1e-4)
    # tip mass equal to the beam mass: beta L = 1.24792 (Blevins, cantilever with tip mass, M / (m L) = 1)
    f = bl.vertical_modes(x, np.full(24, EI), np.full(24, mu), mu * L, 0.0)
    assert f[0] == pytest.approx(1.24792**2 / (2 * math.pi * L**2) * math.sqrt(EI / mu), rel=2e-4)


def test_lateral_torsion_coupling():
    L, EI, GJ, m, e, Ix = 0.2, 20.0, 10.0, 0.1, 0.03, 1e-4
    x = np.linspace(0.0, L, 13)
    n = 12
    tiny = np.full(n, 1e-6)
    # massless beam: tip springs k_v = 3 EI / L^3 = 7500 N/m and k_t = GJ / L = 50 N m/rad.  Mass matrix of the tip
    # body in (v, phi): [[m, -m e], [-m e, m e^2 + Ix]]; det(K - w^2 M) = 0:
    # m Ix w^4 - (k_v (m e^2 + Ix) + k_t m) w^2 + k_v k_t = 0
    kv, kt = 3 * EI / L**3, GJ / L
    A, B, C = m * Ix, kv * (m * e * e + Ix) + kt * m, kv * kt
    w2 = (B - math.sqrt(B * B - 4 * A * C)) / (2 * A)
    f = bl.lateral_torsion_modes(x, np.full(n, EI), np.full(n, GJ), tiny, tiny * 1e-4, m, e, Ix, 0.0)
    assert f[0] == pytest.approx(math.sqrt(w2) / (2 * math.pi), rel=1e-3)            # 40.56 Hz
    # the coupling lowers the sway mode below the pure bending one, sqrt(k_v / m) / 2 pi = 43.59 Hz
    assert f[0] < math.sqrt(kv / m) / (2 * math.pi)
    # no offset: bending and twist separate; the twist mode is sqrt(k_t / Ix) / 2 pi = 112.5 Hz
    f0 = bl.lateral_torsion_modes(x, np.full(n, EI), np.full(n, GJ), tiny, tiny * 1e-4, m, 0.0, Ix, 0.0)
    assert f0[0] == pytest.approx(math.sqrt(kv / m) / (2 * math.pi), rel=1e-3)
    assert f0[1] == pytest.approx(math.sqrt(kt / Ix) / (2 * math.pi), rel=1e-3)
    # 1 / (0.1 / 20 + 0.1 / 10)
    assert bl.torsion_spring(np.array([0.0, 0.1, 0.2]), np.array([20.0, 10.0])) == pytest.approx(66.6667, rel=1e-5)


def test_tip_body():
    b = bl.tip_body([(0.1, 0.02, 1e-5, 2e-5), (0.02, 0.04, 5e-5, 1e-4)])
    assert b["m"] == pytest.approx(0.12)
    assert b["z"] == pytest.approx(0.0028 / 0.12)
    # 1e-5 + 5e-5 + 0.1 (0.02 - 0.023333)^2 + 0.02 (0.04 - 0.023333)^2
    assert b["I_h"] == pytest.approx(6.66667e-5, rel=1e-5)
    assert b["I_v"] == pytest.approx(1.2e-4)


def test_socket_rules():
    # two M3 bolts in a row, 2 d edge distance at each end, 3 d pitch: (2 * 2 + 3) * 3 mm
    L, gov = bl.socket_length(0.003, 2.0, 3.0, 5.5, 0.06, 0.14, 5e6, 2.0)
    assert L == pytest.approx(0.021) and gov == "bolt row"
    # bond: 2 (2 * 500 / 0.06) / (5e6 * 0.07) = 0.095238 m
    L, gov = bl.socket_length(0.003, 2.0, 3.0, 500.0, 0.06, 0.14, 5e6, 2.0)
    assert L == pytest.approx(0.0952381, rel=1e-6) and gov == "bond"
    # hypot(4 / (0.05 * 2), 20 / 4) = hypot(40, 5)
    assert bl.socket_bolt_load(4.0, 0.05, 20.0) == pytest.approx(40.3113, rel=1e-5)
