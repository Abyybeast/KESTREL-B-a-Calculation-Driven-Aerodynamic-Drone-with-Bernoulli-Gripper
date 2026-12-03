"""Hub box girder and canopy ribs (kestrel.m4_structure.box): hand calculations."""

import math

import pytest

from kestrel.m4_structure import box

PLATE = {"E": 50e9, "nu": 0.3, "sigma_t": 450e6, "sigma_c": 400e6, "tau": 80e6, "bearing": 250e6, "rho": 1550.0}
BOLT = {"tau": 380e6}


def test_plate_and_web_buckling():
    # 4 pi^2 50e9 / (12 * 0.91) * (1/90)^2 = 22.32 MPa  (1 mm plate, 90 mm wide)
    assert box.plate_buckling_stress(50e9, 0.3, 0.001, 0.090) == pytest.approx(22.316e6, rel=1e-4)
    # k_s = 5.35 + 4 (40/90)^2 = 6.1401 (a >= h);  4 + 5.35 (90/40)^2 = 31.084 (a < h)
    assert box.shear_buckling_coefficient(0.040, 0.090) == pytest.approx(6.14012, rel=1e-5)
    assert box.shear_buckling_coefficient(0.090, 0.040) == pytest.approx(31.0844, rel=1e-5)
    # tau_cr = 6.1401 pi^2 50e9 / 10.92 * (1/40)^2 = 173.4 MPa
    assert box.shear_buckling_stress(50e9, 0.3, 0.001, 0.040, 0.090) == pytest.approx(173.42e6, rel=1e-4)


def test_girder_formulas():
    assert box.flange_force(4.0, 0.04) == pytest.approx(100.0)
    assert box.web_shear_stress(30.0, 0.04, 0.001) == pytest.approx(375e3)       # 30 / (2 * 0.04 * 0.001)
    assert box.bredt_shear_flow(2.0, 0.01) == pytest.approx(100.0)               # 2 / (2 * 0.01)
    assert box.bearing_stress(200.0, 0.003, 0.001) == pytest.approx(66.667e6, rel=1e-4)
    assert box.bolt_shear_stress(200.0, 0.003) == pytest.approx(28.294e6, rel=1e-4)


def test_size_hub():
    r = box.size_hub(M_root=4.0, V_root=30.0, T_torsion=0.5, R_node=150.0, side=0.09, h_box=0.040,
                     b_root=0.05, t_plate=0.001, plate=PLATE, web_t_options=[0.0015, 0.001], bolt_d=0.003,
                     bolt=BOLT, node_bearing=90e6, sf=2.0)
    assert r["F_flange"] == pytest.approx(100.0)
    # flange at the root: 400e6 * 0.05 * 0.001 / 100 = 200
    assert r["SF"]["flange strength at the root"] == pytest.approx(200.0)
    # buckling: 22.316 MPa / (100 / (0.09 * 0.001)) = 20.08
    assert r["SF"]["top flange buckling"] == pytest.approx(22.316e6 / (100 / 9e-5), rel=1e-4)
    # torsion: q = 0.5 / (2 * 0.09 * 0.04) = 69.44 N/m
    assert r["shear_flow_torsion"] == pytest.approx(69.444, rel=1e-4)
    # one web takes the arm shear: 30 / (0.039 * 0.001) + 69.44 / 0.001 = 0.8387 MPa -> SF 95.4
    assert r["SF"]["web shear"] == pytest.approx(80e6 / (30 / 3.9e-5 + 69.444 / 0.001), rel=1e-4)
    assert r["t_web"] == 0.001                                  # thinnest web passes
    assert r["h_web"] == pytest.approx(0.039)
    assert r["m_webs"] == pytest.approx(4 * 0.09 * 0.039 * 0.001 * 1550, rel=1e-6)
    assert r["t_lug"] == pytest.approx(2 * 150 / (0.003 * 90e6))
    assert r["ok"]


def test_canopy_skin_strip():
    # q = 276 Pa, s = 100 mm, t = 0.8 mm PETG: sigma = 276 * 0.01 / (2 * 6.4e-7) = 2.156 MPa
    sig, w = box.clamped_strip(276.0, 0.1, 0.0008, 2e9, 0.38)
    assert sig == pytest.approx(2.15625e6)
    # w = (1 - 0.1444) * 276 * 1e-4 / (32 * 2e9 * 5.12e-10) = 0.7207 mm
    assert w == pytest.approx(7.2066e-4, rel=1e-4)
    s, gov = box.rib_spacing(276.0, 0.0008, 2e9, 0.38, 45e6, 2.0)
    # stress limit 0.8e-3 sqrt(2 * 45e6 / 552) = 323 mm; deflection limit (32 E t^4 / ((1-nu^2) q))^(1/4) = 102.6 mm
    assert (s, gov) == (pytest.approx(0.102646, rel=1e-4), "deflection")
    sig, w = box.clamped_strip(276.0, s, 0.0008, 2e9, 0.38)
    assert w == pytest.approx(0.0008, rel=1e-9)


def test_ring_and_rib():
    # ring 0.8 x 10 mm, R = 60 mm: 3 * 2e9 * 6.667e-11 / 2.16e-4 = 1851.9 N/m
    assert box.ring_buckling_load(2e9, 0.0008 * 0.01**3 / 12, 0.06) == pytest.approx(1851.85, rel=1e-5)
    # I = 2 * 276 * 0.1 * 0.06^3 / (3 * 2e9) = 1.9872e-12 -> d = (12 I / 1.6e-3)^(1/3) = 2.461 mm
    assert box.rib_depth(276.0, 0.1, 0.06, 2e9, 0.0016, 2.0) == pytest.approx(2.46094e-3, rel=1e-5)
    assert box.ellipse_max_radius(0.05, 0.03) == pytest.approx(0.083333, rel=1e-5)
    assert box.ellipse_perimeter(0.05, 0.05) == pytest.approx(2 * math.pi * 0.05)
    assert box.ellipse_perimeter(0.05, 0.03) == pytest.approx(0.255270, rel=1e-5)


def test_size_ribs():
    r = box.size_ribs(L=0.30, W=0.10, H=0.06, t_skin=0.0008, q=276.0, E=2e9, nu=0.38, sigma_allow=45e6,
                      rho=1270.0, t_rib=0.0016, d_min=0.004, sf=2.0)
    # spacing 102.6 mm max -> 3 bays of 100 mm, 2 ribs
    assert r["n_ribs"] == 2 and r["spacing"] == pytest.approx(0.1)
    assert r["depth"] == pytest.approx(0.004)                   # d_min governs (2.46 mm from buckling)
    # ring between (49.2, 29.2) and (45.2, 25.2) mm: pi (1436.64 - 1139.04) = 934.94 mm^2, x 1.6 mm x 1270
    assert box.ring_area(0.05, 0.03, 0.0008, 0.004) == pytest.approx(9.3494e-4, rel=1e-4)
    assert r["m_ribs"] == pytest.approx(2 * 9.3494e-4 * 0.0016 * 1270, rel=1e-4)
    assert r["w_skin"] <= 0.0008
    # ribs at s = 0.1 and 0.2 m with the section scaled by 0.8 and 0.5: the second ring is the smaller
    r2 = box.size_ribs(L=0.30, W=0.10, H=0.06, t_skin=0.0008, q=276.0, E=2e9, nu=0.38, sigma_allow=45e6,
                       rho=1270.0, t_rib=0.0016, d_min=0.004, sf=2.0, shape=lambda s: 0.8 if s < 0.15 else 0.5)
    assert r2["f_ribs"] == [0.8, 0.5]
    a1 = box.ring_area(0.04, 0.024, 0.0008, 0.004)
    a2 = box.ring_area(0.025, 0.015, 0.0008, 0.004)
    assert r2["m_ribs"] == pytest.approx((a1 + a2) * 0.0016 * 1270)
    # a section too small for the ring holds none: 15 x 9 mm minus skin and depth leaves a negative axis
    assert box.ring_area(0.0075, 0.0045, 0.0008, 0.004) == 0.0


def test_hub_geometry():
    from kestrel.m1_mass.layout import hub_side, plate_outline, root_radius

    # boards: 35.9 + 2 x 2 mm bay + 1 mm web = 40.9 mm;  arm root 30 + 2 x 4 = 38 mm -> the boards govern
    assert hub_side(0.0399, 0.001, 0.030, 0.004) == pytest.approx(0.0409)
    # a 50 mm root needs 58 mm
    assert hub_side(0.0399, 0.001, 0.050, 0.004) == pytest.approx(0.058)
    # root nodes: 20.45 + 0.5 + 4 = 24.95 mm from the centre
    assert root_radius(0.0409, 0.001, 0.004) == pytest.approx(0.02495)
    p = plate_outline(0.0409, 0.001, 0.02495, 0.006)
    # half side 30.95 mm; clip at 20.95 sqrt 2 + 6 = 35.628 mm; d = 30.95 sqrt 2 - 35.628 = 8.142 mm
    # area = 61.9^2 - 4 * 8.142^2 = 3831.6 - 265.2 = 3566.4 mm^2
    assert p["half_side"] == pytest.approx(0.03095)
    assert p["r_clip"] == pytest.approx(0.035628, rel=1e-4)
    assert p["area"] == pytest.approx(3.5664e-3, rel=1e-4)
    # a plate that ends at the box (h sqrt 2 = r_clip) keeps its square
    assert plate_outline(0.04, 0.0, 0.020, 0.0)["area"] == pytest.approx(0.040**2)
