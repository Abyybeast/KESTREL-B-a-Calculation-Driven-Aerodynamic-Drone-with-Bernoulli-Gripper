"""Hub box girder (kestrel.m4_structure.box) and hub layout: hand calculations."""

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


def test_hub_geometry():
    from kestrel.m1_mass.layout import hub_side, plate_outline, root_radius

    # boards: 39.9 mm bay + 1 mm web = 40.9 mm;  a 38 mm socket fits -> the boards govern
    assert hub_side(0.0399, 0.001, 0.038) == pytest.approx(0.0409)
    # a 58 mm wide socket governs
    assert hub_side(0.0399, 0.001, 0.058) == pytest.approx(0.058)
    # root clamp: 20.45 + 0.5 + 30 mm socket = 50.95 mm from the centre
    assert root_radius(0.0409, 0.001, 0.030) == pytest.approx(0.05095)
    p = plate_outline(0.0409, 0.001, 0.05095, 0.006)
    # clip at 20.95 sqrt 2 + 6 = 35.628 mm; d = 50.95 sqrt 2 - 35.628 = 36.426 mm
    # area = 101.9^2 - 4 * 36.426^2 = 10383.6 - 5307.5 = 5076.1 mm^2
    assert p["half_side"] == pytest.approx(0.05095)
    assert p["r_clip"] == pytest.approx(0.035628, rel=1e-4)
    assert p["area"] == pytest.approx(5.0761e-3, rel=1e-4)
    # a plate that ends at the box (h sqrt 2 = r_clip) keeps its square
    assert plate_outline(0.04, 0.0, 0.020, 0.0)["area"] == pytest.approx(0.040**2)
