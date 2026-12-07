"""M4 structure: beam, vibration, laminate, impact, leg section."""

import math

import numpy as np
import pytest

from kestrel.m4_structure import beam


def test_tube_section():
    # pi/64 (0.020^4 - 0.018^4) = pi/64 * 5.5024e-8 = 2.7010e-9 m^4
    assert beam.tube_I(0.020, 0.018) == pytest.approx(2.70098e-9, rel=1e-5)
    assert beam.tube_area(0.020, 0.018) == pytest.approx(math.pi / 4 * (4e-4 - 3.24e-4))


def test_cantilever_deflection_and_stress():
    I = beam.tube_I(0.020, 0.018)
    # delta = F L^3 / (3 E I) = 10 * 0.008 / (3 * 70e9 * 2.70098e-9) = 1.4105e-4 m
    assert beam.tip_deflection(10.0, 0.2, 70e9, I) == pytest.approx(1.4105e-4, rel=1e-4)
    # sigma = F L c / I = 10 * 0.2 * 0.01 / 2.70098e-9 = 7.405 MPa
    assert beam.root_bending_stress(10.0, 0.2, 0.020, I) == pytest.approx(7.405e6, rel=1e-3)
    # tau = Q r / J, J = 2 I
    assert beam.torsion_stress(0.5, 0.020, I) == pytest.approx(0.5 * 0.01 / (2 * I))


def test_natural_frequency():
    E, I, mu, L = 70e9, beam.tube_I(0.020, 0.018), 0.09, 0.2
    exact = beam.f1_uniform(E, I, mu, L)
    assert exact == pytest.approx(1.875104**2 / (2 * math.pi * L**2) * math.sqrt(E * I / mu))
    # Rayleigh with no tip mass is within 1.5 % of the exact first mode
    assert beam.f1_tip_mass(E, I, mu, L, 0.0) == pytest.approx(exact, rel=0.015)
    # a heavy tip mass: f -> sqrt(3 E I / (m L^3)) / (2 pi)
    m = 10.0
    assert beam.f1_tip_mass(E, I, mu, L, m) == pytest.approx(math.sqrt(3 * E * I / (m * L**3)) / (2 * math.pi), rel=1e-3)


def test_laminate_quasi_isotropic():
    lay = [0, 45, -45, 90, 90, -45, 45, 0]
    r = beam.laminate_moduli(lay, 0.000125, 135e9, 10e9, 5e9, 0.3)
    assert r["t"] == pytest.approx(0.001)
    assert r["Ex"] == pytest.approx(r["Ey"], rel=1e-9)  # quasi-isotropic in-plane
    assert r["B_norm"] < 1e-6 * r["Ex"] * r["t"]  # symmetric: no coupling
    # isotropic laminate: G = E / (2 (1 + nu)) within rounding
    nu = 0.3  # just a sanity band, the exact QI nu is ~0.3
    assert r["Gxy"] == pytest.approx(r["Ex"] / (2 * (1 + nu)), rel=0.1)
    assert 40e9 < r["Ex"] < 60e9


def test_impact_energy_method():
    # F = m g (1 + sqrt(1 + 2 h / d_st)) = 9.81 (1 + sqrt(1001)) = 320.2 N
    assert beam.impact_force(1.0, 9.81, 1.0, 0.002) == pytest.approx(9.81 * (1 + math.sqrt(1001)))


def test_naca_section():
    s = beam.naca_section(0.1, 0.12)
    # area of a NACA 00xx section ~ 0.685 (t/c) c^2
    assert s["A"] == pytest.approx(0.685 * 0.12 * 0.01, rel=0.01)
    assert s["t"] == pytest.approx(0.012)
    assert s["I_strong"] > s["I_weak"] > 0
    assert 0.35 * 0.1 < s["xc"] < 0.45 * 0.1


def test_run_on_fixture(state_m1_m5, ctx_min):
    st = state_m1_m5
    di = ctx_min.di
    assert st["delta_tip"] <= 1e-3
    assert st["f1_ratio"] >= 1.3
    assert st["SF_min"] >= di.sf_static
    assert st["drop_ok"] is True
    assert np.isfinite(st["f1_arm"])
    # the chosen blade is the trade row ranked first (lowest J of the rows that pass)
    from kestrel import m4_structure as m4

    rows = st["arm_trade"]["rows"]
    best = min(rows, key=m4.fallback_key)
    arm = st["arm"]
    assert st["arm_option"] == best["key"] == arm["key"]
    assert (arm["c_root"], arm["taper"], arm["tc"]) == (pytest.approx(best["c_root"]), pytest.approx(best["taper"]),
                                                        pytest.approx(best["tc"]))
    assert arm["c_tip"] == pytest.approx(arm["c_root"] * arm["taper"])
    # hub geometry (layout.py rules): the box holds the boards and the root socket; the blade runs from the clamp
    hub = st["hub_params"]
    assert hub["side"] >= hub["board_bay"] + hub["t_web"] - 1e-12
    assert hub["side"] >= arm["tc"] * arm["c_root"] + 2 * arm["w_socket"] - 1e-12
    assert arm["r_root"] == pytest.approx(hub["side"] / 2 + hub["t_web"] / 2 + arm["L_socket"], abs=1e-9)
    assert arm["r_root"] + arm["L"] == pytest.approx(st["L_wheelbase"] / 2, rel=1e-9)
    # one blade runs from inside the socket to the stub in the pod: L_socket + L + r_floor
    assert arm["L_blade"] == pytest.approx(arm["L_socket"] + arm["L"] + arm["r_floor"])
    assert st["m_arm_blades"] == pytest.approx(di.n_rotors * arm["m_blade"])
    assert arm["m_blade"] > arm["m_root_in"] > 0 and arm["m_stub"] >= 0
    # landing gear: the fin top sits under the blade at the leg station, the height is top minus bottom
    leg = st["leg_params"]
    assert leg["height"] == pytest.approx(leg["z_top"] - leg["z_bottom"])
    assert leg["r"] == pytest.approx(arm["r_root"] + leg["x_arm"])
    assert leg["r"] >= di.payload.diameter / 2 + di.frame.leg_payload_gap - 1e-9 or leg["x_arm"] == 0.0
    assert np.isfinite(st["payload_limit_structure"])


def test_trade_grid_helpers(ctx_min):
    from kestrel import m4_structure as m4

    fd = ctx_min.di.frame
    assert m4._coarse([1, 2, 3, 4, 5]) == [1, 3, 5]
    assert m4._coarse([1, 2, 3, 4]) == [1, 3, 4]
    pts = m4.grid(ctx_min)
    assert len(pts) == np.prod([len(m4._coarse(sorted(getattr(fd, k)))) for k in m4.GRID_DIMS])
    # neighbours of an interior point: up to 3 values per dimension, the point itself included
    mid = tuple(sorted(getattr(fd, k))[len(getattr(fd, k)) // 2] for k in m4.GRID_DIMS)
    nb = m4.neighbours(ctx_min, mid)
    assert mid in nb and len(nb) <= 27
    # the smallest root chord is a grid edge; taper 1 (uniform chord) is the physical end and is not reported
    row = dict(zip(m4.GRID_DIMS, mid), c_root=min(fd.c_root), taper=1.0)
    edge = m4.on_grid_edge(ctx_min, row)
    assert any(e.startswith("c_root") and "min" in e for e in edge)
    assert not any(e.startswith("taper") for e in edge) or max(fd.taper) < 1.0


def test_fallback_ranking():
    from kestrel import m4_structure as m4

    rows = [{"ok": False, "margin": 0.9, "J": 0.01}, {"ok": True, "margin": 1.2, "J": 0.05},
            {"ok": True, "margin": 1.1, "J": 0.04}, {"ok": False, "margin": 0.95, "J": 0.08}]
    # a passing row beats every failing one; among passing rows the lowest J
    assert min(rows, key=m4.fallback_key) is rows[2]
    # none passes: the closest to passing
    assert min([rows[0], rows[3]], key=m4.fallback_key) is rows[3]


def test_pod_sleeve_follows_the_taper():
    """Pod sleeve, 2 r_floor long and centred on the motor axis: its outboard half sits on the stub (tip chord),
    its inboard half on the tapering blade (mean chord (c_in + c_tip) / 2)."""
    from types import SimpleNamespace

    from kestrel.m4_structure import blade as bl
    from kestrel.m4_structure import pod_parts

    a = SimpleNamespace(r_floor=0.02, pod_base_t=0.002, rho_pod=1100.0, w_s=0.0012)
    P1 = bl.unit_table(0.3)["P_out"]            # perimeter of the unit-chord NACA 0030 outline
    parts, m_pod, m_stub = pod_parts(a, 0.030, 0.034, 0.3, 1500.0, 1.0e-5)
    # floor: pi 0.02^2 x 0.002 x 1100 = 2.7646e-3 kg
    # sleeve: P1 x w_s x r_floor x rho x (c_tip + (c_in + c_tip) / 2) = P1 x 0.0264 x 0.062 = P1 x 1.6368e-3 kg
    assert m_pod == pytest.approx(2.7646e-3 + P1 * 1.6368e-3, rel=1e-4)
    assert m_stub == pytest.approx(1500.0 * 1.0e-5 * 0.02)            # 3.0e-4 kg
    assert sum(p[0] for p in parts) == pytest.approx(m_pod + m_stub)
    # no taper inside the sleeve: the prismatic sleeve P c_tip w_s 2 r_floor rho
    _, m0, _ = pod_parts(a, 0.030, 0.030, 0.3, 1500.0, 1.0e-5)
    assert m0 == pytest.approx(2.7646e-3 + P1 * 0.030 * 0.0012 * 0.04 * 1100.0, rel=1e-4)
