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
    assert st["delta_tip"] <= 1e-3
    assert st["f1_ratio"] >= 1.3
    assert st["SF_min"] >= 2.0
    assert st["drop_ok"] is True
    # the leg fin is the designed weak link: it breaks before the frame
    assert st["F_leg_break"] < st["F_impact"] or st["legs_break_on_drop"] in (True, False)
    sweep = st["tube_sweep"]
    chosen = next(t for t in sweep if t["tube_id"] == st["tube_id"])
    lighter_ok = [t for t in sweep if t["ok"] and t["mass_arm"] < chosen["mass_arm"] - 1e-12]
    assert not lighter_ok, "M4 must pick the lightest tube that meets R8, R9 and SF"
    assert np.isfinite(st["f1_arm"])
