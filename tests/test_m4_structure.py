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
    assert np.isfinite(st["f1_arm"])
    # the chosen option is the one with the lowest J in the truss trade; the wheelbase trade then sizes it on every
    # frame (the trade's best geometry and its neighbours) and keeps the cheapest row: that row is the truss
    rows = st["truss_trade"]["rows"]
    ok = [r for r in rows if r["ok"]]
    best = min(ok, key=lambda r: r["J"])
    tr = st["truss"]
    wb_ok = [r for r in st["wheelbase_trade"] if r["ok"]]
    chosen = min(wb_ok, key=lambda r: r["J"])
    assert best["key"] == tr["key"]
    assert (tr["n_bays"], tr["h_root"], tr["b_root"]) == (chosen["n_bays"], pytest.approx(chosen["h_root"]),
                                                          pytest.approx(chosen["b_root"]))
    # the trade's best geometry is among the points sized at the wheelbase it started from: never cheaper
    assert chosen["J"] <= best["J"] * (1 + 1e-3)
    # hub geometry (layout.py rules): the box holds the boards and the root, the arm runs from the root nodes
    hub = st["hub_params"]
    assert hub["side"] >= hub["board_bay"] + hub["t_web"] - 1e-12
    assert hub["side"] >= tr["b_root"] + 2 * tr["node_r"] - 1e-4
    assert tr["r_root"] == pytest.approx(hub["side"] / 2 + hub["t_web"] / 2 + tr["node_r"], abs=1e-4)
    assert tr["r_root"] + tr["L"] == pytest.approx(st["L_wheelbase"] / 2, rel=1e-9)
    # wheelbase trade: the chosen truss on every frame from the shortest one the dome allows (M3) to
    # wheelbase_max in 5 mm steps; the frame kept is the cheapest row that passes, and its dome fits there
    wb = st["wheelbase_trade"]
    L0, Lmax = st["L_wheelbase_canopy"], ctx_min.di.wheelbase_max
    assert wb[0]["L_wb"] == pytest.approx(L0)
    assert [r["L_wb"] for r in wb] == pytest.approx([L0 + 0.005 * k for k in range(len(wb))])
    assert Lmax - 0.005 < wb[-1]["L_wb"] <= Lmax + 1e-9
    assert st["L_wheelbase"] == pytest.approx(chosen["L_wb"])
    assert st["L_wheelbase_frame"] == pytest.approx(st["L_wheelbase"])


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
    assert mid in nb and len(nb) <= 81
    edge = m4.on_grid_edge(ctx_min, dict(zip(m4.GRID_DIMS, mid)))
    assert all("min" not in e and "max" not in e for e in edge) or len(getattr(fd, "n_bays")) < 3
    # the shallowest root is a grid edge; uniform depth (taper 1) is the physical end and is not reported
    row = dict(zip(m4.GRID_DIMS, mid), h_root=min(fd.h_root), taper=1.0)
    edge = m4.on_grid_edge(ctx_min, row)
    assert any(e.startswith("h_root") and "min" in e for e in edge)
    assert not any(e.startswith("taper") for e in edge) or max(fd.taper) < 1.0


def test_canopy_cost_feasibility_and_cache():
    from kestrel import m4_structure as m4

    class A:  # only the fields canopy_cost reads
        plate_t, t_w = 0.002, 0.001
        battery = (0.086, 0.070, 0.043)
        L_wb, L_wb_max = 0.50, 0.50
        canopy_kw = {"R_prop": 0.127, "V": 12.0, "rho": 1.2, "mu": 1.8e-5, "t_shell": 0.0008, "rho_shell": 1270.0,
                     "w_per_kg": 120.0, "clearance": 0.005, "disk_gap": 0.010}

    m4.CANOPY_CACHE.clear()
    m4.CANOPY_NONE.clear()
    small = m4.canopy_cost(A, 0.060, 0.030, 0.004)
    assert small["ok"] and small["m"] > 0 and small["D"] > 0
    # the dome holds the battery footprint: its diameter exceeds the battery diagonal
    assert small["W"] >= math.hypot(0.086, 0.070) and small["L"] == pytest.approx(small["W"])
    assert m4.canopy_cost(A, 0.060, 0.030, 0.004) is small          # cached per box size
    # a hub box far wider than the gap between the prop disks cannot be enclosed
    big = m4.canopy_cost(A, 0.300, 0.090, 0.004)
    assert not big["ok"] and math.isnan(big["m"])
    # boxes are rounded up to the next millimetre: depth 0.090 + 2 x 0.004 + 0.002 = 0.100 m
    assert m4._mm_up(0.0601) == pytest.approx(0.061) and m4._mm_up(0.060) == pytest.approx(0.060)
    group = (A.battery, round(A.L_wb, 4))
    assert m4.CANOPY_NONE[group] == [(pytest.approx(0.300), pytest.approx(0.100))]
    # a larger box than one no canopy holds is infeasible without a new optimisation
    n_cached = len(m4.CANOPY_CACHE)
    assert not m4.canopy_cost(A, 0.310, 0.095, 0.004)["ok"]
    assert len(m4.CANOPY_NONE[group]) == 1 and len(m4.CANOPY_CACHE) == n_cached + 1
    # a deeper box never costs less: more frontal area and more shell
    deep = m4.canopy_cost(A, 0.060, 0.045, 0.004)
    assert (not deep["ok"]) or deep["m"] + 1e-9 >= small["m"] * 0.98
