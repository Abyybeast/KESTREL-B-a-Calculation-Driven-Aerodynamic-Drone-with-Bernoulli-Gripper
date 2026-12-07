"""M2 propulsion: momentum theory, BEMT, motor circuit, battery, catalog search."""

import math

import pytest

from kestrel.core.units import rpm_to_rad_s
from kestrel.m2_propulsion import bemt, wheelbase
from kestrel.m2_propulsion.battery import Battery, simple_endurance
from kestrel.m2_propulsion.motor import Motor

RHO, MU = 1.225, 1.789e-5


def test_momentum_theory():
    D = 0.3302
    A = math.pi * D**2 / 4  # 0.085633 m^2
    assert bemt.disk_area(D) == pytest.approx(A)
    # P_ideal = T^1.5 / sqrt(2 rho A) = 4.29^1.5 / sqrt(0.209801) = 19.40 W
    assert bemt.ideal_hover_power(4.29, D, RHO) == pytest.approx(19.40, rel=2e-3)
    # v_i = sqrt(T / (2 rho A)) = 4.522 m/s
    assert bemt.induced_velocity_hover(4.29, D, RHO) == pytest.approx(4.522, rel=2e-3)


@pytest.fixture(scope="module")
def prop13():
    return bemt.Prop(0.3302, 0.11176, 2)


def test_bemt_hover_physics(prop13):
    r1 = bemt.bemt_axial(prop13, rpm_to_rad_s(3000), RHO, MU)
    r2 = bemt.bemt_axial(prop13, rpm_to_rad_s(6000), RHO, MU)
    # T ~ omega^2 apart from Reynolds effects
    assert r2.T / r1.T == pytest.approx(4.0, rel=0.15)
    # a real prop is below ideal: 0.5 < FM < 0.85, and needs more than the ideal power
    for r in (r1, r2):
        assert 0.5 < r.FM < 0.85
        assert r.P > bemt.ideal_hover_power(r.T, prop13.D, RHO)
        assert r.P == pytest.approx(r.Q * r.omega, rel=1e-9)
    # 13 x 4.4 slow-flyer at 5000 rpm: thrust of order 7 N and about 55 W shaft power
    r = bemt.bemt_axial(prop13, rpm_to_rad_s(5000), RHO, MU)
    assert 5.5 < r.T < 9.0 and 40 < r.P < 75


def test_edgewise_limits(prop13):
    w = rpm_to_rad_s(5000)
    ax = bemt.bemt_axial(prop13, w, RHO, MU)
    e0 = bemt.bemt_edgewise(prop13, w, 0.0, 0.0, RHO, MU)
    assert e0.T == pytest.approx(ax.T, rel=0.06)  # uniform-inflow vs annulus inflow
    assert abs(e0.H) < 1e-9
    e = bemt.bemt_edgewise(prop13, w, 10.0, 0.1, RHO, MU)
    assert e.H > 0  # H-force opposes the edgewise flow
    assert e.T > e0.T  # translational lift
    assert e.mu_adv == pytest.approx(10 * math.cos(0.1) / (w * prop13.D / 2), rel=1e-6)


def test_motor_circuit():
    m = Motor(kv_rpm=1000, rm=0.1, i0=0.5, mass=0.1)
    # I = Q Kv_SI + I0 = 0.1 * 104.72 + 0.5 = 10.972 A; V = I Rm + omega / Kv_SI = 1.0972 + 9.5493 = 10.6465 V
    assert m.current(0.1) == pytest.approx(10.972, rel=1e-4)
    assert m.voltage(1000.0, 0.1) == pytest.approx(10.6465, rel=1e-4)
    assert m.efficiency(1000.0, 0.1) == pytest.approx(100.0 / (10.6465 * 10.972), rel=1e-4)
    # steady speed at a voltage: Q = k_Q w^2 must satisfy the circuit
    kq = 1e-6
    w = m.omega_at_voltage(12.0, kq)
    assert m.voltage(w, kq * w * w) == pytest.approx(12.0, rel=1e-6)


def test_battery():
    b = Battery(cells_s=4, cells_p=2, capacity_ah=5.0, v_nom=14.8, mass=0.5, c_cont=20, ir_cell=0.004, v_min_cell=3.0,
                name="t", dims=(0.1, 0.05, 0.03))
    assert b.r_pack == pytest.approx(4 * 0.004 / 2)
    assert b.energy_wh == pytest.approx(74.0)
    V, I = b.loaded_voltage(200.0)
    assert V * I == pytest.approx(200.0, rel=1e-9)
    assert V == pytest.approx(14.8 - I * 0.008)
    # PLAN formula: 0.8 * 5 Ah * 14.8 V / 200 W = 0.296 h = 1065.6 s
    assert simple_endurance(5.0, 14.8, 200.0, 0.8) == pytest.approx(1065.6)
    # I = 13.6 A is above the 1 h current (5 A): Peukert C_eff = C (C / I)^(k - 1)
    c_eff = 5.0 * (5.0 / I) ** 0.05
    assert b.endurance(200.0, 0.8, 1.05) == pytest.approx(0.8 * c_eff / I * 3600, rel=1e-9)
    # at 50 W (I < 5 A) Peukert does nothing
    _, I2 = b.loaded_voltage(50.0)
    assert b.endurance(50.0, 0.8, 1.05) == pytest.approx(0.8 * 5.0 / I2 * 3600, rel=1e-9)


def test_wheelbase_tip_clearance():
    # two props on the diagonal of a square: L sin 45 >= D (1 + c) -> L = 0.3302 * 1.1 / 0.7071 = 0.5137 m
    assert wheelbase(0.3302, 0.10) == pytest.approx(0.3302 * 1.1 / math.sin(math.pi / 4), rel=1e-6)


def test_wheelbase_hub_body_clearance():
    """Smallest wheelbase at which every disk clears the battery corners and the plates by the tip clearance."""
    from kestrel.m1_mass.layout import disk_body_gap, wheelbase_body_min

    # battery 130 x 43 mm, D = 330.2 mm, clearance 33.02 mm, plates 50 mm along the arm:
    # r = D/2 + clearance = 198.12 mm; corner (a, b) = (65, 21.5) mm; disk centre (c, c), c = L / (2 sqrt 2)
    # (c - a)^2 + (c - b)^2 = r^2  ->  c = [(a + b) + sqrt(2 r^2 - (a - b)^2)] / 2
    #   2 r^2 = 78.503069e-3, (a - b)^2 = 1.89225e-3, sqrt(76.610819e-3) = 276.7866 mm -> c = 181.6433 mm
    #   L_battery = 2 sqrt(2) c = 513.765 mm;   plates: L = 2 (h + r) = 2 (50 + 198.12) = 496.24 mm
    L = wheelbase_body_min(0.3302, 0.03302, (0.13, 0.043, 0.03), 0.05)
    assert L == pytest.approx(0.513765, rel=2e-5)
    assert disk_body_gap(L, 0.3302, (0.13, 0.043, 0.03), 0.05) == pytest.approx(0.03302, rel=1e-9)
    # plates reaching 100 mm govern: L = 2 (100 + 198.12) = 596.24 mm
    assert wheelbase_body_min(0.3302, 0.03302, (0.13, 0.043, 0.03), 0.10) == pytest.approx(0.59624, rel=1e-9)


def test_run_on_fixture(state_m1_m5, ctx_min):
    st = state_m1_m5
    assert st["prop_id"].startswith("tp_") and st["motor_id"].startswith("tm_")
    assert st["bemt_momentum_agreement"] <= ctx_min.di.bemt_tolerance
    assert st["T_max"] > st["T_hover"]
    assert st["omega_max"] > st["omega_hover"]
    assert 0 < st["throttle_hover"] < 1
    assert st["t_hover"] > st["t_hover_gripper"]
    assert st["k_T"] * st["omega_hover"] ** 2 == pytest.approx(st["T_hover"], rel=1e-6)
    assert st["L_wheelbase"] >= st["L_wheelbase_prop"] - 1e-12
    assert st["L_wheelbase"] == pytest.approx(max(st["L_wheelbase_prop"], st["L_wheelbase_body"]), rel=1e-12)
