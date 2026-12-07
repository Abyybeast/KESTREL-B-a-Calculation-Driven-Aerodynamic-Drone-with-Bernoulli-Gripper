"""M5 gripper: radial-flow model, fan/system operating point, stability, vortex option."""

import math

import numpy as np
import pytest

from kestrel.m5_gripper import radial as rd

RHO, MU = 1.225, 1.789e-5
R, R0 = 0.048, 0.006


def test_velocity_and_continuity():
    Q, h = 2e-3, 0.5e-3
    assert rd.u(0.02, Q, h) == pytest.approx(Q / (2 * math.pi * 0.02 * h))
    # Q through any circle is the same
    for r in (0.01, 0.03, 0.048):
        assert rd.u(r, Q, h) * 2 * math.pi * r * h == pytest.approx(Q)


@pytest.mark.parametrize("h,Q", [(0.2e-3, 0.5e-3), (0.5e-3, 2e-3), (1.0e-3, 3e-3)])
def test_closed_form_matches_integration(h, Q):
    assert rd.lift(h, Q, R0, R, RHO, MU) == pytest.approx(rd.lift_numeric(h, Q, R0, R, RHO, MU), rel=5e-3)


def test_viscous_limit():
    # rho -> 0: only the viscous push remains, F = -12 mu Q / h^3 [ (R^2 - r0^2)/4 - r0^2/2 ln(R/r0) ]
    #           minus the (viscous) plenum pressure on the inlet disc
    h, Q = 0.1e-3, 1e-4
    visc = 12 * MU * Q / h**3 * ((R**2 - R0**2) / 4 - 0.5 * R0**2 * math.log(R / R0))
    p_r0 = 6 * MU * Q / (math.pi * h**3) * math.log(R / R0)
    assert rd.lift(h, Q, R0, R, 1e-12, MU) == pytest.approx(-visc - p_r0 * math.pi * R0**2, rel=1e-6)


def test_operating_point_on_fan_curve():
    fan = rd.FanCurve([0, 1e-3, 2e-3, 3e-3, 3.5e-3], [6000, 5400, 4000, 1600, 0])
    for h in (0.2e-3, 0.6e-3, 1.5e-3):
        q = rd.operating_q(fan, h, R0, R, RHO, MU, 0.2, 1.0, 0.02)
        assert fan(q) == pytest.approx(rd.system_dp(q, h, R0, R, RHO, MU, 0.2, 1.0, 0.02), rel=1e-5)
    # wider gap -> less resistance -> more flow
    assert rd.operating_q(fan, 1.5e-3, R0, R, RHO, MU, 0.2, 1.0, 0.02) > rd.operating_q(fan, 0.2e-3, R0, R, RHO, MU, 0.2, 1.0, 0.02)


def test_lift_curve_has_peak_and_stable_branch():
    fan = rd.FanCurve([0, 1e-3, 2e-3, 3e-3, 3.5e-3], [6000, 5400, 4000, 1600, 0])
    hs = np.geomspace(0.03e-3, 3e-3, 200)
    Q, F, dp = rd.lift_curve(fan, hs, R0, R, RHO, MU, 0.2, 1.0, 0.02)
    i = int(np.argmax(F))
    assert 0 < i < len(hs) - 1  # interior maximum
    assert F[0] < 0  # viscous push at very small gaps
    target = 0.5 * F[i]
    h_star = rd.stable_root(hs, F, target)
    assert h_star < hs[i]
    assert np.interp(h_star, hs, F) == pytest.approx(target, rel=0.02)
    assert np.interp(h_star * 1.05, hs, F) > np.interp(h_star, hs, F)  # dF/dh > 0: stable
    assert rd.stable_root(hs, F, 2 * F[i]) is None


def test_vortex_lift():
    # pi rho (kappa U)^2 R^2 / 4 at h = 0: pi * 1.225 * 0.49 * 6400 * 0.0016 / 4 = 4.827 N
    assert rd.vortex_lift(0.0, 0.04, 80.0, 0.7, RHO, 0.05) == pytest.approx(4.827, rel=1e-3)
    assert rd.vortex_lift(0.002, 0.04, 80.0, 0.7, RHO, 0.05) == pytest.approx(4.827 / 2, rel=1e-3)
    # P = cm 1/2 rho w^3 R^5 / eta with w = U / R
    w = 80.0 / 0.04
    assert rd.vortex_power(0.04, 80.0, RHO, 0.04, 0.7) == pytest.approx(0.04 * 0.5 * RHO * w**3 * 0.04**5 / 0.7)


def test_run_on_fixture(state_m1_m5, ctx_min):
    st = state_m1_m5
    di = ctx_min.di
    a_z = st.get("a_z_max", di.a_z_seed)
    # F_req = SF_g m_p (g + a_z) = 2 * 0.1 * (9.80665 + 3.0) = 2.5613 N with the seed
    assert st["F_required"] == pytest.approx(di.gripper_safety_factor * di.payload.mass * (9.80665 + a_z))
    # the config pins the concept (gripper_model.selection: bernoulli); the vortex stays a reported alternative
    sel = str((di.gripper_model or {}).get("selection", "lift_per_watt")).lower()
    if sel in ("bernoulli", "vortex"):
        assert st["gripper_type"] == sel
    # capacity = F_peak / (SF_g (g + a_z)); it meets R2 exactly when the peak force meets F_required (on the
    # synthetic catalog the pinned Bernoulli gripper may fall short: M8 reports R2, nothing is tuned here)
    cap = st["F_peak"] / (di.gripper_safety_factor * (9.80665 + a_z))
    assert st["gripper_payload_capacity"] == pytest.approx(cap)
    assert (st["gripper_payload_capacity"] >= di.payload.mass - 1e-12) == (st["F_peak"] >= st["F_required"] - 1e-9)
    assert st["R_g"] < di.payload.diameter / 2
    assert st["m_gripper"] > 0 and st["P_blower"] > 0
    assert st["z_gripper_face"] < 0
