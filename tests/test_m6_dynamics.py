"""M6 flight dynamics: hand-calculated checks, then one fast end-to-end run."""

import math

import numpy as np
import pytest

from kestrel.core import paths
from kestrel.core.context import Context
from kestrel.core.reference_state import reference_state
from kestrel.m6_dynamics import linear, trajectory, turbulence
from kestrel.m6_dynamics.model import ContactParams, Mixer, Plant, World, euler_from_quat, quat_from_euler
from kestrel.m6_dynamics.params import Vehicle


@pytest.fixture(scope="module")
def ctx():
    return Context.default(verbose=False, fast=True, plots=False)


@pytest.fixture(scope="module")
def veh(ctx):
    st = reference_state()
    st.set("r_cg", [0.0, 0.0, -0.012], "m", "test")  # CG on the axis for the trim check
    return Vehicle.from_state(st, ctx)


def _state(veh, om=0.0, z=2.0):
    x = [0.0] * 23
    x[2] = z
    x[6] = 1.0
    x[13:17] = [om] * 4
    x[17:20] = [100.0, 0.0, veh.payload_thickness]  # payload parked far away on the ground
    return x


def test_hover_trim_speed(veh):
    # hand calc: omega = sqrt(m g / (4 k_T)) = sqrt(1.75*9.80665/(4*3.69e-5)) = 340.98 rad/s
    om = Mixer(veh).omega(veh.m * veh.g, (0.0, 0.0, 0.0))
    assert om == pytest.approx(np.full(4, math.sqrt(1.75 * 9.80665 / (4 * 3.69e-5))), rel=1e-9)
    assert om[0] == pytest.approx(340.98, abs=0.01)


def test_mixer_inverse_and_torques(veh):
    mix = Mixer(veh)
    assert mix.B @ mix.Binv == pytest.approx(np.eye(4), abs=1e-12)
    u = np.array([18.0, 0.05, -0.04, 0.01])
    Ti = mix.thrusts(u[0], u[1:])
    assert mix.B @ Ti == pytest.approx(u, rel=1e-9)
    # +tau_x (about body +x, y-left frame) must come from the +y motors
    Ti = mix.thrusts(4 * 4.29, (0.2, 0.0, 0.0))
    y = veh.motor_xy[:, 1]
    assert np.all(Ti[y > 0] > Ti[y < 0])


def test_mixer_saturation_keeps_roll(veh):
    mix = Mixer(veh)
    T_hi = mix.T_hi[0]
    Ti = mix.thrusts(3.9 * T_hi, (0.5, 0.0, 0.3))
    assert np.all(Ti <= T_hi + 1e-9) and np.all(Ti >= mix.T_lo - 1e-9)
    tau = mix.B @ Ti
    assert tau[1] > 0.3  # roll authority kept, collective / yaw given up first


def test_throttle_map_round_trip(veh):
    assert veh.throttle(veh.om_max) == pytest.approx(1.0)
    for u in (0.1, 0.45, 0.9):
        assert veh.throttle(veh.omega_at_throttle(u)) == pytest.approx(u, rel=1e-9)


def test_free_fall_acceleration(veh):
    p = Plant(veh, World(), ContactParams.for_vehicle(veh))
    d = p.deriv(_state(veh, om=0.0), [0.0] * 4, (0.0, 0.0, 0.0), False, None)
    assert d[3:6] == pytest.approx([0.0, 0.0, -9.80665], abs=1e-12)


def test_hover_equilibrium(veh):
    p = Plant(veh, World(), ContactParams.for_vehicle(veh))
    om = Mixer(veh).omega(veh.m * veh.g, (0.0, 0.0, 0.0))
    d = p.deriv(_state(veh, om=float(om[0])), list(om), (0.0, 0.0, 0.0), False, None)
    assert d[3:6] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert d[10:13] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)


def test_quaternion_stays_normalised_and_integrates_rate(veh):
    p = Plant(veh, World(), ContactParams.for_vehicle(veh))
    x = _state(veh, z=50.0)  # high enough not to reach the ground in 1 s
    x[12] = 1.0  # yaw rate 1 rad/s, no torque (motors stopped, free fall)
    J = veh.J
    assert J[0, 2] == 0 and J[1, 2] == 0  # principal z axis -> pure spin is torque-free
    for _ in range(1000):
        x = p.rk4(x, 1e-3, [0.0] * 4, (0.0, 0.0, 0.0), False, None)
    q = x[6:10]
    assert math.sqrt(sum(c * c for c in q)) == pytest.approx(1.0, abs=1e-12)
    assert euler_from_quat(q)[2] == pytest.approx(1.0, abs=1e-6)


def test_euler_quaternion_round_trip():
    for e in ((0.3, -0.2, 1.1), (-1.0, 0.7, -2.5)):
        assert euler_from_quat(quat_from_euler(*e)) == pytest.approx(e, abs=1e-12)


def test_gripper_forces_are_equal_and_opposite(veh):
    """Drone + payload momentum only changes by thrust and gravity while the gripper works."""
    p = Plant(veh, World(), ContactParams.for_vehicle(veh))
    om = Mixer(veh).omega((veh.m + veh.m_p) * veh.g, (0.0, 0.0, 0.0))
    x = _state(veh, om=float(om[0]), z=2.0)
    h = 0.3e-3
    x[17:20] = [veh.face[0], veh.face[1], 2.0 + veh.face[2] - h]
    p.F_dw = 0.0  # downwash is a wake force, not an internal one
    d = p.deriv(x, list(om), (0.0, 0.0, 0.0), True, (0.0, 0.0))
    T = veh.kT * float(np.sum(om ** 2))
    total = veh.m * np.array(d[3:6]) + veh.m_p * np.array(d[20:23])
    assert total == pytest.approx([0.0, 0.0, T - (veh.m + veh.m_p) * veh.g], abs=1e-9)
    assert d[22] > 0  # payload pulled up at h = 0.3 mm (suction)


def test_equilibrium_gap(veh):
    h = veh.equilibrium_gap()
    assert veh.lift(h) == pytest.approx(veh.m_p * veh.g, rel=1e-3)
    assert veh.gap_stiffness(h) > 0  # stable floating gap: dF_lift/dh > 0


def test_margin_function_on_known_loop():
    # L = e^{-sT}/s, T = 0.1 s: w_c = 1 rad/s, PM = 90 - 5.73 = 84.27 deg;
    # phase -180 at w = pi/(2T) = 15.71 rad/s, |L| = 0.0637 -> GM = 23.92 dB
    w = linear.W_GRID
    m = linear.margins(w, linear.loop_response(w, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1))
    assert m["w_c"] == pytest.approx(1.0, rel=1e-3)
    assert m["PM_deg"] == pytest.approx(90 - math.degrees(0.1), abs=0.05)
    assert m["GM_dB"] == pytest.approx(-20 * math.log10(2 * 0.1 / math.pi), abs=0.05)


def test_designed_rate_loop_meets_margins(veh):
    g = linear.cascade_gains(veh)
    m = linear.rate_margins(g, veh)
    for ax in ("roll", "pitch", "yaw"):
        assert m[ax]["GM_dB"] >= 6.0
        assert m[ax]["PM_deg"] >= 45.0
    d = g["design"]
    assert d["w_att_rad_s"] == pytest.approx(d["w_rate_rad_s"] / 4)
    assert d["w_pos_rad_s"] == pytest.approx(d["w_vel_rad_s"] / 4)


def test_lqr_closed_loop_stable(veh):
    des = linear.design_lqr(veh)
    assert np.all(np.real(des["eig"]) < 0)


def test_minimum_jerk_profile():
    seg = trajectory.Segment(0.0, 2.0, np.zeros(3), np.array([1.0, 0.0, 0.0]))
    p0, v0, a0 = seg.at(0.0)
    p1, v1, a1 = seg.at(2.0)
    assert p0 == pytest.approx([0, 0, 0]) and p1 == pytest.approx([1, 0, 0])
    assert v0 == pytest.approx([0, 0, 0]) and v1 == pytest.approx([0, 0, 0], abs=1e-12)
    _, vm, _ = seg.at(1.0)
    assert vm[0] == pytest.approx(1.875 * 1.0 / 2.0)
    t = np.linspace(0, 2, 2001)
    amax = max(abs(seg.at(tt)[2][0]) for tt in t)
    assert amax == pytest.approx(10 / math.sqrt(3) * 1.0 / 4.0, rel=1e-3)


def test_dryden_variance():
    dt, V, h = 0.02, 8.0, 1.5
    p = turbulence.dryden_params(h)
    # MIL-F-8785C at h = 10 ft (clamped), W20 = 15 kt: sigma_w = 0.772, sigma_u = sigma_w / 0.1852^0.4
    assert p["sigma_w"] == pytest.approx(0.1 * 15 * 0.514444, rel=1e-6)
    assert p["sigma_u"] == pytest.approx(p["sigma_w"] / (0.177 + 0.000823 * 10) ** 0.4, rel=1e-6)
    g = turbulence.dryden_series(200_000, dt, V, h, seed=3)
    assert np.std(g[:, 0]) == pytest.approx(p["sigma_u"], rel=0.2)
    assert np.std(g[:, 2]) == pytest.approx(p["sigma_w"], rel=0.2)


def test_run_end_to_end_fast(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(paths, "PLOTS", tmp_path / "plots")
    import kestrel.m6_dynamics as m6

    st = reference_state()
    out = m6.run(st, ctx)
    for key in ("pid_gains", "margins", "a_z_max", "a_xy_max", "I_motor_peak", "wind_pos_error",
                "throttle_hover_sim", "scenario_results", "controller_comparison", "flight_logs"):
        assert key in st, key
        assert st.source(key) == "m6_dynamics"
    assert st["margins"]["GM_dB"] >= 6.0 and st["margins"]["PM_deg"] >= 45.0
    assert st["wind_pos_error"] < 0.5
    res = {r["name"] + "|" + r["metric"]: r["pass"] for r in st["scenario_results"]}
    assert res["Pick-and-place mission|picked, carried, placed, landed"]
    assert st["a_z_max"] >= 0 and st["a_xy_max"] >= 0
    assert (tmp_path / "logs" / "m6_mission.csv").exists()
    header = (tmp_path / "logs" / "m6_mission.csv").read_text().splitlines()[0].split(",")
    assert header[:4] == ["timestamp_us", "x", "y", "z"]
    st.to_dict()  # strict JSON (no NaN)
    import json
    json.dumps(st.to_dict(), allow_nan=False)
    assert out["missing_inputs"] == []
