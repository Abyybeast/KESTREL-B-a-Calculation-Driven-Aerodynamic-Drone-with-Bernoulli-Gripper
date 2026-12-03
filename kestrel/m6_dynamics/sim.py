"""Fixed-step simulation loop: controller -> mixer -> delay -> RK4 plant, with PX4-like logs."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .model import N_STATE, ContactParams, Mixer, Plant, World, euler_from_quat, tilt_angle

LOG_COLUMNS = ["timestamp_us", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "p", "q", "r",
               "x_sp", "y_sp", "z_sp", "thrust_sp", "motor_0", "motor_1", "motor_2", "motor_3",
               "current_total", "gripper_on", "payload_attached", "payload_gap",
               # extra columns (not in a PX4 log) used by the analysis
               "payload_x", "payload_y", "payload_z", "power_total", "on_ground", "payload_slip"]


def hover_state(veh, p_cg, payload_top=None, yaw: float = 0.0) -> list[float]:
    """Airborne trim state: level, at rest, rotor speeds from the mixer at hover."""
    mix = Mixer(veh)
    om = mix.omega(veh.m * veh.g, (0.0, 0.0, 0.0))
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    x = [0.0] * N_STATE
    x[0:3] = list(map(float, p_cg))
    x[6:10] = [cy, 0.0, 0.0, sy]
    x[13:17] = [float(o) for o in om]
    if payload_top is None:  # parked on the ground far away, out of the way
        payload_top = (p_cg[0] + 100.0, p_cg[1], veh.payload_thickness)
    x[17:20] = list(map(float, payload_top))
    return x


def substeps(veh, cp: ContactParams, dt: float, limit: float = 2.0, n_max: int = 8) -> int:
    w = cp.stiffest_rate(veh)
    return int(min(n_max, max(1, math.ceil(w * dt / limit))))


def simulate(veh, ctrl, x0, schedule, t_end: float, dt: float = 1e-3, world: World | None = None,
             wind: np.ndarray | None = None, log_dt: float = 0.01, delay_s: float = 0.0025,
             ff_payload: bool = True, motor_cap: tuple[int, float] | None = None,
             cp: ContactParams | None = None) -> dict:
    world = world or World()
    cp = cp or ContactParams.for_vehicle(veh)
    plant = Plant(veh, world, cp)
    mixer = Mixer(veh)
    if motor_cap is not None:
        mixer.set_cap(*motor_cap)
    ctrl.reset()
    n = int(round(t_end / dt))
    n_sub = substeps(veh, cp, dt)
    h_sub = dt / n_sub
    n_delay = max(0, int(round((delay_s - 0.5 * dt) / dt)))
    x = list(x0)
    om0 = x[13:17]
    buf = deque([list(om0)] * n_delay, maxlen=n_delay + 1)
    log_every = max(1, int(round(log_dt / dt)))
    rows = []
    anchor = None
    anchor0 = None
    slip = 0.0
    disarmed = False
    was_attached = False
    dropped = False
    h_attach = veh.capture_gap()
    if not np.isfinite(h_attach):
        h_attach = cp.h_pad
    I_peak = 0.0
    a_rows = []
    v_prev = np.array(x[3:6])
    zero_wind = (0.0, 0.0, 0.0)
    for k in range(n):
        t = k * dt
        sp = schedule(t)
        grip = bool(sp.get("gripper", False))
        h, dxb, dyb, on_ground, supported = plant.geometry(x)
        airborne = not on_ground
        if sp.get("land") and on_ground and t > 0.5:
            disarmed = True
        m_ff = veh.m + (veh.m_p if (grip and ff_payload) else 0.0)
        if disarmed:
            om_cmd = [veh.om_idle] * 4
            T_sp = 0.0
            ctrl.reset()
        else:
            T_sp, tau, _ = ctrl.update(dt, x, sp, airborne, m_ff)
            om_cmd = list(mixer.omega(T_sp, tau))
        if n_delay:
            buf.append(om_cmd)
            om_apply = buf.popleft()
        else:
            om_apply = om_cmd
        # rim-pad anchor (elastic-plastic friction): latch, then let it slide at mu F
        Fs = plant.lift(h) * max(0.0, 1.0 - math.hypot(dxb, dyb) / veh.R_g) if grip else 0.0
        if grip and h < cp.h_pad and Fs > 0.0:
            if anchor is None:
                anchor = (dxb, dyb)
                anchor0 = anchor
            else:
                ex, ey = dxb - anchor[0], dyb - anchor[1]
                e = math.hypot(ex, ey)
                Fmax = veh.mu_pad * Fs
                if cp.k_pad * e > Fmax and e > 0:
                    r = Fmax / cp.k_pad
                    anchor = (dxb - ex / e * r, dyb - ey / e * r)
                    slip = max(slip, math.hypot(anchor[0] - anchor0[0], anchor[1] - anchor0[1]))
        else:
            anchor = None
        w = zero_wind if wind is None else (float(wind[k, 0]), float(wind[k, 1]), float(wind[k, 2]))
        for _ in range(n_sub):
            x = plant.rk4(x, h_sub, om_apply, w, grip, anchor)
        attached = grip and (h < h_attach) and not supported
        if attached:
            was_attached = True
        if was_attached and grip and h > 0.02:
            dropped = True
        om = np.array(x[13:17])
        I_m = veh.motor_current(om)
        I_peak = max(I_peak, float(np.max(I_m)))
        v_now = np.array(x[3:6])
        if k % log_every == 0:
            roll, pitch, yaw = euler_from_quat(x[6:10])
            thr = veh.throttle(om)
            p_sp = sp.get("p", (np.nan, np.nan, np.nan))
            rows.append([
                int(round(t * 1e6)), x[0], x[1], x[2], x[3], x[4], x[5], roll, pitch, yaw, x[10], x[11], x[12],
                p_sp[0], p_sp[1], p_sp[2], T_sp / (4 * veh.T_max_rotor), thr[0], thr[1], thr[2], thr[3],
                float(np.sum(I_m)) + veh.avionics_power / veh.v_batt, float(grip), float(attached), h,
                x[17], x[18], x[19], veh.electric_power(om) + veh.avionics_power, float(on_ground), slip,
            ])
            a_rows.append([t, *((v_now - v_prev) / dt), float(airborne), float(attached), tilt_angle(x[6:10])])
        v_prev = v_now
    log = np.array(rows, dtype=float)
    acc = np.array(a_rows, dtype=float)
    return {"log": log, "acc": acc, "columns": LOG_COLUMNS, "x_final": x, "I_peak": I_peak, "dropped": dropped,
            "was_attached": was_attached, "slip": slip, "n_sub": n_sub, "dt": dt, "disarmed": disarmed}


def col(res: dict, name: str) -> np.ndarray:
    return res["log"][:, res["columns"].index(name)]


def time(res: dict) -> np.ndarray:
    return col(res, "timestamp_us") * 1e-6


def save_log(res: dict, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, res["log"], delimiter=",", header=",".join(res["columns"]), comments="", fmt="%.6g")
