"""Linear models: rate-loop frequency response and margins, gain design, hover LQR.

Rate loop (one axis, the controller is scaled by the axis inertia J so J cancels):

    C(s) = Kp + Ki/s + Kd s/(tau_f s + 1)
    P(s) = 1/s * 1/(tau_m s + 1) * exp(-s T_d)

tau_m is the motor + prop speed time constant from M2 and T_d lumps ESC update,
gyro filter group delay and the sample-and-hold.  The derivative zero is placed on the
motor pole (Kd = Kp tau_m); Kp is then raised until the phase margin or gain margin
hits the design target, Ki adds integral action a decade below crossover.

Bandwidth separation: each outer loop is ``SEP`` (= 4) times slower than the loop
inside it (rate -> attitude -> velocity -> position), so each inner loop looks like a
unit gain to the one outside it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import linalg

SEP = 4.0  # bandwidth separation between nested loops
PM_TARGET = 55.0  # design target [deg] (requirement 45)
GM_TARGET = 8.0  # design target [dB] (requirement 6)
T_DELAY = 0.003  # [s] ESC + gyro filter + sample/hold


def loop_response(w, kp, ki, kd, tau_f, tau_m, T_d):
    """Open-loop L(jw) as (magnitude, phase [deg]); phase assembled factor by factor (no wrapping)."""
    w = np.asarray(w, dtype=float)
    s = 1j * w
    C = kp + ki / s + kd * s / (tau_f * s + 1.0)  # phase within (-90, +90) deg
    mag = np.abs(C) / (w * np.sqrt(1.0 + (w * tau_m) ** 2))
    ph = np.degrees(np.angle(C)) - 90.0 - np.degrees(np.arctan(w * tau_m)) - np.degrees(w * T_d)
    return mag, ph


def margins(w, L) -> dict:
    """Gain margin [dB], phase margin [deg], crossover frequency [Hz] from (|L|, phase_deg)."""
    w = np.asarray(w)
    mag, ph_deg = L
    # gain crossover: last downward crossing of |L| = 1
    idx = np.where((mag[:-1] >= 1.0) & (mag[1:] < 1.0))[0]
    if len(idx):
        i = idx[-1]
        f = (math.log(mag[i]) - 0.0) / (math.log(mag[i]) - math.log(mag[i + 1]))
        wc = math.exp(math.log(w[i]) + f * (math.log(w[i + 1]) - math.log(w[i])))
        ph_c = ph_deg[i] + f * (ph_deg[i + 1] - ph_deg[i])
        pm = 180.0 + ph_c
    else:
        wc, pm = float("nan"), float("nan")
    # phase crossover: first crossing of -180 deg
    jdx = np.where((ph_deg[:-1] > -180.0) & (ph_deg[1:] <= -180.0))[0]
    if len(jdx):
        j = jdx[0]
        f = (ph_deg[j] + 180.0) / (ph_deg[j] - ph_deg[j + 1])
        w180 = math.exp(math.log(w[j]) + f * (math.log(w[j + 1]) - math.log(w[j])))
        m180 = math.exp(math.log(mag[j]) + f * (math.log(mag[j + 1]) - math.log(mag[j])))
        gm = -20.0 * math.log10(m180)
    else:
        w180, gm = float("nan"), float("inf")
    return {"GM_dB": gm, "PM_deg": pm, "w_c": wc, "f_c_hz": wc / (2 * math.pi), "w_180": w180}


W_GRID = np.logspace(-1, 4.3, 4000)


def design_rate_pid(tau_m: float, T_d: float = T_DELAY, pm_target: float = PM_TARGET,
                    gm_target: float = GM_TARGET, use_d: bool = True) -> dict:
    """Largest crossover that still meets the PM and GM design targets (normalised gains)."""
    tau_f = max(T_d, 0.0025)

    def gains(kp):
        kd = kp * tau_m if use_d else 0.0
        ki = kp * (kp / 10.0) if use_d else kp * kp / 8.0
        return kp, ki, kd

    def ok(kp):
        kp_, ki, kd = gains(kp)
        m = margins(W_GRID, loop_response(W_GRID, kp_, ki, kd, tau_f, tau_m, T_d))
        return m["PM_deg"] >= pm_target and m["GM_dB"] >= gm_target, m

    lo, hi = 1.0, 2000.0
    if not ok(lo)[0]:
        lo = 0.05
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if ok(mid)[0]:
            lo = mid
        else:
            hi = mid
    kp, ki, kd = gains(lo)
    m = ok(lo)[1]
    return {"kp": kp, "ki": ki, "kd": kd, "tau_f": tau_f, "T_d": T_d, "tau_m": tau_m, **m}


def cascade_gains(veh, T_d: float = T_DELAY) -> dict:
    """All PID gains from inertia and motor constants (no hand-tuned numbers)."""
    rp = design_rate_pid(veh.tau_m, T_d)
    yaw = design_rate_pid(veh.tau_m, T_d, use_d=False)
    # yaw authority comes from k_Q/k_T, far weaker than roll/pitch: keep it below roll/pitch
    yaw_kp = min(yaw["kp"], rp["kp"] / 2.0)
    yaw_ki = yaw_kp * yaw_kp / 8.0
    w_rate = rp["w_c"]
    k_att = w_rate / SEP
    k_att_yaw = yaw_kp / SEP
    w_vel = k_att / SEP
    # vertical channel: thrust acts through the motor lag only
    w_vz = 1.0 / (SEP * veh.tau_m)
    w_vz = min(w_vz, w_rate / SEP)
    J = veh.Jdiag
    gains = {
        "rate": {"kp": [rp["kp"], rp["kp"], yaw_kp], "ki": [rp["ki"], rp["ki"], yaw_ki], "kd": [rp["kd"], rp["kd"], 0.0],
                 "kp_abs_Nm_per_rad_s": [rp["kp"] * J[0], rp["kp"] * J[1], yaw_kp * J[2]],
                 "tau_f": rp["tau_f"], "i_limit": 3.0, "note": "tau = J (kp e + ki int e - kd d(omega_f)/dt)"},
        "att": {"kp": [k_att, k_att, k_att_yaw], "rate_limit_deg_s": [220.0, 220.0, 120.0]},
        "vel": {"kp_xy": w_vel, "ki_xy": w_vel * w_vel / SEP, "kp_z": w_vz, "ki_z": w_vz * w_vz / SEP, "i_limit": 3.0},
        "pos": {"kp_xy": w_vel / SEP, "kp_z": w_vz / SEP},
        "limits": {"tilt_deg": 25.0, "v_xy_max": 5.0, "v_z_max": 2.0},
        "design": {"bandwidth_separation": SEP, "w_rate_rad_s": w_rate, "w_att_rad_s": k_att, "w_vel_rad_s": w_vel,
                   "w_pos_rad_s": w_vel / SEP, "w_vz_rad_s": w_vz, "T_delay_s": T_d, "tau_motor_s": veh.tau_m,
                   "PM_target_deg": PM_TARGET, "GM_target_dB": GM_TARGET},
    }
    return gains


def rate_margins(gains: dict, veh, T_d: float = T_DELAY):
    r = gains["rate"]
    out = {}
    for i, axis in enumerate(("roll", "pitch", "yaw")):
        L = loop_response(W_GRID, r["kp"][i], r["ki"][i], r["kd"][i], r["tau_f"], veh.tau_m, T_d)
        out[axis] = margins(W_GRID, L)
    return out


# ----------------------------------------------------------------------
def hover_model(veh, m_total: float | None = None):
    """Linearised 12-state hover model.

    x = [x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r],  u = [dT, tau_x, tau_y, tau_z]
    (z up, x forward, y left: +pitch tilts thrust to +x, +roll tilts it to -y)
    """
    m = m_total or veh.m
    g = veh.g
    J = veh.Jdiag
    A = np.zeros((12, 12))
    B = np.zeros((12, 4))
    A[0:3, 3:6] = np.eye(3)
    A[3, 7] = g
    A[4, 6] = -g
    A[6:9, 9:12] = np.eye(3)
    B[5, 0] = 1.0 / m
    B[9, 1] = 1.0 / J[0]
    B[10, 2] = 1.0 / J[1]
    B[11, 3] = 1.0 / J[2]
    return A, B


def lqr(A, B, Q, R):
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    eig = np.linalg.eigvals(A - B @ K)
    return K, P, eig


def design_lqr(veh) -> dict:
    """Bryson's rule weights: 1/(max acceptable value)^2 for each state and input."""
    x_max = np.array([0.3, 0.3, 0.2, 1.0, 1.0, 0.5, 0.35, 0.35, 0.5, 2.0, 2.0, 1.0])
    T_room = 4 * veh.kT * veh.om_max ** 2 - veh.m * veh.g
    arm = 0.5 * veh.L_wheelbase * math.sqrt(0.5)
    u_max = np.array([0.5 * T_room, 0.5 * T_room / 2 * arm, 0.5 * T_room / 2 * arm, 0.2])
    Q = np.diag(1.0 / x_max ** 2)
    R = np.diag(1.0 / u_max ** 2)
    A, B = hover_model(veh)
    K, P, eig = lqr(A, B, Q, R)
    return {"K": K, "Q": Q, "R": R, "eig": eig, "x_max": x_max, "u_max": u_max}
