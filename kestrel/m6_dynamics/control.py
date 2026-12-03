"""Controllers: cascaded PID (PX4-like), SO(3) geometric attitude, and hover LQR.

All controllers return (collective thrust T [N], body torque tau [N m], info dict);
the Mixer turns that into rotor speed commands.

Cascade (PX4 / ArduPilot structure, so gains transfer to the real FC):
    position P -> velocity PID -> thrust vector (tilt limit 25 deg) -> attitude -> body rate PID
Attitude stage options (both feed the same body-rate PID, so only the attitude-error
formulation differs):
    "euler": rate_sp = K_att * (Euler_sp - Euler)            -- simple, degrades at large tilt
    "so3":   rate_sp = -K_att * e_R,  e_R = 1/2 vee(R_d^T R - R^T R_d)
             -- geometric attitude error on SO(3) (Lee, Leok & McClamroch 2010), no Euler
                singularity and no Euler-rate / body-rate mismatch
Payload feed-forward: the payload mass is added to the thrust command the moment the
gripper turns on.  Integrators run only when airborne (no wind-up on the ground).
"""

from __future__ import annotations

import math

import numpy as np

from .model import euler_from_quat, rotmat


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


def desired_rotation(F: np.ndarray, yaw: float) -> np.ndarray:
    zb = F / np.linalg.norm(F)
    xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    yb = np.cross(zb, xc)
    n = np.linalg.norm(yb)
    yb = yb / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    xb = np.cross(yb, zb)
    return np.column_stack([xb, yb, zb])


class CascadeController:
    def __init__(self, veh, gains: dict, attitude: str = "euler"):
        if attitude not in ("euler", "so3"):
            raise ValueError(attitude)
        self.veh, self.G, self.mode = veh, gains, attitude
        self.J = veh.Jdiag
        self.reset()

    def reset(self):
        self.i_vel = np.zeros(3)
        self.i_rate = np.zeros(3)
        self.w_f = None
        self.w_f_prev = None

    # ------------------------------------------------------------------
    def outer(self, dt, x, sp, airborne, m_ff):
        """Position/velocity loops -> desired thrust vector F_des (world) [N]."""
        G, g = self.G, self.veh.g
        p = np.array(x[0:3]); v = np.array(x[3:6])
        kp_p = np.array([G["pos"]["kp_xy"], G["pos"]["kp_xy"], G["pos"]["kp_z"]])
        v_sp = np.array(sp.get("v_ff", (0.0, 0.0, 0.0)), dtype=float)
        mask = np.array(sp.get("pos_axes", (1, 1, 1)), dtype=float)
        if "p" in sp:
            v_sp = v_sp + mask * kp_p * (np.array(sp["p"]) - p)
        vxy = math.hypot(v_sp[0], v_sp[1])
        vmax = sp.get("v_xy_max", G["limits"]["v_xy_max"])
        if vxy > vmax:
            v_sp[0:2] *= vmax / vxy
        v_sp[2] = float(np.clip(v_sp[2], -G["limits"]["v_z_max"], G["limits"]["v_z_max"]))
        e_v = v_sp - v
        kp_v = np.array([G["vel"]["kp_xy"], G["vel"]["kp_xy"], G["vel"]["kp_z"]])
        ki_v = np.array([G["vel"]["ki_xy"], G["vel"]["ki_xy"], G["vel"]["ki_z"]])
        if airborne:
            self.i_vel = np.clip(self.i_vel + e_v * dt, -G["vel"]["i_limit"] / np.maximum(ki_v, 1e-9),
                                 G["vel"]["i_limit"] / np.maximum(ki_v, 1e-9))
        a_sp = kp_v * e_v + ki_v * self.i_vel + np.array(sp.get("a_ff", (0.0, 0.0, 0.0)))
        F = m_ff * (a_sp + np.array([0.0, 0.0, g]))
        F[2] = max(F[2], 0.1 * m_ff * g)
        tmax = math.tan(math.radians(G["limits"]["tilt_deg"]))
        fh = math.hypot(F[0], F[1])
        if fh > F[2] * tmax:
            F[0:2] *= F[2] * tmax / fh
        return F, v_sp

    def update(self, dt, x, sp, airborne, m_ff):
        q = x[6:10]
        w = np.array(x[10:13])
        R = rotmat(q)
        F, v_sp = self.outer(dt, x, sp, airborne, m_ff)
        yaw_sp = sp.get("yaw", 0.0)
        Rd = desired_rotation(F, yaw_sp)
        T = float(F @ R[:, 2])
        T = max(T, 0.0)
        rate_sp = self._so3_att(R, Rd) if self.mode == "so3" else self._euler_att(q, Rd, sp)
        tau = self._rate(dt, w, rate_sp, airborne)
        return T, tau, {"F": F, "v_sp": v_sp, "rate_sp": rate_sp, "Rd": Rd}

    def _euler_att(self, q, Rd, sp):
        roll, pitch, yaw = euler_from_quat(q)
        r_d = math.atan2(Rd[2, 1], Rd[2, 2])
        p_d = -math.asin(max(-1.0, min(1.0, Rd[2, 0])))
        y_d = math.atan2(Rd[1, 0], Rd[0, 0])
        e = np.array([_wrap(r_d - roll), _wrap(p_d - pitch), _wrap(y_d - yaw)])
        rate_sp = np.array(self.G["att"]["kp"]) * e
        lim = np.radians(self.G["att"]["rate_limit_deg_s"])
        return np.clip(rate_sp, -lim, lim)

    def _rate(self, dt, w, rate_sp, airborne):
        r = self.G["rate"]
        kp, ki, kd = np.array(r["kp"]), np.array(r["ki"]), np.array(r["kd"])
        tau_f = r["tau_f"]
        if self.w_f is None:
            self.w_f = w.copy()
            self.w_f_prev = w.copy()
        a = dt / (tau_f + dt)
        self.w_f_prev = self.w_f.copy()
        self.w_f = self.w_f + a * (w - self.w_f)
        dw = (self.w_f - self.w_f_prev) / dt
        e = rate_sp - w
        if airborne:
            lim = r["i_limit"] / np.maximum(ki, 1e-9)
            self.i_rate = np.clip(self.i_rate + e * dt, -lim, lim)
        return self.J * (kp * e + ki * self.i_rate - kd * dw)

    def _so3_att(self, R, Rd):
        eR = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        rate_sp = -np.array(self.G["att"]["kp"]) * eR
        lim = np.radians(self.G["att"]["rate_limit_deg_s"])
        return np.clip(rate_sp, -lim, lim)


class LQRController:
    """Full-state hover LQR: u = u_trim - K (x - x_sp).  Linear benchmark, no integrators."""

    def __init__(self, veh, design: dict):
        self.veh, self.K = veh, design["K"]

    def reset(self):
        pass

    def update(self, dt, x, sp, airborne, m_ff):
        roll, pitch, yaw = euler_from_quat(x[6:10])
        p_sp = np.array(sp.get("p", x[0:3]))
        v_sp = np.array(sp.get("v_ff", (0.0, 0.0, 0.0)))
        e = np.zeros(12)
        e[0:3] = np.array(x[0:3]) - p_sp
        e[3:6] = np.array(x[3:6]) - v_sp
        e[6] = roll
        e[7] = pitch
        e[8] = _wrap(yaw - sp.get("yaw", 0.0))
        e[9:12] = x[10:13]
        u = -self.K @ e
        T = m_ff * self.veh.g + u[0]
        return max(T, 0.0), u[1:4], {"F": np.array([0.0, 0.0, T]), "v_sp": v_sp, "rate_sp": np.zeros(3)}
