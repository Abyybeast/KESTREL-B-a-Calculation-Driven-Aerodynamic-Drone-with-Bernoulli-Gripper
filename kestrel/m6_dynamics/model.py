"""6-DOF rigid-body model of the drone plus a 3-DOF payload, integrated with RK4.

State vector (23):
    0-2   p      CG position, world [m]          (world: x, y horizontal, z up)
    3-5   v      CG velocity, world [m/s]
    6-9   q      attitude quaternion body->world [w, x, y, z]
    10-12 w      body rates [rad/s]
    13-16 om     rotor speeds [rad/s]
    17-19 pp     payload top-centre position, world [m]
    20-22 pv     payload velocity, world [m/s]

Forces: rotor thrust T = k_T om^2 along +z_body, reaction torque k_Q om^2, body drag
0.5 rho |u| CdA_i u_i on air-relative velocity, rotor H-force k_H per rotor, gravity,
spring-damper contacts for the 4 leg tips on the ground, the gripper force
F_lift(h) along body z between the gripper face and the payload (equal and opposite),
rim-pad lateral hold limited by friction, and payload contact with pedestals/ground.

The derivative is written with scalar ``math`` on purpose: for a 23-state system a
plain-Python loop is several times faster than numpy on tiny arrays, which keeps
1 kHz RK4 affordable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .params import SPIN_SIGN, Vehicle

N_STATE = 23


@dataclass
class World:
    ground_z: float = 0.0
    # (cx, cy, radius, top_z) — payload stands; the drone legs only touch the ground
    pedestals: list = field(default_factory=list)


@dataclass
class ContactParams:
    k_leg: float
    c_leg: float
    mu_ground: float
    k_table: float
    c_table: float
    mu_table: float
    k_face: float
    c_face: float
    k_pad: float
    c_pad: float
    c_gap: float
    v_eps: float = 0.01
    h_pad: float = 5e-4  # pads engage below this gap
    h_min_curve: float = 0.0  # curve clamped below this gap

    @classmethod
    def for_vehicle(cls, veh: Vehicle) -> "ContactParams":
        g = veh.g
        k_leg = veh.m * g / (4 * 0.5e-3)  # 0.5 mm static deflection per leg tip
        c_leg = 2 * 0.7 * math.sqrt(k_leg * veh.m / 4)
        k_table = veh.m_p * g / 0.2e-3
        c_table = 2 * 0.7 * math.sqrt(k_table * veh.m_p)
        k_face = 5.0e4
        c_face = 2 * 0.7 * math.sqrt(k_face * veh.m_p)
        k_pad = 2000.0
        c_pad = 2 * 1.0 * math.sqrt(k_pad * veh.m_p)
        h_eq = veh.equilibrium_gap()
        h_ref = h_eq if np.isfinite(h_eq) else veh.h_star
        k_gap = max(veh.gap_stiffness(h_ref), 1.0)
        # squeeze-film damping of the air gap, modelled as zeta = 0.5 on the gap stiffness
        c_gap = 2 * 0.5 * math.sqrt(k_gap * veh.m_p)
        h_pad = max(2.0 * h_ref, 5e-4)
        h_min = 0.5 * h_ref
        return cls(k_leg, c_leg, 0.6, k_table, c_table, 0.5, k_face, c_face, k_pad, c_pad, c_gap,
                   h_pad=h_pad, h_min_curve=h_min)

    def stiffest_rate(self, veh: Vehicle) -> float:
        """Largest |eigenvalue| [1/s] of the payload spring-dampers (sets the RK4 sub-step)."""
        hh = veh.curve_h[veh.curve_h >= self.h_min_curve]
        if len(hh) > 2:
            Fh = np.interp(hh, veh.curve_h, veh.curve_F)
            k_gap_max = float(np.max(np.abs(np.gradient(Fh, hh))))
        else:
            k_gap_max = 0.0
        lam = 0.0
        for k, c in ((self.k_face, self.c_face), (self.k_table, self.c_table), (k_gap_max, self.c_gap),
                     (self.k_pad, self.c_pad)):
            roots = np.roots([veh.m_p, c, k])
            lam = max(lam, float(np.max(np.abs(roots))))
        return lam


class Plant:
    """Holds constants as plain floats for a fast derivative."""

    def __init__(self, veh: Vehicle, world: World, cp: ContactParams):
        self.veh, self.world, self.cp = veh, world, cp
        self.m, self.g, self.mp = veh.m, veh.g, veh.m_p
        self.kT, self.kQ = veh.kT, veh.kQ
        self.hr = 0.5 * veh.rho
        self.cdx, self.cdy, self.cdz = (float(c) for c in veh.cdA)
        self.nkH = 4.0 * veh.k_H
        self.mxy = [(float(x), float(y)) for x, y in veh.motor_xy]
        self.spin = SPIN_SIGN
        self.legs = [tuple(float(c) for c in r) for r in veh.leg_tips]
        self.face = tuple(float(c) for c in veh.face)
        J = veh.J
        self.J = [[float(J[i, j]) for j in range(3)] for i in range(3)]
        Ji = np.linalg.inv(J)
        self.Ji = [[float(Ji[i, j]) for j in range(3)] for i in range(3)]
        self.tau_inv = 1.0 / veh.tau_m
        # leg contact only evaluated when the CG is low enough
        self.leg_reach = max(abs(c) for leg in self.legs for c in leg) * 1.5 + 0.05
        # gripper curve on a uniform grid for O(1) interpolation
        h_lo = max(cp.h_min_curve, float(veh.curve_h[0]))
        h_hi = float(veh.curve_h[-1])
        self.gh0, self.gh1 = h_lo, h_hi
        self.gn = 800
        self.gdh = (h_hi - h_lo) / (self.gn - 1)
        hg = np.linspace(h_lo, h_hi, self.gn)
        self.gF = [float(v) for v in np.interp(hg, veh.curve_h, veh.curve_F)]
        self.Rg = veh.R_g
        self.thick = veh.payload_thickness
        self.F_dw = veh.F_downwash
        self.T_hover_tot = 4.0 * veh.T_hover_ref
        self.mu_pad = veh.mu_pad
        self.peds = [(float(a), float(b), float(c), float(d)) for a, b, c, d in world.pedestals]
        # face and payload interact only when they overlap laterally
        self.r_int2 = (veh.R_g + veh.payload_radius) ** 2
        self.gz = world.ground_z

    def lift(self, h: float) -> float:
        if h >= self.gh1:
            return 0.0
        if h <= self.gh0:
            return self.gF[0]
        s = (h - self.gh0) / self.gdh
        i = int(s)
        f = s - i
        return self.gF[i] * (1.0 - f) + self.gF[i + 1] * f

    # ------------------------------------------------------------------
    def deriv(self, x, om_cmd, wind, grip_on, anchor):
        (px, py, pz, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz, o0, o1, o2, o3,
         ppx, ppy, ppz, pvx, pvy, pvz) = x
        r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qw * qz); r02 = 2 * (qx * qz + qw * qy)
        r10 = 2 * (qx * qy + qw * qz); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qw * qx)
        r20 = 2 * (qx * qz - qw * qy); r21 = 2 * (qy * qz + qw * qx); r22 = 1 - 2 * (qx * qx + qy * qy)
        kT = self.kT
        T = (kT * o0 * o0, kT * o1 * o1, kT * o2 * o2, kT * o3 * o3)
        Tsum = T[0] + T[1] + T[2] + T[3]
        tx = ty = 0.0
        for (mx, my), Ti in zip(self.mxy, T):
            tx += my * Ti
            ty -= mx * Ti
        s = self.spin
        tz = self.kQ * (s[0] * o0 * o0 + s[1] * o1 * o1 + s[2] * o2 * o2 + s[3] * o3 * o3)
        # aerodynamics (air-relative velocity in body axes)
        ux, uy, uz = vx - wind[0], vy - wind[1], vz - wind[2]
        ubx = r00 * ux + r10 * uy + r20 * uz
        uby = r01 * ux + r11 * uy + r21 * uz
        ubz = r02 * ux + r12 * uy + r22 * uz
        sp = math.sqrt(ubx * ubx + uby * uby + ubz * ubz)
        hr = self.hr
        fbx = -hr * sp * self.cdx * ubx - self.nkH * ubx
        fby = -hr * sp * self.cdy * uby - self.nkH * uby
        fbz = Tsum - hr * sp * self.cdz * ubz
        fx = r00 * fbx + r01 * fby + r02 * fbz
        fy = r10 * fbx + r11 * fby + r12 * fbz
        fz = r20 * fbx + r21 * fby + r22 * fbz - self.m * self.g
        cp = self.cp
        # --- leg contacts --------------------------------------------------
        if pz - self.gz < self.leg_reach:
            for bx, by, bz in self.legs:
                tipz = pz + r20 * bx + r21 * by + r22 * bz
                pen = self.gz - tipz
                if pen > 0.0:
                    cx = wy * bz - wz * by
                    cy = wz * bx - wx * bz
                    cz = wx * by - wy * bx
                    tvx = vx + r00 * cx + r01 * cy + r02 * cz
                    tvy = vy + r10 * cx + r11 * cy + r12 * cz
                    tvz = vz + r20 * cx + r21 * cy + r22 * cz
                    N = cp.k_leg * pen - cp.c_leg * tvz
                    if N > 0.0:
                        vt = math.sqrt(tvx * tvx + tvy * tvy) + cp.v_eps
                        Fx = -cp.mu_ground * N * tvx / vt
                        Fy = -cp.mu_ground * N * tvy / vt
                        Fz = N
                        fx += Fx; fy += Fy; fz += Fz
                        Fbx = r00 * Fx + r10 * Fy + r20 * Fz
                        Fby = r01 * Fx + r11 * Fy + r21 * Fz
                        Fbz = r02 * Fx + r12 * Fy + r22 * Fz
                        tx += by * Fbz - bz * Fby
                        ty += bz * Fbx - bx * Fbz
                        tz += bx * Fby - by * Fbx
        # --- gripper / payload interaction -------------------------------
        fax, fay, faz = self.face
        gx = px + r00 * fax + r01 * fay + r02 * faz
        gy = py + r10 * fax + r11 * fay + r12 * faz
        gz = pz + r20 * fax + r21 * fay + r22 * faz
        dx, dy, dz = ppx - gx, ppy - gy, ppz - gz
        dxb = r00 * dx + r10 * dy + r20 * dz
        dyb = r01 * dx + r11 * dy + r21 * dz
        dzb = r02 * dx + r12 * dy + r22 * dz
        h = -dzb
        ppfx = ppfy = ppfz = 0.0  # force on payload, world
        if h < 0.05 and dxb * dxb + dyb * dyb < self.r_int2:
            cx = wy * faz - wz * fay
            cy = wz * fax - wx * faz
            cz = wx * fay - wy * fax
            gvx = vx + r00 * cx + r01 * cy + r02 * cz
            gvy = vy + r10 * cx + r11 * cy + r12 * cz
            gvz = vz + r20 * cx + r21 * cy + r22 * cz
            rvx, rvy, rvz = pvx - gvx, pvy - gvy, pvz - gvz
            rvbx = r00 * rvx + r10 * rvy + r20 * rvz
            rvby = r01 * rvx + r11 * rvy + r21 * rvz
            hdot = -(r02 * rvx + r12 * rvy + r22 * rvz)
            Fzb = Flx = Fly = 0.0
            if grip_on:
                lat = math.sqrt(dxb * dxb + dyb * dyb)
                overlap = 1.0 - lat / self.Rg
                if overlap > 0.0 and h < self.gh1:
                    Fs = self.lift(h) * overlap
                    Fzb = Fs + cp.c_gap * hdot
                    if anchor is not None and h < cp.h_pad and Fs > 0.0:
                        ex, ey = dxb - anchor[0], dyb - anchor[1]
                        Flx = -cp.k_pad * ex - cp.c_pad * rvbx
                        Fly = -cp.k_pad * ey - cp.c_pad * rvby
                        Fmax = self.mu_pad * Fs
                        Fl = math.sqrt(Flx * Flx + Fly * Fly)
                        if Fl > Fmax:
                            Flx *= Fmax / Fl
                            Fly *= Fmax / Fl
            if h < 0.0:
                Fc = cp.k_face * (-h) - cp.c_face * hdot
                if Fc > 0.0:
                    Fzb -= Fc
            if Fzb != 0.0 or Flx != 0.0 or Fly != 0.0:
                ppfx = r00 * Flx + r01 * Fly + r02 * Fzb
                ppfy = r10 * Flx + r11 * Fly + r12 * Fzb
                ppfz = r20 * Flx + r21 * Fly + r22 * Fzb
                fx -= ppfx; fy -= ppfy; fz -= ppfz
                # moment on the drone: the reaction acts on the payload's line of action
                # (face centre + lateral payload offset), so an off-centre pick tilts the drone
                ax_, ay_ = fax + dxb, fay + dyb
                tx -= ay_ * Fzb - faz * Fly
                ty -= faz * Flx - ax_ * Fzb
                tz -= ax_ * Fly - ay_ * Flx
            # rotor downwash on the payload top (M5 F_downwash at hover thrust); the
            # reaction is carried by the wake, not by the airframe
            if self.F_dw > 0.0 and dxb * dxb + dyb * dyb < self.Rg * self.Rg:
                dw = self.F_dw * Tsum / self.T_hover_tot
                ppfx -= r02 * dw; ppfy -= r12 * dw; ppfz -= r22 * dw
        # payload supports
        bot = ppz - self.thick
        top_best = self.gz
        for cxp, cyp, rad, topz in self.peds:
            if topz > top_best and (ppx - cxp) ** 2 + (ppy - cyp) ** 2 <= rad * rad:
                top_best = topz
        pen = top_best - bot
        if pen > 0.0:
            N = cp.k_table * pen - cp.c_table * pvz
            if N > 0.0:
                vt = math.sqrt(pvx * pvx + pvy * pvy) + cp.v_eps
                ppfx += -cp.mu_table * N * pvx / vt
                ppfy += -cp.mu_table * N * pvy / vt
                ppfz += N
        mp = self.mp
        pax, pay, paz = ppfx / mp, ppfy / mp, ppfz / mp - self.g
        # --- rotational dynamics -----------------------------------------
        J, Ji = self.J, self.Ji
        Jw0 = J[0][0] * wx + J[0][1] * wy + J[0][2] * wz
        Jw1 = J[1][0] * wx + J[1][1] * wy + J[1][2] * wz
        Jw2 = J[2][0] * wx + J[2][1] * wy + J[2][2] * wz
        m0 = tx - (wy * Jw2 - wz * Jw1)
        m1 = ty - (wz * Jw0 - wx * Jw2)
        m2 = tz - (wx * Jw1 - wy * Jw0)
        dwx = Ji[0][0] * m0 + Ji[0][1] * m1 + Ji[0][2] * m2
        dwy = Ji[1][0] * m0 + Ji[1][1] * m1 + Ji[1][2] * m2
        dwz = Ji[2][0] * m0 + Ji[2][1] * m1 + Ji[2][2] * m2
        dqw = 0.5 * (-qx * wx - qy * wy - qz * wz)
        dqx = 0.5 * (qw * wx + qy * wz - qz * wy)
        dqy = 0.5 * (qw * wy + qz * wx - qx * wz)
        dqz = 0.5 * (qw * wz + qx * wy - qy * wx)
        ti = self.tau_inv
        im = 1.0 / self.m
        return [vx, vy, vz, fx * im, fy * im, fz * im, dqw, dqx, dqy, dqz, dwx, dwy, dwz,
                (om_cmd[0] - o0) * ti, (om_cmd[1] - o1) * ti, (om_cmd[2] - o2) * ti, (om_cmd[3] - o3) * ti,
                pvx, pvy, pvz, pax, pay, paz]

    # ------------------------------------------------------------------
    def rk4(self, x, dt, om_cmd, wind, grip_on, anchor):
        f = self.deriv
        k1 = f(x, om_cmd, wind, grip_on, anchor)
        x2 = [a + 0.5 * dt * b for a, b in zip(x, k1)]
        k2 = f(x2, om_cmd, wind, grip_on, anchor)
        x3 = [a + 0.5 * dt * b for a, b in zip(x, k2)]
        k3 = f(x3, om_cmd, wind, grip_on, anchor)
        x4 = [a + dt * b for a, b in zip(x, k3)]
        k4 = f(x4, om_cmd, wind, grip_on, anchor)
        d6 = dt / 6.0
        xn = [a + d6 * (b + 2.0 * c + 2.0 * d + e) for a, b, c, d, e in zip(x, k1, k2, k3, k4)]
        n = math.sqrt(xn[6] ** 2 + xn[7] ** 2 + xn[8] ** 2 + xn[9] ** 2)
        xn[6] /= n; xn[7] /= n; xn[8] /= n; xn[9] /= n
        return xn

    # ------------------------------------------------------------------
    def geometry(self, x):
        """Gap h, lateral payload offset in body axes, leg contact flag, payload support flag."""
        (px, py, pz, _, _, _, qw, qx, qy, qz) = x[:10]
        r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qw * qz); r02 = 2 * (qx * qz + qw * qy)
        r10 = 2 * (qx * qy + qw * qz); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qw * qx)
        r20 = 2 * (qx * qz - qw * qy); r21 = 2 * (qy * qz + qw * qx); r22 = 1 - 2 * (qx * qx + qy * qy)
        fax, fay, faz = self.face
        gx = px + r00 * fax + r01 * fay + r02 * faz
        gy = py + r10 * fax + r11 * fay + r12 * faz
        gz = pz + r20 * fax + r21 * fay + r22 * faz
        dx, dy, dz = x[17] - gx, x[18] - gy, x[19] - gz
        dxb = r00 * dx + r10 * dy + r20 * dz
        dyb = r01 * dx + r11 * dy + r21 * dz
        h = -(r02 * dx + r12 * dy + r22 * dz)
        if dxb * dxb + dyb * dyb >= self.r_int2:
            h = float("inf")  # not under the gripper
        on_ground = False
        for bx, by, bz in self.legs:
            if pz + r20 * bx + r21 * by + r22 * bz < self.gz + 2e-4:
                on_ground = True
                break
        bot = x[19] - self.thick
        supported = bot < self.gz + 1e-4
        for cxp, cyp, rad, topz in self.peds:
            if (x[17] - cxp) ** 2 + (x[18] - cyp) ** 2 <= rad * rad and bot < topz + 1e-4:
                supported = True
        return h, dxb, dyb, on_ground, supported


def quat_from_euler(roll: float, pitch: float, yaw: float) -> list[float]:
    """ZYX Euler angles -> quaternion [w, x, y, z]."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def euler_from_quat(q) -> tuple[float, float, float]:
    qw, qx, qy, qz = q
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    sp = 2 * (qw * qy - qz * qx)
    pitch = math.asin(max(-1.0, min(1.0, sp)))
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def rotmat(q) -> np.ndarray:
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])


def tilt_angle(q) -> float:
    """Angle between body z and world z [rad]."""
    qw, qx, qy, qz = q
    r22 = 1 - 2 * (qx * qx + qy * qy)
    return math.acos(max(-1.0, min(1.0, r22)))


class Mixer:
    """Quad-X mixer with saturation handling: yaw is sacrificed first, then collective."""

    def __init__(self, veh: Vehicle):
        self.veh = veh
        self.B = veh.mixer_matrix()
        self.Binv = np.linalg.inv(self.B)
        self.T_lo = veh.kT * veh.om_idle ** 2
        self.T_hi = np.full(4, veh.kT * veh.om_max ** 2)

    def set_cap(self, motor: int, throttle_cap: float) -> None:
        om = self.veh.omega_at_throttle(throttle_cap)
        self.T_hi[motor] = self.veh.kT * om * om

    def _fits(self, Ti) -> bool:
        return bool(np.all(Ti >= self.T_lo - 1e-9) and np.all(Ti <= self.T_hi + 1e-9))

    def thrusts(self, T: float, tau) -> np.ndarray:
        u = np.array([T, tau[0], tau[1], tau[2]])
        Ti = self.Binv @ u
        if self._fits(Ti):
            return Ti
        u[3] = 0.0
        Ti0 = self.Binv @ u
        lo, hi = self.T_lo, self.T_hi
        if self._fits(Ti0):
            yaw = Ti - Ti0
            s = 1.0
            for i in range(4):
                if yaw[i] > 1e-12:
                    s = min(s, (hi[i] - Ti0[i]) / yaw[i])
                elif yaw[i] < -1e-12:
                    s = min(s, (lo - Ti0[i]) / yaw[i])
            return Ti0 + max(s, 0.0) * yaw
        # shift the collective, keep roll/pitch differential
        d_lo = np.max(lo - Ti0)
        d_hi = np.min(hi - Ti0)
        if d_lo <= d_hi:
            return Ti0 + min(max(0.0, d_lo), d_hi)
        # differential too large: scale it about the mean
        mean = float(np.clip(np.mean(Ti0), lo, np.min(hi)))
        dif = Ti0 - mean
        k = 1.0
        for i in range(4):
            if dif[i] > 1e-12:
                k = min(k, (hi[i] - mean) / dif[i])
            elif dif[i] < -1e-12:
                k = min(k, (lo - mean) / dif[i])
        return np.clip(mean + k * dif, lo, hi)

    def omega(self, T: float, tau) -> np.ndarray:
        Ti = self.thrusts(T, tau)
        om = np.sqrt(np.maximum(Ti, 0.0) / self.veh.kT)
        return np.clip(om, self.veh.om_idle, np.sqrt(self.T_hi / self.veh.kT))
