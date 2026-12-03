"""Vehicle parameters for the 6-DOF model, assembled from the design state.

Every number comes from an upstream module (M1 mass/inertia, M2 propulsion, M3 drag,
M4 legs, M5 gripper).  If a key is missing — M6 run on its own — the value from the
reference fixture is used and the key is listed in ``Vehicle.missing`` so the report
can say which inputs were not computed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.reference_state import REFERENCE_VALUES
from ..core.units import kv_to_si

# motor arm angles from +x towards +y (quad X), see docs/INTERFACES.md
ARM_ANGLES_DEG = (45.0, 135.0, 225.0, 315.0)
# reaction-torque sign on the body about +z: CCW props (45, 225 deg) give -Q, CW props (135, 315 deg) give +Q
SPIN_SIGN = (-1.0, +1.0, -1.0, +1.0)


def _get(state, key, missing: list):
    if state is not None and key in state:
        return state[key]
    missing.append(key)
    return REFERENCE_VALUES[key][0]


@dataclass
class Vehicle:
    # environment
    g: float
    rho: float
    # rigid body (drone incl. gripper, payload excluded)
    m: float
    J: np.ndarray
    r_cg: np.ndarray
    # rotors
    L_wheelbase: float
    kT: float
    kQ: float
    om_max: float
    om_idle: float
    om_hover: float
    tau_m: float
    kv_si: float
    rm: float
    i0: float
    v_batt: float
    # drag
    cdA: np.ndarray
    k_H: float
    # geometry relative to the CG (body frame)
    motor_xy: np.ndarray  # 4x2
    leg_tips: np.ndarray  # 4x3
    face: np.ndarray  # 3, gripper face centre
    # payload and gripper
    m_p: float
    payload_thickness: float
    payload_radius: float
    mu_pad: float
    R_g: float
    h_star: float
    curve_h: np.ndarray
    curve_F: np.ndarray
    F_downwash: float
    T_hover_ref: float
    avionics_power: float
    missing: list = field(default_factory=list)

    # ------------------------------------------------------------------
    @property
    def Jdiag(self) -> np.ndarray:
        return np.diag(self.J).copy()

    @property
    def T_max_rotor(self) -> float:
        return self.kT * self.om_max ** 2

    def mixer_matrix(self) -> np.ndarray:
        """[T, tau_x, tau_y, tau_z]^T = B @ [T_0..T_3]^T  (torques about the CG)."""
        B = np.zeros((4, 4))
        B[0, :] = 1.0
        B[1, :] = self.motor_xy[:, 1]
        B[2, :] = -self.motor_xy[:, 0]
        B[3, :] = np.array(SPIN_SIGN) * self.kQ / self.kT
        return B

    # throttle <-> speed map from the BLDC equivalent circuit (steady state)
    def v_required(self, om):
        """Motor terminal voltage needed to hold speed om with the prop load [V]."""
        i = self.kQ * om * om * self.kv_si + self.i0
        return om / self.kv_si + self.rm * i

    def throttle(self, om):
        """Normalised command 0..1 (duty cycle scaled so omega_max = 100 %)."""
        return self.v_required(om) / self.v_required(self.om_max)

    def omega_at_throttle(self, u: float) -> float:
        """Inverse of :meth:`throttle` (positive root of the quadratic)."""
        a = self.rm * self.kQ * self.kv_si
        b = 1.0 / self.kv_si
        c = self.rm * self.i0 - u * self.v_required(self.om_max)
        return (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)

    def motor_current(self, om):
        return self.kQ * om * om * self.kv_si + self.i0

    def electric_power(self, om) -> float:
        om = np.asarray(om, dtype=float)
        i = self.motor_current(om)
        return float(np.sum(self.v_required(om) * i))

    def lift(self, h: float) -> float:
        """Gripper force on the payload towards the face [N] (positive = suction)."""
        return float(np.interp(h, self.curve_h, self.curve_F, left=self.curve_F[0], right=0.0))

    def gap_stiffness(self, h: float) -> float:
        dh = 0.02 * max(h, 1e-5)
        return (self.lift(h + dh) - self.lift(h - dh)) / (2.0 * dh)

    def capture_gap(self) -> float:
        """Largest gap at which suction exceeds the payload weight [m]."""
        w = self.m_p * self.g
        idx = np.where(self.curve_F > w)[0]
        return float(self.curve_h[idx[-1]]) if len(idx) else float("nan")

    def peak_gap(self) -> float:
        """Gap of maximum suction [m]."""
        return float(self.curve_h[int(np.argmax(self.curve_F))])

    def equilibrium_gap(self, extra_acc: float = 0.0) -> float:
        """Stable floating gap: F(h) = m_p (g + a) on the rising branch (dF/dh > 0)."""
        w = self.m_p * (self.g + extra_acc)
        i_pk = int(np.argmax(self.curve_F))
        h, F = self.curve_h[: i_pk + 1], self.curve_F[: i_pk + 1]
        if F[-1] < w:
            return float("nan")
        return float(np.interp(w, F, h))

    # ------------------------------------------------------------------
    @classmethod
    def from_state(cls, state, ctx) -> "Vehicle":
        miss: list[str] = []
        env, di = ctx.env, ctx.di
        m = float(_get(state, "m_auw", miss))
        J = np.asarray(_get(state, "I_tensor", miss), dtype=float).reshape(3, 3)
        r_cg = np.asarray(_get(state, "r_cg", miss), dtype=float).reshape(3)
        L = float(_get(state, "L_wheelbase", miss))
        kT = float(_get(state, "k_T", miss))
        kQ = float(_get(state, "k_Q", miss))
        om_max = float(_get(state, "omega_max", miss))
        om_hover = float(_get(state, "omega_hover", miss))
        tau_m = float(_get(state, "tau_motor", miss))
        kv = float(_get(state, "motor_kv", miss))
        rm = float(_get(state, "motor_rm", miss))
        i0 = float(_get(state, "motor_i0", miss))
        vb = float(_get(state, "battery_v_nom", miss))
        cdA = np.array([float(_get(state, k, miss)) for k in ("CdA_x", "CdA_y", "CdA_z")])
        k_H = float(_get(state, "k_H", miss))
        T_hover = float(_get(state, "T_hover", miss))
        legs = _get(state, "leg_params", miss)
        z_face = float(_get(state, "z_gripper_face", miss))
        curve = _get(state, "F_lift_curve", miss)
        R_g = float(_get(state, "R_g", miss))
        h_star = float(_get(state, "h_star", miss))
        F_dw = float(_get(state, "F_downwash", miss))
        m_p = float(state["m_payload"]) if (state is not None and "m_payload" in state) else float(di.payload.mass)

        ang = np.deg2rad(ARM_ANGLES_DEG)
        motor_xy = np.column_stack([0.5 * L * np.cos(ang), 0.5 * L * np.sin(ang)]) - r_cg[:2]
        xy = np.asarray(legs["xy"], dtype=float).reshape(4, 2)
        leg_tips = np.column_stack([xy[:, 0], xy[:, 1], np.full(4, float(legs["z_bottom"]))]) - r_cg
        face = np.array([0.0, 0.0, z_face]) - r_cg
        ch = np.asarray(curve["h"], dtype=float)
        cF = np.asarray(curve["F"], dtype=float)
        order = np.argsort(ch)
        ch, cF = ch[order], cF[order]
        om_idle = 0.08 * om_max
        return cls(
            g=env.g, rho=env.rho, m=m, J=J, r_cg=r_cg, L_wheelbase=L, kT=kT, kQ=kQ,
            om_max=om_max, om_idle=om_idle, om_hover=om_hover, tau_m=tau_m, kv_si=kv_to_si(kv), rm=rm, i0=i0,
            v_batt=vb, cdA=cdA, k_H=k_H, motor_xy=motor_xy, leg_tips=leg_tips, face=face, m_p=m_p,
            payload_thickness=float(di.payload.thickness), payload_radius=0.5 * float(di.payload.diameter),
            mu_pad=float(di.payload.friction_coefficient), R_g=R_g, h_star=h_star, curve_h=ch, curve_F=cF,
            F_downwash=F_dw, T_hover_ref=T_hover, avionics_power=float(di.avionics_power), missing=miss,
        )
