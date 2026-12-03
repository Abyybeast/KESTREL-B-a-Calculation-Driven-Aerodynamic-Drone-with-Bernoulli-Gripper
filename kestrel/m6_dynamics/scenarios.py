"""PLAN §9 6c scenarios, the full pick-and-place mission, and the controller comparison."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import linear
from .control import CascadeController, LQRController
from .model import ContactParams, Mixer, World, quat_from_euler
from .params import Vehicle
from .sim import col, hover_state, simulate, time
from .trajectory import Schedule
from .turbulence import wind_field

CRUISE_POWER_KEYS = ("P_forward", "P_forward_curve", "P_forward(V)")


@dataclass
class Setup:
    veh: Vehicle
    gains: dict
    lqr: dict
    dt: float
    fast: bool
    req: object
    di: object
    state: object

    @classmethod
    def build(cls, veh, ctx, state):
        dt = 2e-3 if ctx.fast else 1e-3
        return cls(veh=veh, gains=linear.cascade_gains(veh), lqr=linear.design_lqr(veh),
                   dt=dt, fast=ctx.fast, req=ctx.req, di=ctx.di, state=state)

    def pid(self):
        return CascadeController(self.veh, self.gains, "euler")

    def so3ctrl(self):
        return CascadeController(self.veh, self.gains, "so3")

    def lqrctrl(self):
        return LQRController(self.veh, self.lqr)

    def T(self, full: float, fast: float) -> float:
        return fast if self.fast else full

    def sim(self, ctrl, x0, schedule, t_end, **kw):
        return simulate(self.veh, ctrl, x0, schedule, t_end, dt=self.dt, delay_s=self.gains["design"]["T_delay_s"] - 0.5e-3,
                        **kw)

    # geometry helpers --------------------------------------------------
    def cg_z_for_gap(self, payload_top_z: float, gap: float) -> float:
        """CG height that puts the level gripper face ``gap`` above the payload top."""
        return payload_top_z + gap - self.veh.face[2]

    def cg_z_on_ground(self) -> float:
        static = self.veh.m * self.veh.g / (4 * ContactParams.for_vehicle(self.veh).k_leg)
        return -float(np.min(self.veh.leg_tips[:, 2])) - static

    def pedestal_radius(self) -> float:
        return 0.5 * self.veh.payload_radius


def _result(name, metric, value, criterion, ok, unit=""):
    return {"name": name, "metric": metric, "value": float(value) if value is not None else None, "unit": unit,
            "criterion": criterion, "pass": bool(ok)}


def _tilt_deg(res):
    roll, pitch = col(res, "roll"), col(res, "pitch")
    return np.degrees(np.arccos(np.clip(np.cos(roll) * np.cos(pitch), -1, 1)))


# ----------------------------------------------------------------------
def hover(S: Setup):
    z0 = 1.5
    x0 = hover_state(S.veh, (0, 0, z0))
    Tend = S.T(6.0, 3.0)
    sched = Schedule().start((0, 0, z0), hold=Tend)
    res = S.sim(S.pid(), x0, sched.at, Tend)
    t = time(res)
    m = t > Tend - 2.0
    thr = np.mean([col(res, f"motor_{i}")[m] for i in range(4)])
    P = float(np.mean(col(res, "power_total")[m]))
    lo, hi = S.req.requirements["R6"].target
    r = _result("Hover, no wind", "hover throttle", thr, f"{lo:.2f}-{hi:.2f} (R6)", lo <= thr <= hi, "-")
    return res, r, {"throttle": thr, "power_W": P}


def wind(S: Setup):
    z0 = 1.5
    V = S.di.wind_speed
    Tend = S.T(15.0, 8.0)
    t_step = 2.0
    n = int(round(Tend / S.dt))
    wf = wind_field(n, S.dt, t_step, V, heading_rad=0.0, altitude_m=z0, intensity="light", seed=7)
    x0 = hover_state(S.veh, (0, 0, z0))
    res = S.sim(S.pid(), x0, lambda t: {"p": (0.0, 0.0, z0)}, Tend, wind=wf)
    t = time(res)
    m = t >= t_step
    err = np.hypot(col(res, "x")[m], col(res, "y")[m])
    e_max = float(np.max(err))
    tgt = float(S.req.requirements["R12"].target)
    r = _result(f"Step {V:.0f} m/s wind + Dryden (light)", "max horizontal error", e_max, f"<= {tgt} m (R12)", e_max <= tgt, "m")
    return res, r, {"wind": wf[::int(round(0.01 / S.dt))], "e_max": e_max, "e_rms": float(np.sqrt(np.mean(err ** 2)))}


def cruise(S: Setup):
    V = S.di.cruise_speed
    z0 = 1.5
    Tend = S.T(16.0, 9.0)
    t_ramp = 5.0 if not S.fast else 3.5

    def sched(t):
        s = min(max(t / t_ramp, 0.0), 1.0)
        v = V * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        a = V * (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / t_ramp
        return {"p": (0.0, 0.0, z0), "pos_axes": (0, 1, 1), "v_ff": (v, 0.0, 0.0), "a_ff": (a, 0.0, 0.0), "v_xy_max": 1.3 * V}

    x0 = hover_state(S.veh, (0, 0, z0))
    res = S.sim(S.pid(), x0, sched, Tend)
    t = time(res)
    m = t > Tend - 3.0
    theta = float(np.mean(_tilt_deg(res)[m]))
    vx = float(np.mean(col(res, "vx")[m]))
    P = float(np.mean(col(res, "power_total")[m]))
    st = S.state
    th_ref = st.get("theta_cruise") if st is not None and "theta_cruise" in st else None
    src = "m3_aero"
    if th_ref is None:
        from ..core.reference_state import REFERENCE_VALUES
        th_ref, src = REFERENCE_VALUES["theta_cruise"][0], "reference fixture"
    th_ref_deg = math.degrees(float(th_ref))
    dev = abs(theta - th_ref_deg) / max(th_ref_deg, 1e-6)
    P_ref = None
    for k in CRUISE_POWER_KEYS:
        if st is not None and k in st:
            d = st[k]
            if isinstance(d, dict) and "V" in d and "P" in d:
                P_ref = float(np.interp(V, d["V"], d["P"]))
                break
    out = [_result(f"Cruise {V:.0f} m/s", "tilt vs M3 theta_cruise", 100 * dev, "within 10 %", dev <= 0.10, "%")]
    if P_ref:
        dP = abs(P - P_ref) / P_ref
        out.append(_result(f"Cruise {V:.0f} m/s", "power vs M3 P_forward", 100 * dP, "within 10 %", dP <= 0.10, "%"))
    return res, out, {"tilt_deg": theta, "tilt_ref_deg": th_ref_deg, "tilt_ref_source": src, "speed": vx,
                      "power_W": P, "power_ref_W": P_ref}


def _pickup_geometry(S: Setup):
    veh = S.veh
    h_eq = veh.equilibrium_gap()
    h_cap = veh.capture_gap()
    h_app = veh.peak_gap()
    if np.isfinite(h_cap):
        h_app = min(max(h_app, h_eq if np.isfinite(h_eq) else 0.0), 0.8 * h_cap)
    return h_app, h_eq, h_cap


def pickup(S: Setup):
    veh = S.veh
    top = 0.5
    ped = (0.0, 0.0, S.pedestal_radius(), top)
    off = 0.005  # payload 5 mm off-centre -> CG shift and pad load
    h_app, h_eq, _ = _pickup_geometry(S)
    zc = S.cg_z_for_gap(top + veh.payload_thickness, h_app)
    pc = (-veh.face[0], -veh.face[1], zc)  # gripper face centred over the pedestal
    x0 = hover_state(veh, pc, payload_top=(off, 0.0, top + veh.payload_thickness))
    t_on = 1.0
    sched = Schedule(a_max_z=1.0, v_max=0.5).start(pc, hold=t_on).hold(1.5, gripper=True, label="grip") \
        .move((pc[0], pc[1], pc[2] + 0.5), label="climb").hold(1.0)
    res = S.sim(S.pid(), x0, sched.at, sched.t_end, world=World(pedestals=[ped]))
    t = time(res)
    m = t >= t_on
    dip = float(np.max(col(res, "z_sp")[m] - col(res, "z")[m]))
    tilt = float(np.max(_tilt_deg(res)[m]))
    ok_att = res["was_attached"] and not res["dropped"]
    out = [
        _result("Payload pickup (step mass + CG shift)", "altitude dip", dip, "<= 0.1 m", dip <= 0.1 and ok_att, "m"),
        _result("Payload pickup (step mass + CG shift)", "attitude kick", tilt, "<= 5 deg", tilt <= 5.0 and ok_att, "deg"),
    ]
    return res, out, {"dip": dip, "tilt": tilt, "h_approach": h_app, "h_eq": h_eq, "attached": res["was_attached"],
                      "dropped": res["dropped"], "slip": res["slip"]}


def release(S: Setup):
    veh = S.veh
    z0 = 1.5
    h_eq = veh.equilibrium_gap()
    if not np.isfinite(h_eq):
        h_eq = veh.h_star
    x0 = hover_state(veh, (0, 0, z0))
    # trim for drone + payload, payload floating at the equilibrium gap under the face
    om = Mixer(veh).omega((veh.m + veh.m_p) * veh.g, (0.0, 0.0, 0.0))
    x0[13:17] = [float(o) for o in om]
    x0[17:20] = [veh.face[0], veh.face[1], z0 + veh.face[2] - h_eq]
    t_off = 1.5
    sched = Schedule().start((0, 0, z0), gripper=True, hold=t_off).hold(S.T(4.0, 2.5), gripper=False, label="release")
    res = S.sim(S.pid(), x0, sched.at, sched.t_end)
    t = time(res)
    m = t >= t_off
    over = float(np.max(col(res, "z")[m] - col(res, "z_sp")[m]))
    held = bool(np.all(col(res, "payload_attached")[(t > 0.3) & (t < t_off)] > 0.5))
    r = _result("Payload release", "climb overshoot", over, "<= 0.2 m", over <= 0.2 and held, "m")
    return res, r, {"overshoot": over, "held_before_release": held}


def motor70(S: Setup):
    z0 = 1.5
    x0 = hover_state(S.veh, (0, 0, z0))
    sched = Schedule().start((0, 0, z0), hold=1.0).move((1.0, 1.0, z0)).hold(S.T(4.0, 2.0))
    res = S.sim(S.pid(), x0, sched.at, sched.t_end, motor_cap=(0, 0.70))
    t = time(res)
    tilt = float(np.max(_tilt_deg(res)))
    e_end = float(np.hypot(col(res, "x")[-1] - 1.0, col(res, "y")[-1] - 1.0))
    z_err = float(np.max(np.abs(col(res, "z") - z0)))
    ok = tilt < 30.0 and e_end < 0.2 and z_err < 0.3
    r = _result("One motor limited to 70 %", "final position error", e_end, "controllable: < 0.2 m, tilt < 30 deg", ok, "m")
    return res, r, {"tilt_max": tilt, "e_end": e_end, "z_err_max": z_err}


def mission(S: Setup):
    """Take off, fly 2 m, descend, grip, carry 2 m, place, return, land (after ANKA V2's 29 s mission)."""
    veh = S.veh
    top = 0.5
    rad = S.pedestal_radius()
    A, B = (2.0, 0.0), (4.0, 0.0)
    peds = [(A[0], A[1], rad, top), (B[0], B[1], rad, top)]
    h_app, h_eq, _ = _pickup_geometry(S)
    if not np.isfinite(h_eq):
        h_eq = veh.h_star
    fx, fy = -veh.face[0], -veh.face[1]
    z_cr = 1.2
    z_ground = S.cg_z_on_ground()
    z_above = S.cg_z_for_gap(top + veh.payload_thickness, 0.15)
    z_grip = S.cg_z_for_gap(top + veh.payload_thickness, h_app)
    # place: payload bottom 3 mm above pedestal B while floating at h_eq
    z_place = S.cg_z_for_gap(top + 0.003 + veh.payload_thickness, h_eq)
    z_above_B = z_place + 0.15
    sc = Schedule(v_max=1.5, a_max_xy=0.5 * veh.g * math.tan(math.radians(25.0)), a_max_z=1.0)
    sc.start((0, 0, z_ground), hold=0.5, label="armed")
    sc.move((0, 0, z_cr), label="take-off")
    sc.move((A[0] + fx, A[1] + fy, z_cr), label="fly to payload")
    sc.move((A[0] + fx, A[1] + fy, z_above), label="descend")
    sc.move((A[0] + fx, A[1] + fy, z_grip), label="approach", v_max=0.1, a_max=0.3)
    sc.hold(1.2, gripper=True, label="grip")
    sc.move((A[0] + fx, A[1] + fy, z_cr), label="lift")
    sc.move((B[0] + fx, B[1] + fy, z_cr), label="carry")
    sc.move((B[0] + fx, B[1] + fy, z_above_B), label="descend")
    sc.move((B[0] + fx, B[1] + fy, z_place), label="place", v_max=0.1, a_max=0.3)
    sc.hold(1.0, gripper=False, label="release")
    sc.move((B[0] + fx, B[1] + fy, z_cr), label="climb")
    sc.move((0, 0, z_cr), label="return")
    sc.move((0, 0, z_ground + 0.05), label="descend")
    sc.move((0, 0, z_ground - 0.05), label="land", v_max=0.2, a_max=0.5, land=True)
    sc.hold(1.5, label="disarm", land=True)
    payload0 = (A[0], A[1], top + veh.payload_thickness)
    x0 = hover_state(veh, (0, 0, z_ground), payload_top=payload0)
    x0[13:17] = [veh.om_idle] * 4
    res = S.sim(S.pid(), x0, sc.at, sc.t_end, world=World(pedestals=peds))
    xf = res["x_final"]
    placed = (math.hypot(xf[17] - B[0], xf[18] - B[1]) < rad) and abs(xf[19] - (top + veh.payload_thickness)) < 0.005
    landed = res["disarmed"] and math.hypot(xf[0], xf[1]) < 0.15
    tilt = float(np.max(_tilt_deg(res)))
    t = time(res)
    E = float(np.trapezoid(col(res, "power_total"), t)) if hasattr(np, "trapezoid") else float(np.trapz(col(res, "power_total"), t))
    ok = res["was_attached"] and not res["dropped"] and placed and landed
    r = _result("Pick-and-place mission", "picked, carried, placed, landed", float(ok),
                "all four true", ok, "-")
    info = {"picked": res["was_attached"], "dropped": res["dropped"], "placed": placed, "landed": landed,
            "duration_s": sc.t_end, "energy_J": E, "tilt_max_deg": tilt, "slip_m": res["slip"],
            "events": [(s.t0, s.label) for s in sc.segments], "pedestals": peds, "payload_final": xf[17:20]}
    return res, r, info


# ----------------------------------------------------------------------
def _thrust_effort(S, res):
    veh = S.veh
    t = time(res)
    Ts = []
    for i in range(4):
        u = np.clip(col(res, f"motor_{i}"), 0, 1)
        om = np.array([veh.omega_at_throttle(v) for v in u])
        Ts.append(veh.kT * om ** 2)
    Ts = np.array(Ts)
    dT = Ts - veh.m * veh.g / 4
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integ(np.sum(dT ** 2, axis=0), t))


def _step_metrics(t, y, t0, y0, y1):
    d = y1 - y0
    m = t >= t0
    tt, yy = t[m] - t0, (y[m] - y0) / d
    try:
        t10 = tt[np.argmax(yy >= 0.1)]
        t90 = tt[np.argmax(yy >= 0.9)]
        rise = float(t90 - t10) if np.any(yy >= 0.9) else float("nan")
    except ValueError:
        rise = float("nan")
    over = float(max(0.0, (np.max(yy) - 1.0) * 100))
    outside = np.where(np.abs(yy - 1.0) > 0.02)[0]
    settle = float(tt[outside[-1]]) if len(outside) and outside[-1] < len(tt) - 1 else float("nan")
    return rise, over, settle


def comparison(S: Setup):
    z0 = 3.0
    Tend = S.T(6.0, 4.0)
    out = {"step_x_1m": {}, "large_tilt": {}}
    traces = {"step": {}, "tilt": {}}
    ctrls = {"PID (Euler att.)": S.pid, "PID (SO(3) att.)": S.so3ctrl, "LQR": S.lqrctrl}
    for name, mk in ctrls.items():
        x0 = hover_state(S.veh, (0, 0, z0))
        res = S.sim(mk(), x0, lambda t: {"p": (1.0 if t >= 0.5 else 0.0, 0.0, z0)}, Tend)
        t = time(res)
        rise, over, settle = _step_metrics(t, col(res, "x"), 0.5, 0.0, 1.0)
        out["step_x_1m"][name] = {"rise_s": rise, "overshoot_pct": over, "settling_s": settle,
                                  "tilt_max_deg": float(np.max(_tilt_deg(res))), "effort_N2s": _thrust_effort(S, res)}
        traces["step"][name] = (t, col(res, "x"))
    T2 = S.T(4.0, 3.0)
    for name, mk in ctrls.items():
        x0 = hover_state(S.veh, (0, 0, z0))
        x0[6:10] = quat_from_euler(math.radians(70), math.radians(-60), math.radians(90))
        res = S.sim(mk(), x0, lambda t: {"p": (0.0, 0.0, z0), "yaw": 0.0}, T2)
        t = time(res)
        r, p, y = col(res, "roll"), col(res, "pitch"), col(res, "yaw")
        qs = np.array([quat_from_euler(a, b, c) for a, b, c in zip(r, p, y)])
        err = np.degrees(2 * np.arccos(np.clip(np.abs(qs[:, 0]), 0, 1)))
        bad = np.where(err > 5.0)[0]
        rec = float(t[bad[-1]]) if len(bad) and bad[-1] < len(t) - 1 else float("nan")
        out["large_tilt"][name] = {"recovery_to_5deg_s": rec, "altitude_loss_m": float(z0 - np.min(col(res, "z"))),
                                   "final_pos_err_m": float(np.hypot(col(res, "x")[-1], col(res, "y")[-1])),
                                   "max_rate_deg_s": float(np.degrees(np.max(np.abs(np.column_stack(
                                       [col(res, "p"), col(res, "q"), col(res, "r")])))))}
        traces["tilt"][name] = (t, err)
    return out, traces
