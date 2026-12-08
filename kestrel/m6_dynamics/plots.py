"""MATLAB-style figures for M6."""

from __future__ import annotations

import numpy as np

from ..core import plotting as mp
from . import linear
from .sim import col, time

MOD = "m6_dynamics"


def bode(gains, veh, margins) -> str:
    w = linear.W_GRID
    fig, (a1, a2) = mp.figure(2, 1, size=(6.4, 5.6), sharex=True)
    for i, (axis, ls) in enumerate((("roll", "-"), ("yaw", "--"))):
        k = 0 if axis == "roll" else 2
        r = gains["rate"]
        mag, ph = linear.loop_response(w, r["kp"][k], r["ki"][k], r["kd"][k], r["tau_f"], veh.tau_m,
                                       gains["design"]["T_delay_s"])
        lab = "roll/pitch rate loop" if axis == "roll" else "yaw rate loop"
        a1.semilogx(w / (2 * np.pi), 20 * np.log10(mag), ls, color=mp.color(i), label=lab)
        a2.semilogx(w / (2 * np.pi), ph, ls, color=mp.color(i), label=lab)
    m = margins["roll"]
    a1.axhline(0, color="k", lw=0.8)
    a2.axhline(-180, color="k", lw=0.8)
    if np.isfinite(m["w_c"]):
        a1.axvline(m["f_c_hz"], color=mp.color(3), lw=0.8, ls=":")
        a2.axvline(m["f_c_hz"], color=mp.color(3), lw=0.8, ls=":")
    if np.isfinite(m["w_180"]):
        a1.axvline(m["w_180"] / (2 * np.pi), color=mp.color(6), lw=0.8, ls=":")
    a1.set_ylabel("Magnitude (dB)")
    a2.set_ylabel("Phase (deg)")
    a2.set_xlabel("Frequency (Hz)")
    a1.set_ylim(-60, 60)
    a2.set_ylim(-360, 0)
    a1.set_title(f"Open-loop rate loop: GM = {m['GM_dB']:.1f} dB, PM = {m['PM_deg']:.1f} deg, "
                 f"$f_c$ = {m['f_c_hz']:.1f} Hz")
    a1.legend(loc="upper right")
    return str(mp.save(fig, "rate_loop_bode", MOD))


def mission(res, info) -> list[str]:
    out = []
    fig = mp.plt.figure(figsize=(6.4, 5.0))
    ax = fig.add_subplot(projection="3d")
    ax.plot(col(res, "x"), col(res, "y"), col(res, "z"), color=mp.color(0), label="drone CG")
    ax.plot(col(res, "payload_x"), col(res, "payload_y"), col(res, "payload_z"), color=mp.color(1), label="payload")
    for cx, cy, r, top in info["pedestals"]:
        ax.plot([cx, cx], [cy, cy], [0, top], color="k", lw=3)
    x_all = np.concatenate([col(res, "x"), col(res, "payload_x")])
    y_all = np.concatenate([col(res, "y"), col(res, "payload_y")])
    xl = (min(-0.25, x_all.min() - 0.25), x_all.max() + 0.25)
    yc = 0.5 * (y_all.min() + y_all.max())
    yl = (yc - 0.75, yc + 0.75)
    zl = (0.0, max(1.4, col(res, "z").max() + 0.2))
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_zlim(*zl)
    ax.set_box_aspect((xl[1] - xl[0], yl[1] - yl[0], zl[1] - zl[0]))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):  # MATLAB-like white panes, light grid
        a.set_pane_color((1, 1, 1, 1))
        a._axinfo["grid"]["color"] = (0.15, 0.15, 0.15, 0.15)
    ax.set_yticks(np.round([yc - 0.5, yc, yc + 0.5], 2))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=22, azim=-60)
    ax.set_title("Pick-and-place mission")
    ax.legend(loc="upper left")
    out.append(str(mp.save(fig, "mission_3d", MOD)))

    t = time(res)
    fig, (a1, a2, a3) = mp.figure(3, 1, size=(6.4, 6.4), sharex=True)
    a1.plot(t, col(res, "z"), label="drone z")
    a1.plot(t, col(res, "z_sp"), "--", label="setpoint z")
    a1.plot(t, col(res, "payload_z"), label="payload top z")
    a1.set_ylabel("Height (m)")
    a1.set_ylim(0, 1.6)
    a1.legend(loc="upper right", ncol=3)
    a1.set_title("Mission timeline")
    a2.plot(t, col(res, "x"), label="x")
    a2.plot(t, col(res, "payload_x"), label="payload x")
    a2.set_ylabel("x (m)")
    a2.legend(loc="lower right")
    thr = np.column_stack([col(res, f"motor_{i}") for i in range(4)])
    a3.plot(t, thr.mean(axis=1), label="mean throttle")
    a3.plot(t, col(res, "gripper_on"), "--", label="gripper on")
    a3.plot(t, col(res, "payload_attached"), ":", label="payload attached")
    a3.set_ylabel("(-)")
    a3.set_xlabel("Time (s)")
    a3.set_ylim(-0.05, 1.45)
    a3.legend(loc="upper right", ncol=3)
    out.append(str(mp.save(fig, "mission_timeline", MOD)))
    return out


def pickup(res, t_on: float = 1.0) -> str:
    t = time(res)
    fig, (a1, a2, a3) = mp.figure(3, 1, size=(6.4, 6.0), sharex=True)
    a1.plot(t, 1000 * (col(res, "z") - col(res, "z_sp")))
    a1.set_ylabel("$z - z_{sp}$ (mm)")
    a1.set_title("Payload pickup transient (gripper on at t = %.1f s)" % t_on)
    roll, pitch = np.degrees(col(res, "roll")), np.degrees(col(res, "pitch"))
    a2.plot(t, roll, label="roll")
    a2.plot(t, pitch, label="pitch")
    a2.set_ylabel("Angle (deg)")
    a2.legend(loc="upper right")
    gap = col(res, "payload_gap")
    a3.plot(t, 1000 * np.where(np.isfinite(gap) & (gap < 0.05), gap, np.nan))
    a3.set_ylabel("Gap h (mm)")
    a3.set_xlabel("Time (s)")
    for a in (a1, a2, a3):
        a.axvline(t_on, color="k", lw=0.8, ls=":")
    return str(mp.save(fig, "pickup_transient", MOD))


def wind(res, info, t_step: float = 2.0) -> str:
    t = time(res)
    w = info["wind"]
    n = min(len(t), len(w))
    fig, (a1, a2) = mp.figure(2, 1, size=(6.4, 5.0), sharex=True)
    a1.plot(t[:n], w[:n, 0], label="u (along x)")
    a1.plot(t[:n], w[:n, 1], label="v (along y)")
    a1.plot(t[:n], w[:n, 2], label="w (vertical)")
    a1.set_ylabel("Wind (m/s)")
    a1.set_title("8 m/s wind step + Dryden light turbulence")
    a1.legend(loc="upper right", ncol=3)
    err = 100 * np.hypot(col(res, "x"), col(res, "y"))
    a2.plot(t, err, label="horizontal error")
    a2.plot(t, 100 * (col(res, "z") - col(res, "z_sp")), label="altitude error")
    a2.axhline(50, color=mp.color(6), ls="--", lw=1, label="R12 limit 0.5 m")
    a2.set_ylabel("Error (cm)")
    a2.set_xlabel("Time (s)")
    a2.legend(loc="upper right")
    return str(mp.save(fig, "wind_hold", MOD))


def comparison(traces) -> str:
    fig, (a1, a2) = mp.figure(2, 1, size=(6.4, 5.6))
    for i, (name, (t, x)) in enumerate(traces["step"].items()):
        a1.plot(t, x, color=mp.color(i), label=name)
    a1.set_xlabel("Time (s)")
    a1.set_ylabel("x (m)")
    a1.set_title("1 m position step")
    a1.legend(loc="lower right")
    for i, (name, (t, e)) in enumerate(traces["tilt"].items()):
        a2.plot(t, e, color=mp.color(i), label=name)
    a2.axhline(5, color="k", ls=":", lw=0.8)
    a2.set_xlabel("Time (s)")
    a2.set_ylabel("Attitude error (deg)")
    a2.set_title("Recovery from roll 70, pitch -60, yaw 90 deg")
    a2.set_ylim(0, 180)
    a2.legend(loc="upper right")
    return str(mp.save(fig, "controller_comparison", MOD))
