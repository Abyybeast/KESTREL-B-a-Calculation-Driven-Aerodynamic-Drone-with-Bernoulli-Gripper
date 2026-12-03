"""Module 6 — flight dynamics and control (PLAN §9).

Simulates the computed drone in 6-DOF (quaternion attitude, RK4 at 1 kHz, motor lag,
quad-X mixer with saturation, drag, Dryden wind, ground and payload contact, gripper
force from the M5 lift curve) to prove it can hover, cruise, hold position in wind
(R12) and survive the payload pickup before anything is printed.

Reads (docs/INTERFACES.md): m_auw, I_tensor, r_cg, m_payload, L_wheelbase, k_T, k_Q,
omega_max, omega_hover, tau_motor, motor_kv/rm/i0, battery_v_nom, T_hover, CdA_x/y/z,
k_H, leg_params, z_gripper_face, F_lift_curve, R_g, h_star, F_downwash, theta_cruise
(and a P_forward {V, P} curve if M3 writes one).

Writes: pid_gains, margins, a_z_max, a_xy_max, I_motor_peak, wind_pos_error,
throttle_hover_sim, scenario_results, controller_comparison, flight_logs,
m6_missing_inputs.
"""

from __future__ import annotations

import math
import time as _time

import numpy as np

from ..core import paths
from . import linear, plots, scenarios
from .params import Vehicle
from .sim import save_log

SRC = "m6_dynamics"


def _clean(x):
    """numpy -> Python, NaN/inf -> None, so the design state stays strict JSON."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def _peak_acc(results) -> tuple[float, float]:
    """Peak upward and horizontal accelerations while airborne with the payload attached."""
    az, axy = [0.0], [0.0]
    for res in results:
        a = res["acc"]
        if len(a) < 5:
            continue
        k = 5
        sm = np.column_stack([np.convolve(a[:, j], np.ones(k) / k, mode="same") for j in (1, 2, 3)])
        m = (a[:, 4] > 0.5) & (a[:, 5] > 0.5)
        m[:k] = False
        m[-k:] = False
        if np.any(m):
            az.append(float(np.max(sm[m, 2])))
            axy.append(float(np.max(np.hypot(sm[m, 0], sm[m, 1]))))
    return max(0.0, max(az)), max(axy)


def run(state, ctx) -> dict:
    t0 = _time.time()
    veh = Vehicle.from_state(state, ctx)
    if veh.missing:
        ctx.log(f"[m6] using reference values for missing inputs: {', '.join(veh.missing)}")
    S = scenarios.Setup.build(veh, ctx, state)
    margins = linear.rate_margins(S.gains, veh)
    margins_out = {
        "GM_dB": float(min(margins["roll"]["GM_dB"], margins["pitch"]["GM_dB"])),
        "PM_deg": float(min(margins["roll"]["PM_deg"], margins["pitch"]["PM_deg"])),
        "f_c_hz": float(margins["roll"]["f_c_hz"]),
        "T_delay_s": S.gains["design"]["T_delay_s"],
        **{ax: {k: float(v) for k, v in m.items()} for ax, m in margins.items()},
    }
    results, info = {}, {}
    rows = []
    rows.append(scenarios._result("Rate-loop margins (roll/pitch)", "GM / PM", margins_out["GM_dB"],
                                  ">= 6 dB and >= 45 deg", margins_out["GM_dB"] >= 6.0 and margins_out["PM_deg"] >= 45.0, "dB"))
    for name, fn in (("hover", scenarios.hover), ("wind", scenarios.wind), ("cruise", scenarios.cruise),
                     ("pickup", scenarios.pickup), ("release", scenarios.release), ("motor70", scenarios.motor70),
                     ("mission", scenarios.mission)):
        ts = _time.time()
        res, r, inf = fn(S)
        results[name], info[name] = res, inf
        rows.extend(r if isinstance(r, list) else [r])
        ctx.log(f"[m6] {name:8s} {(_time.time() - ts):5.1f} s  " +
                "; ".join(f"{x['metric']}={x['value']:.4g} {'PASS' if x['pass'] else 'FAIL'}" for x in (r if isinstance(r, list) else [r])))
    comp, traces = scenarios.comparison(S)

    logs = {}
    for name, res in results.items():
        p = paths.LOGS / f"m6_{name}.csv"
        save_log(res, p)
        try:
            logs[name] = str(p.relative_to(paths.ROOT))
        except ValueError:
            logs[name] = str(p)

    a_z, a_xy = _peak_acc([results["mission"], results["pickup"], results["release"]])
    I_peak = max(r["I_peak"] for r in results.values())
    figs = []
    if ctx.plots:
        figs.append(plots.bode(S.gains, veh, margins))
        figs.extend(plots.mission(results["mission"], info["mission"]))
        figs.append(plots.pickup(results["pickup"]))
        figs.append(plots.wind(results["wind"], info["wind"]))
        figs.append(plots.comparison(traces))

    gains = _clean(S.gains)
    margins_out = _clean(margins_out)
    rows = _clean(rows)
    comp = _clean(comp)
    st = state
    st.set("pid_gains", gains, "normalised (rate: 1/s, torque = J*(...)); att/vel/pos: 1/s", SRC,
           note="derived by loop shaping from inertia, tau_motor and a 3 ms delay; separation x4 per loop")
    st.set("margins", margins_out, "dB, deg, Hz", SRC)
    st.set("a_z_max", a_z, "m/s^2", SRC, note="peak upward acceleration while carrying the payload (feeds M5)")
    st.set("a_xy_max", a_xy, "m/s^2", SRC, note="peak horizontal acceleration while carrying the payload (feeds M5)")
    st.set("I_motor_peak", I_peak, "A", SRC, note="peak single-motor current over all scenarios (feeds M2)")
    st.set("wind_pos_error", info["wind"]["e_max"], "m", SRC)
    st.set("throttle_hover_sim", float(info["hover"]["throttle"]), "-", SRC)
    st.set("P_hover_sim", float(info["hover"]["power_W"]), "W", SRC)
    st.set("scenario_results", rows, "-", SRC)
    st.set("controller_comparison", comp, "s, %, deg, N^2 s, m", SRC)
    st.set("flight_logs", logs, "path", SRC)
    st.set("m6_plots", figs, "path", SRC)
    st.set("m6_missing_inputs", veh.missing, "-", SRC)
    st.set("mission_summary", _clean({k: v for k, v in info["mission"].items() if k not in ("pedestals",)}), "-", SRC)
    n_pass = sum(r["pass"] for r in rows)
    summary = {"scenarios_passed": f"{n_pass}/{len(rows)}", "GM_dB": margins_out["GM_dB"], "PM_deg": margins_out["PM_deg"],
               "wind_pos_error": info["wind"]["e_max"], "a_z_max": a_z, "a_xy_max": a_xy, "I_motor_peak": I_peak,
               "throttle_hover_sim": info["hover"]["throttle"], "runtime_s": _time.time() - t0,
               "missing_inputs": veh.missing}
    ctx.log(f"[m6] done in {summary['runtime_s']:.1f} s, scenarios {summary['scenarios_passed']}")
    return summary
