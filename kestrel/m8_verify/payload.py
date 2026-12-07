"""Payload capacity: the heaviest payload [kg] the finished design can pick up and carry, limit by limit.

Every limit is the payload at which one requirement or one structural check is met exactly; the smallest one
governs.  Nothing here changes the design: the numbers come from the values the modules wrote.

    gripper (R2)        F_peak / (SF_g (g + a_z,max))                       (M5: gripper_payload_capacity)
    thrust (R5)         n T_max / ((m_auw + m_p) g) = TW_min               ->  m_p = n T_max / (TW_min g) - m_auw
    endurance (R4)      t_hover,gripper(m_p) = R4 target, with M2's operating point and battery model
                        (the blower runs: P_extra = avionics + P_blower), solved by bisection
    frame               arms, root sockets, hub box and pods are sized for the tip load k_dyn T_max with the
                        smallest safety factor SF_frame of those checks (linear elastic, so the load they carry
                        at SF_static is k_dyn T_max SF_frame / SF_static).  With the same dynamic factor in
                        manoeuvres that is a thrust T_max SF_frame / SF_static per arm:
                        m_p = n T_max SF_frame / (SF_static g) - m_auw
    landing gear        the leg fins keep SF_static at the 3 g limit landing load (M4: payload_limit_structure)

The frame number answers "how much could the frame hold": it is a strength limit of the structure, reached
only if the motors could give that thrust, which the thrust limit says they cannot.
"""

from __future__ import annotations

import math
from typing import Callable

LEG_ITEMS = ("leg",)          # SF items driven by the landing load, not by thrust
FRAME_PREFIXES = ("hub ", "root socket", "motor pod")


def thrust_limit(n: int, T_max: float, m_auw: float, tw_min: float, g: float) -> float:
    """Payload [kg] at which n T_max / ((m_auw + m_p) g) = tw_min (negative: R5 is missed with no payload)."""
    return n * T_max / (tw_min * g) - m_auw


def frame_limit(n: int, T_max: float, sf_frame: float, sf_static: float, m_auw: float, g: float) -> float:
    """Payload [kg] the frame carries at SF_static with the same dynamic factor as its sizing load."""
    return n * T_max * sf_frame / (sf_static * g) - m_auw


def frame_safety_factor(sf_items: dict[str, float], sf_cases: dict[str, float]) -> tuple[float, str]:
    """Smallest safety factor of the checks loaded by the rotor thrust: the blade in its thrust cases (M4
    'SF_case'), the hub box girder, the root socket tabs and the pod screws (M4 'SF_items').  The leg cases and
    the leg fin scale with the landing load and are left out."""
    cand = {f"blade, {k}": v for k, v in sf_cases.items() if not k.startswith(LEG_ITEMS)}
    cand.update({k: v for k, v in sf_items.items() if k.startswith(FRAME_PREFIXES)})
    item = min(cand, key=cand.get)
    return float(cand[item]), item


def endurance_limit(t_of_m: Callable[[float], float], t_req: float, m_hi: float, tol: float = 1e-6,
                    max_iter: int = 100) -> tuple[float, bool]:
    """Payload [kg] in [0, m_hi] at which the decreasing endurance t(m) equals t_req (bisection).
    Returns (m, ok); ok is False when even no payload misses t_req (m = 0 then)."""
    if t_of_m(0.0) < t_req:
        return 0.0, False
    if m_hi <= 0.0 or t_of_m(m_hi) >= t_req:
        return max(m_hi, 0.0), True
    lo, hi = 0.0, m_hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if t_of_m(mid) >= t_req:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo, True


def hover_time_function(pm, motor, batt, n: int, m_auw: float, g: float, eta_esc: float, p_extra: float,
                        dod: float, peukert_k: float) -> Callable[[float], float]:
    """t_hover(m_p) [s] with M2's own operating point (prop map, motor, ESC, battery sag) and battery model."""
    from kestrel.m2_propulsion.search import operating_point  # noqa: PLC0415

    def t(m_p: float) -> float:
        T_req = (m_auw + m_p) * g / n
        if T_req > float(pm.T[-1]):
            return 0.0                  # beyond the prop map: cannot hover
        op = operating_point(pm, motor, batt, T_req, n, eta_esc, p_extra)
        return batt.endurance(op.P_elec_total, dod, peukert_k)

    return t


def summarise(limits: dict[str, float]) -> dict:
    """Limits sorted from the smallest; the smallest governs."""
    order = sorted(limits, key=limits.get)
    return {"limits": {k: float(limits[k]) for k in order}, "governing": order[0], "m_max": float(limits[order[0]])}


def _propulsion(state, ctx):
    """Prop map, motor and battery of the chosen set (as M2 built them), or None when the catalog lacks them."""
    import numpy as np  # noqa: PLC0415

    from kestrel.core.io import load_catalog  # noqa: PLC0415
    from kestrel.m2_propulsion.search import PropMap, battery_from_row, motor_from_row  # noqa: PLC0415

    pmap = state.get("prop_map")
    if not pmap:
        return None
    try:
        motors = load_catalog("motors", ctx.catalog_dir).set_index("id")
        batts = load_catalog("batteries", ctx.catalog_dir).set_index("id")
        mr = motors.loc[state["motor_id"]].copy()
        br = batts.loc[state["battery_id"]].copy()
    except (KeyError, FileNotFoundError):
        return None
    mr["id"], br["id"] = state["motor_id"], state["battery_id"]
    pm = PropMap(None, np.asarray(pmap["omega"], float), np.asarray(pmap["T"], float), np.asarray(pmap["Q"], float))
    return pm, motor_from_row(mr), battery_from_row(br)


def capacity(state, ctx) -> dict:
    """Every payload limit of the design [kg], the governing one, and how each was found."""
    di, g = ctx.di, ctx.env.g
    req = ctx.req.requirements
    n = di.n_rotors
    m_auw = float(state["m_auw"])
    T_max = float(state["T_max"])
    limits, how = {}, {}
    if state.get("gripper_payload_capacity") is not None:
        limits["gripper (R2)"] = float(state["gripper_payload_capacity"])
        how["gripper (R2)"] = (f"{state.get('gripper_type')}: F_peak {float(state['F_peak']):.2f} N / "
                               f"(SF_g {di.gripper_safety_factor:g} x (g + a_z))")
    tw_min = float(req["R5"].target)
    limits["thrust (R5)"] = thrust_limit(n, T_max, m_auw, tw_min, g)
    how["thrust (R5)"] = f"{n} x T_max {T_max:.2f} N / ({tw_min:g} g) - m_auw {m_auw:.3f} kg"
    arm = state.get("arm") or {}
    sf_items = state.get("SF_items") or {}
    if arm.get("SF_case") or sf_items:
        sf, item = frame_safety_factor(sf_items, arm.get("SF_case") or {})
        limits["frame (arms, sockets, hub)"] = frame_limit(n, T_max, sf, di.sf_static, m_auw, g)
        how["frame (arms, sockets, hub)"] = (f"SF {sf:.2f} ({item}) at k_dyn T_max -> T_max x SF / SF_static "
                                             f"{di.sf_static:g} per arm")
    if state.get("payload_limit_structure") is not None:
        limits["landing gear (3 g landing)"] = float(state["payload_limit_structure"])
        how["landing gear (3 g landing)"] = "leg fin SF = SF_static at the limit landing load (M4)"
    prop = _propulsion(state, ctx)
    if prop is not None:
        pm, motor, batt = prop
        p_extra = di.avionics_power + float(state.get("P_blower", 0.0))
        t = hover_time_function(pm, motor, batt, n, m_auw, g, di.esc_efficiency, p_extra, di.depth_of_discharge,
                                di.peukert_k)
        t_req = float(req["R4"].target)
        m_hi = max(limits["thrust (R5)"], 0.0) + m_auw          # hover is still possible up to T/W = 1
        m_end, ok = endurance_limit(t, t_req, m_hi)
        limits["endurance (R4)"] = m_end
        how["endurance (R4)"] = (f"t_hover with the blower on = {t_req / 60:.0f} min (M2 operating point, "
                                 f"battery {state['battery_id']})" + ("" if ok else "; missed with no payload"))
        t_at_design = t(di.payload.mass)
    else:
        t_at_design = None
    out = summarise(limits)
    out["how"] = how
    out["m_payload_design"] = float(di.payload.mass)
    out["t_hover_gripper_check"] = {"here": t_at_design, "M2": state.get("t_hover_gripper")}
    return out
