"""Module 8 — verification and report (PLAN §11).

* requirements matrix R1–R12, each checked against the value in design_state
* cross-method checks: momentum vs BEMT, beam vs FEA, drag build-up vs CFD,
  CAD mass vs mass budget, closed-form vs numeric gripper lift, M6 sim vs M2
* ±10 % sensitivity study (tornado) on the frozen design
* report: Markdown + HTML + PDF in outputs/reports/
"""

from __future__ import annotations

import math

import numpy as np

from kestrel.core import paths, plotting
from kestrel.core.context import Context
from kestrel.core.state import DesignState
from kestrel.m1_mass.layout import disk_body_gap  # noqa: F401  (M8 checks the gap M2 sized)

from . import payload, report, sensitivity

SOURCE = "m8_verify"

FMT = {"m_auw": ("{:.3f}", 1), "gripper_payload_capacity": ("{:.3f}", 1), "t_hover": ("{:.1f}", 1 / 60),
       "t_hover_gripper": ("{:.1f}", 1 / 60), "tw_ratio": ("{:.2f}", 1), "throttle_hover": ("{:.3f}", 1),
       "V_min_power": ("{:.2f}", 1), "cruise_power_excess": ("{:.3f}", 1), "delta_tip": ("{:.3f}", 1000), "f1_ratio": ("{:.2f}", 1), "SF_min": ("{:.2f}", 1),
       "wind_pos_error": ("{:.3f}", 1)}
DISPLAY_UNIT = {"t_hover": "min", "t_hover_gripper": "min", "delta_tip": "mm"}


def fmt_value(key: str, v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    f, s = FMT.get(key, ("{:.4g}", 1))
    return f.format(float(v) * s)


def fmt_target(req) -> str:
    s = 1 / 60 if req.quantity in ("t_hover", "t_hover_gripper") else (1000 if req.quantity == "delta_tip" else 1)
    u = DISPLAY_UNIT.get(req.quantity, req.unit)
    u = "" if u == "-" else u
    if req.comparator == "true":
        return "true"
    if req.comparator == "between":
        lo, hi = req.target
        return f"{lo * s:g} – {hi * s:g} {u}".strip()
    if req.comparator == "abs_le":
        return f"{req.reference:g} ± {req.target * s:g} {u}"
    return f"{req.comparator} {req.target * s:g} {u}".strip()


def requirements_matrix(state: DesignState, ctx: Context) -> list[dict]:
    rows = []
    for rid, req in ctx.req.requirements.items():
        v = state.get(req.quantity)
        ok, margin = req.check(v)
        rows.append({"id": rid, "text": req.text, "quantity": req.quantity, "value": v, "value_str": fmt_value(req.quantity, v),
                     "unit": "" if DISPLAY_UNIT.get(req.quantity, req.unit) == "-" else DISPLAY_UNIT.get(req.quantity, req.unit),
                     "target": fmt_target(req), "pass": bool(ok),
                     "margin": margin, "source": state.source(req.quantity) if req.quantity in state else "not computed",
                     "verified_by": req.verified_by, "note": req.note or ""})
    return rows


def _check(name, a_label, a, b_label, b, tol, kind="rel", note="") -> dict:
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return {"check": name, "a": a_label, "b": b_label, "value_a": a, "value_b": b, "error": None, "tolerance": tol,
                "status": "not run", "note": note}
    err = abs(a - b) / abs(b) if kind == "rel" else abs(a - b)
    return {"check": name, "a": a_label, "b": b_label, "value_a": float(a), "value_b": float(b), "error": float(err),
            "tolerance": tol, "kind": kind, "status": "pass" if err <= tol else "fail", "note": note}


# CAD part group -> mass estimate written by the sizing module before any CAD exists
SIZING_MASS = {"arm_blades": "m_arm_blades", "arm_sockets": "m_arm_sockets", "hub_webs": "m_hub_webs",
               "plates": "m_plates", "leg_fins": "m_leg_fins", "motor_pods": "m_motor_pods"}


def cad_mass_pairs(state: DesignState) -> dict[str, tuple[float, float]]:
    """{group: (CAD solid mass, sizing-module estimate)} for every group both methods give [kg]."""
    cad = state.get("cad_parts") or {}
    pairs = {g: (float(cad[g]["mass"]), float(state.get(k))) for g, k in SIZING_MASS.items()
             if g in cad and state.get(k) is not None and float(state.get(k)) > 0}
    if "gripper_structure" in cad and state.get("m_gripper") is not None and state.get("blower_mass") is not None:
        pairs["gripper_structure"] = (float(cad["gripper_structure"]["mass"]),
                                      float(state.get("m_gripper")) - float(state.get("blower_mass")))
    return pairs


def cad_mass_checks(state: DesignState, di) -> list[dict]:
    """CAD solids (M7) vs the analytic part masses of M4/M5: total and the worst part group.

    Once M7 has run, M1 uses the CAD masses, so comparing m_cad with m_auw would be circular;
    the independent comparison is CAD geometry vs the sizing modules' own volume models.
    """
    pairs = cad_mass_pairs(state)
    if not pairs:
        return [_check("Structure mass: CAD solids vs sizing estimates", "CAD", None, "M4/M5", None,
                       di.cad_mass_tolerance, note="M7 not run")]
    a, b = sum(p[0] for p in pairs.values()), sum(p[1] for p in pairs.values())
    detail = ", ".join(f"{g} {pa * 1e3:.0f}/{pb * 1e3:.0f} g" for g, (pa, pb) in pairs.items())
    worst = max(pairs, key=lambda g: abs(pairs[g][0] / pairs[g][1] - 1.0))
    wa, wb = pairs[worst]
    return [_check("Structure mass: CAD solids vs sizing estimates (total)", "CAD", a, "M4/M5", b,
                   di.cad_mass_tolerance, note=f"CAD/sizing per group: {detail}"),
            _check(f"Worst part group: {worst.replace('_', ' ')}, CAD vs sizing estimate", "CAD", wa, "sizing", wb,
                   di.cad_part_mass_tolerance, note="the design uses the CAD mass (M1 after M7)")]


def _cfd_note(case: dict, level: str) -> str:
    """Honest qualifiers of one CFD run: mesh level, residuals, unsteadiness of C_D."""
    parts = [f"{level} mesh, mesh independence (< 3 %) not verified",
             "residuals reached the target" if case.get("converged") else "residuals did not reach the target"]
    if case.get("CD_unsteadiness") is not None:
        parts.append(f"C_D scatter {case['CD_unsteadiness']:.1%}")
    return "; ".join(parts)


def disk_gap_check(state: DesignState, ctx: Context) -> dict:
    """With no canopy the battery is the tallest thing on the hub and can reach above the prop plane: the
    disks must clear it (and the plates) in plan by the prop-to-prop tip clearance."""
    from kestrel.m1_mass.layout import layout  # noqa: PLC0415

    L, D = state.get("L_wheelbase"), state.get("prop_D")
    name = "Prop disk to hub body (battery, plates) gap in plan"
    need = ctx.di.tip_clearance_ratio * float(D or 0.0)
    if L is None or D is None:
        return _check(name, "gap", None, "required", need, 0.0, kind="abs")
    lay = layout(state, ctx)
    gap = disk_body_gap(float(L), float(D), lay["battery_dims"], lay["plate"]["half_side"])
    ok = gap >= need - 1e-9
    return {"check": name, "a": "gap", "b": "required", "value_a": gap, "value_b": need,
            "error": max(0.0, need - gap), "tolerance": 0.0, "kind": "abs", "status": "pass" if ok else "fail",
            "note": "required: the prop-to-prop tip clearance (tip_clearance_ratio x D)"}


def cross_checks(state: DesignState, ctx: Context) -> list[dict]:
    di = ctx.di
    out = [disk_gap_check(state, ctx)]
    out.append(_check("Hover shaft power: momentum (FM seed) vs BEMT", "momentum", state.get("P_shaft_momentum"),
                      "BEMT", state.get("P_shaft_bemt"), di.bemt_tolerance, note="Phase 2 gate"))
    fea = state.get("fea_report") or {}
    note = "S4 shell on the mid-surface, root clamped, tip body on a rigid body (mass cluster)"
    out.append(_check("Arm tip deflection: beam model vs CalculiX shell model", "FEA", fea.get("delta_tip"),
                      "beam", state.get("delta_tip"), di.fea_tolerance,
                      note=note if fea.get("ran") else fea.get("reason", "FEA not run")))
    out.append(_check("Arm first mode: beam model vs CalculiX shell model", "FEA", fea.get("f1"), "beam",
                      state.get("f1_arm"), di.fea_tolerance,
                      note=note if fea.get("ran") else fea.get("reason", "FEA not run")))
    cfd = state.get("cfd_report") or {}
    if cfd.get("ran") and cfd.get("D_cfd"):
        out.append(_check(f"Body drag at {cfd.get('V', di.cruise_speed):g} m/s: build-up vs CFD (OpenFOAM)", "CFD",
                          cfd.get("D_cfd"), "build-up", cfd.get("D_model"), di.cfd_tolerance,
                          note="rotors not modelled; " + _cfd_note(cfd.get("case1") or {}, cfd.get("level", "coarse"))))
        if cfd.get("cdl_cfd") is not None:
            note2 = (f"section {cfd.get('case2_member')} in the slipstream, 2-D slab at its effective normal speed; "
                     "steady RANS averaged over the last writes; "
                     + _cfd_note(cfd.get("case2") or {}, cfd.get("level", "coarse")))
            out.append(_check("Blade drag area per length in the rotor slipstream: cross-flow model vs CFD "
                              "case 2", "CFD", cfd.get("cdl_cfd"), "cross-flow model", cfd.get("cdl_model"),
                              di.cfd_tolerance, note=note2))
            out.append(_check("Arm download in hover: segment model vs CFD case 2 (scaled by the section ratio)",
                              "CFD", cfd.get("arm_download_cfd"), "segment model", cfd.get("arm_download_model"),
                              di.cfd_tolerance, note="the CFD/model ratio of the governing section applied to the "
                              "whole arm"))
    else:
        out.append(_check("Body drag: build-up vs CFD (OpenFOAM)", "CFD", None, "build-up", state.get("D_total_cruise"),
                          di.cfd_tolerance, note=cfd.get("reason", "CFD not run (pipeline option --cfd)")))
    out.extend(cad_mass_checks(state, di))
    if state.get("F_lift_curve") and state.get("gripper_type") == "bernoulli" and state.get("Q_blower"):
        from kestrel.m5_gripper import radial as rd  # noqa: PLC0415

        args = (state["h_star"], state["Q_blower"], state["r_0"], state["R_g"], ctx.env.rho, ctx.env.mu)
        out.append(_check("Gripper lift at h*: closed form vs numerical integration", "closed form", rd.lift(*args),
                          "numeric", rd.lift_numeric(*args), 0.01))
    if state.get("throttle_hover_sim") is not None:
        out.append(_check("Hover throttle: 6-DOF simulation vs M2 operating point", "M6", state.get("throttle_hover_sim"),
                          "M2", state.get("throttle_hover"), 0.03, kind="abs"))
    if state.get("P_hover_sim") is not None:
        out.append(_check("Hover power: 6-DOF simulation vs M2", "M6", state.get("P_hover_sim"), "M2", state.get("P_hover"),
                          0.10))
    out.append(_check("Endurance: battery model (Peukert, sag) vs 0.8 C V / P", "model", state.get("t_hover"), "formula",
                      state.get("t_hover_simple"), 0.15, note="different fidelity, informative"))
    return out


def run(state: DesignState, ctx: Context) -> dict:
    S = SOURCE
    mat = requirements_matrix(state, ctx)
    cc = cross_checks(state, ctx)
    try:
        sens = sensitivity.run_study(state, ctx)
    except Exception as exc:  # report the gap instead of losing the whole report
        sens = {"baseline": {}, "rows": [], "error": f"{type(exc).__name__}: {exc}"}
    try:
        cap = payload.capacity(state, ctx)
        state.set("payload_capacity", cap, "kg", S, f"{cap['m_max']:.3f} kg, set by {cap['governing']}")
    except (KeyError, TypeError, ValueError) as exc:   # a missing input: report the gap, keep the report
        cap = {"limits": {}, "error": f"{type(exc).__name__}: {exc}"}
        state.set("payload_capacity", cap, "kg", S, "not computed")
    n_pass = sum(r["pass"] for r in mat)
    state.set("requirements_matrix", mat, "-", S)
    state.set("cross_checks", cc, "-", S)
    state.set("sensitivity", sens, "-", S)
    state.set("requirements_passed", n_pass, "-", S, f"{n_pass} of {len(mat)}")
    ec = state.get("electronics_checks") or []
    state.set("design_closed", n_pass == len(mat) and all(c["status"] != "fail" for c in cc)
              and all(c["pass"] for c in ec), "-", S, "requirements, cross-checks and M9 electrical checks")
    if ctx.plots:
        _plots(state, ctx, mat, sens)
        if cap.get("limits"):
            _payload_plot(cap)
    files = report.write(state, ctx)
    state.set("report_files", {k: str(v) for k, v in files.items()}, "-", S)
    return {"passed": n_pass, "total": len(mat), "failed": [r["id"] for r in mat if not r["pass"]],
            "cross_checks": {c["check"]: c["status"] for c in cc}, "report": {k: str(v) for k, v in files.items()},
            "sensitivity_error": sens.get("error"), "payload_max_kg": cap.get("m_max"),
            "payload_governing": cap.get("governing")}


def _payload_plot(cap: dict) -> None:
    """Every payload limit as a bar, the design payload as a line; the governing limit in red."""
    names = list(cap["limits"])[::-1]
    vals = [cap["limits"][k] for k in names]
    fig, ax = plotting.figure(size=(7.6, 3.8))
    cols = [plotting.color(6) if k == cap["governing"] else plotting.color(0) for k in names]
    ax.barh(names, vals, color=cols, edgecolor="k", lw=0.5)
    for i, v in enumerate(vals):
        ax.text(max(v, 0.0), i, f"  {v:.3f} kg", va="center", fontsize=8)
    ax.axvline(cap["m_payload_design"], color="k", ls="--", lw=1.2, label="design payload")
    ax.axvline(0.0, color="k", lw=0.8)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("Payload [kg] (symmetric log scale)")
    ax.set_title(f"Payload capacity: {cap['m_max']:.3f} kg, set by {cap['governing']}")
    ax.legend(loc="lower right")
    plotting.save(fig, "payload_capacity", SOURCE)


def _plots(state, ctx, mat, sens):
    S = SOURCE
    # requirement margins
    fig, ax = plotting.figure(size=(7.0, 4.4))
    ids = [r["id"] for r in mat][::-1]
    m = [max(min(r["margin"], 2.0), -1.0) if r["margin"] == r["margin"] else -0.04 for r in mat][::-1]
    cols = [plotting.color(4) if r["pass"] else plotting.color(6) for r in mat][::-1]
    ax.barh(ids, m, color=cols, edgecolor="k", lw=0.5)
    for i, r in enumerate(mat[::-1]):
        val = "not computed" if r["value"] is None else f"{r['value_str']} {r['unit']}".strip()
        ax.text(max(m[i], 0) + 0.03, i, f"{val}  (target {r['target']})", va="center", fontsize=7,
                color="k" if r["pass"] else plotting.color(6))
    ax.axvline(0, color="k", lw=1)
    ax.set_xlim(-1.05, 2.6)
    ax.set_xlabel("Normalised margin (> 0: requirement met, clipped to [-1, 2])")
    ax.set_title(f"Requirements R1–R12: {sum(r['pass'] for r in mat)} of {len(mat)} met")
    plotting.save(fig, "requirement_margins", S)

    hist = state.history or []
    if hist:
        fig, ax = plotting.figure(size=(6.4, 3.8))
        its = [0] + [h["iteration"] for h in hist]
        ms = [ctx.di.seed_auw] + [h["m_auw"] for h in hist]
        ax.plot(its, ms, "-o", color=plotting.color(0), mfc="w", label="all-up mass (M1)")
        ax.axhline(ctx.req.requirements["R1"].target, color=plotting.color(6), ls="--", label="R1 limit")
        for h in hist:
            ax.annotate(f"{h['dm_rel']:+.1%}", (h["iteration"], h["m_auw"]), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7)
        ax.set_xticks(its, ["seed"] + [str(i) for i in its[1:]])
        ax.set_xlabel("Iteration")
        ax.set_ylabel("All-up mass $m_{AUW}$ [kg]")
        ax.set_title(f"AUW loop ({'converged' if state.meta.get('converged') else 'not converged'}, tol "
                     f"{ctx.di.convergence_tol:.0%})")
        ax.legend(fontsize=8)
        plotting.save(fig, "convergence", S)

    rows = sens.get("rows") or []
    if not rows:
        return
    outs = [("t_hover", "Hover endurance [min]", 1 / 60), ("tw_ratio", "Thrust / weight [-]", 1),
            ("throttle_hover", "Hover throttle [-]", 1), ("cruise_power_excess", "Cruise power excess P(10 m/s) / $P_{min}$ - 1 [-]", 1),
            ("t_hover_gripper", "Endurance, gripper on [min]", 1 / 60), ("f1_ratio", "Arm $f_1 / f_{rotor}$ [-]", 1)]
    fig, axs = plotting.figure(3, 2, size=(10.5, 9.0))
    legend = {}
    for ax, (key, label, sc) in zip(np.ravel(axs), outs):
        base = sens["baseline"].get(key)
        if base is None:
            ax.set_visible(False)
            continue
        params = []
        for r in rows:
            if r["output"] == key and r["parameter"] not in params and abs(r["change"]) > 1e-6:
                params.append(r["parameter"])
        spans = []
        for p in params:
            vals = {r["level"]: r["value"] for r in rows if r["output"] == key and r["parameter"] == p}
            spans.append((p, vals))
        spans.sort(key=lambda s: max(abs(v - base) for v in s[1].values()))
        for i, (p, vals) in enumerate(spans):
            for lv, v in vals.items():
                c = plotting.color(0) if lv == "+10%" else (plotting.color(1) if lv == "-10%" else plotting.color(3))
                ax.barh(i, (v - base) * sc, left=base * sc, color=c, edgecolor="k", lw=0.4, height=0.6,
                        label=lv if i == len(spans) - 1 or lv.startswith("hot") else None)
        ax.set_yticks(range(len(spans)), [s[0] for s in spans], fontsize=8)
        ax.axvline(base * sc, color="k", lw=1)
        req = next((q for q in ctx.req.requirements.values() if q.quantity == key), None)
        if req is not None and req.comparator in ("<=", ">="):
            ax.axvline(float(req.target) * sc, color=plotting.color(6), ls="--", lw=1.2, label="requirement")
        elif req is not None and req.comparator == "between":
            for t in req.target:
                ax.axvline(t * sc, color=plotting.color(6), ls="--", lw=1.2, label="requirement")
        elif req is not None and req.comparator == "abs_le":
            for t in (req.reference - req.target, req.reference + req.target):
                ax.axvline(t * sc, color=plotting.color(6), ls="--", lw=1.2, label="requirement")
        ax.set_xlabel(label)
        for h, lab in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(lab, h)
    # one legend for all panels, below them: a legend inside a panel covered the short bars
    order = sorted(legend, key=lambda k: ("+10%", "-10%").index(k) if k in ("+10%", "-10%") else 2 + (k == "requirement"))
    fig.legend([legend[k] for k in order], order, loc="outside lower center", ncol=len(order), fontsize=8)
    fig.suptitle("Sensitivity of the converged design (one input at a time)")
    plotting.save(fig, "sensitivity_tornado", S)
