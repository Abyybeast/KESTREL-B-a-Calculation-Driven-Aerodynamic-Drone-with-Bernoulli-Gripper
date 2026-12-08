#!/usr/bin/env python
"""KESTREL-B design pipeline (PLAN §3).

    M1 mass -> M2 propulsion -> M3 aero, M4 structure, M5 gripper -> M6 dynamics -> M7 CAD -> M1 mass
    repeat until |delta AUW| / AUW < convergence_tol (1 %) and M4 keeps the blade arm of the previous pass
    (or max_iterations), then M9 electronics
    (board values, outlines, checks; KiCad files via scripts/build_pcb.py) and M8 verification + report.

Feedback paths: M4 blade arm and hub box -> M1 layout, M3 download and drag; M5 blower power -> M2 endurance; M6 a_z,max / a_xy,max -> M5;
M6 peak motor current -> M2 ESC; M7 CAD masses -> M1.

Examples
    python scripts/run_pipeline.py                  # full run, all modules
    python scripts/run_pipeline.py --until m3       # stop after M3 (single pass)
    python scripts/run_pipeline.py --fast --no-external
    python scripts/run_pipeline.py --cfd            # also run the OpenFOAM cases (slow)
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kestrel.core import paths  # noqa: E402
from kestrel.core.context import Context  # noqa: E402
from kestrel.core.state import DesignState  # noqa: E402

MODULES = {
    "m1": "kestrel.m1_mass",
    "m2": "kestrel.m2_propulsion",
    "m3": "kestrel.m3_aero",
    "m4": "kestrel.m4_structure",
    "m5": "kestrel.m5_gripper",
    "m6": "kestrel.m6_dynamics",
    "m7": "kestrel.m7_cad",
    "m9": "kestrel.m9_electronics",
    "m8": "kestrel.m8_verify",
}
ORDER = list(MODULES)


def _short(r) -> str:
    if not isinstance(r, dict):
        return str(r)[:160]
    parts = []
    for k, v in r.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        elif isinstance(v, (int, str, bool)) or v is None:
            parts.append(f"{k}={v}")
    return ", ".join(parts)[:240]


def run_module(key: str, state: DesignState, ctx: Context, log: list) -> dict:
    mod = importlib.import_module(MODULES[key])
    t0 = time.time()
    r = mod.run(state, ctx)
    dt = time.time() - t0
    log.append({"iteration": state.iteration, "module": key, "seconds": dt})
    ctx.log(f"  {key} ({dt:5.1f} s): {_short(r)}")
    return r


def run_cfd(state: DesignState, ctx: Context) -> dict:
    """Run CFD cases 1 (body drag at cruise) and 2 (arm section in the slipstream) on the final design.

    Writes ``cfd_report`` with the case-1 drag next to the M3 build-up (rotors excluded on both
    sides) and the case-2 drag area per length of the blade section in the slipstream next to
    the M3 cross-flow model (and the arm download scaled by the same ratio).
    """
    from kestrel.m3_aero import cfd

    rep: dict = {"ran": False, "V": ctx.di.cruise_speed}
    ok, why = cfd.openfoam_available()
    if not ok:
        rep["reason"] = f"OpenFOAM not available: {why}"
        state.set("cfd_report", rep, "-", "m3_aero")
        return rep
    br = dict(state.get("drag_breakdown_cruise") or {})
    br.pop("rotor_H", None)
    res, dirs = {}, {}
    for case in (1, 2):
        dirs[case] = cfd.write_case(state, ctx, case=case, level="coarse")
        res[case] = cfd.run_case(dirs[case], ctx)
    r1, r2 = res[1], res[2]
    rep.update({"ran": bool(r1.get("ran")), "case1": r1, "case2": r2, "level": "coarse",
                "D_model": sum(br.values()) if br else None,
                "D_cfd": float(-r1["force"][0]) if r1.get("ran") else None,
                "reason": r1.get("reason", "")})
    if r2.get("ran") and r2.get("cdl_cfd") is not None:
        info2 = json.loads((Path(dirs[2]) / "case.json").read_text())
        rep.update({"case2_member": info2.get("member"), "cdl_cfd": float(r2["cdl_cfd"]),
                    "cdl_model": float(info2["cdl_model"]), "member_download_cfd": float(r2["force_member"]),
                    "member_download_model": float(info2["D_member_model"]),
                    "arm_download_cfd": float(r2["force_arm"]), "arm_download_model": float(info2["D_arm_model"])})
    state.set("cfd_report", rep, "-", "m3_aero", "OpenFOAM simpleFoam k-omega SST, rotors not modelled in case 1")
    return {k: rep.get(k) for k in ("ran", "D_cfd", "D_model", "cdl_cfd", "cdl_model", "arm_download_cfd",
                                    "arm_download_model", "reason")}


def _frame_signature(state: DesignState) -> tuple | None:
    """What M4 chose: blade option, grid point, wall and plate (None before M4 has run)."""
    arm = state.get("arm")
    if not arm:
        return None
    return (arm["key"], round(arm["c_root"], 6), round(arm["taper"], 4), round(arm["tc"], 4),
            round(arm["t_wall"], 6), round(float(state.get("plate_t") or 0.0), 6))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", choices=ORDER, default="m8", help="last module to run")
    ap.add_argument("--max-iter", type=int, default=None, help="override max_iterations from requirements.yaml")
    ap.add_argument("--fast", action="store_true", help="coarser grids and shorter simulations")
    ap.add_argument("--cfd", action="store_true", help="run the OpenFOAM cases (case files are always written)")
    ap.add_argument("--no-external", action="store_true", help="do not call CalculiX / OpenFOAM / FreeCAD")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--catalog", type=Path, default=None, help="catalog directory (default config/catalog)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--verify-only", action="store_true",
                    help="re-run M9 (electronics) and M8 on the saved outputs/design_state.json (frame not changed)")
    a = ap.parse_args(argv)

    paths.ensure_dirs()
    kw = {"plots": not a.no_plots, "fast": a.fast, "run_external": not a.no_external, "run_cfd": a.cfd, "verbose": not a.quiet}
    if a.catalog:
        kw["catalog_dir"] = a.catalog
    ctx = Context.default(**kw)
    di = ctx.di
    if a.verify_only:
        state = DesignState.load(paths.DESIGN_STATE)
        if not state.values:
            ctx.log("no design_state.json: run the pipeline first")
            return 1
        timing = list(state.meta.get("timing", []))
        run_module("m9", state, ctx, timing)
        run_module("m8", state, ctx, timing)
        state.meta["timing"] = timing
        state.save(paths.DESIGN_STATE)
        return 0
    last = ORDER.index(a.until)
    loop_mods = [k for k in ("m2", "m3", "m4", "m5", "m6", "m7") if ORDER.index(k) <= last]
    max_iter = a.max_iter or di.max_iterations
    if last < ORDER.index("m3"):
        max_iter = 1  # nothing to iterate on

    state = DesignState()
    state.meta.update({"catalog": str(ctx.catalog_dir), "fast": a.fast, "cfd": a.cfd, "until": a.until})
    timing: list = []
    t_start = time.time()
    m_prev = di.seed_auw
    sig_prev = None
    converged = False
    ctx.log(f"KESTREL-B pipeline: modules m1..{a.until}, up to {max_iter} iteration(s), tol {di.convergence_tol:.1%}")
    for it in range(1, max_iter + 1):
        state.iteration = it
        ctx.log(f"\n=== iteration {it} ===")
        run_module("m1", state, ctx, timing)
        if last == 0:
            break
        for k in loop_mods:
            run_module(k, state, ctx, timing)
        run_module("m1", state, ctx, timing)  # close the loop with the new part masses
        # the geometry has settled when M4 kept the blade arm (option, grid point, wall) and plate of the last pass
        sig = _frame_signature(state)
        wb_settled = sig is None or sig == sig_prev
        sig_prev = sig
        m_new = float(state["m_auw"])
        dm = (m_new - m_prev) / m_prev
        state.history.append({"iteration": it, "m_auw": m_new, "dm_rel": dm, "prop_id": state.get("prop_id"),
                              "motor_id": state.get("motor_id"), "battery_id": state.get("battery_id"),
                              "L_wheelbase": state.get("L_wheelbase"), "t_hover": state.get("t_hover"),
                              "gripper_type": state.get("gripper_type"), "P_blower": state.get("P_blower"),
                              "frame_settled": wb_settled, "frame": sig})
        ctx.log(f"  -> m_auw {m_prev:.4f} -> {m_new:.4f} kg ({dm:+.2%})"
                + ("" if wb_settled else f"; blade arm changed to {sig}"))
        state.save(paths.DESIGN_STATE)
        m_prev = m_new
        if it >= 2 and abs(dm) < di.convergence_tol and wb_settled:
            converged = True
            break
    state.meta["converged"] = converged if last >= ORDER.index("m3") else None
    state.meta["iterations"] = state.iteration
    state.meta["timing"] = timing
    if a.cfd and ctx.run_external and last >= ORDER.index("m7"):
        ctx.log("\n=== CFD (OpenFOAM) ===")
        t0 = time.time()
        rep = run_cfd(state, ctx)
        timing.append({"iteration": state.iteration, "module": "cfd", "seconds": time.time() - t0})
        ctx.log(f"  cfd ({time.time() - t0:5.0f} s): {_short(rep)}")
    if last >= ORDER.index("m9"):
        ctx.log("\n=== electronics ===")
        run_module("m9", state, ctx, timing)
    if last >= ORDER.index("m8"):
        ctx.log("\n=== verification ===")
        run_module("m8", state, ctx, timing)
    state.meta["runtime_s"] = time.time() - t_start
    out = state.save(paths.DESIGN_STATE)
    ctx.log(f"\ndesign_state -> {out}  ({time.time() - t_start:.0f} s total)")
    if last >= ORDER.index("m3") and not converged:
        ctx.log(f"WARNING: AUW loop did not converge in {max_iter} iterations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
