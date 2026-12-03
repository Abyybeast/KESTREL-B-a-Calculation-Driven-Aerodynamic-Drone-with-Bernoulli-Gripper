#!/usr/bin/env python
"""KESTREL-B design pipeline (PLAN §3).

    M1 mass -> M2 propulsion -> M3 aero, M4 structure, M5 gripper -> M6 dynamics -> M7 CAD -> M1 mass
    repeat until |delta AUW| / AUW < convergence_tol (1 %) or max_iterations, then M8 verification + report.

Feedback paths: M3 canopy -> M2 wheelbase; M5 blower power -> M2 endurance; M6 a_z,max / a_xy,max -> M5;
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
    a = ap.parse_args(argv)

    paths.ensure_dirs()
    kw = {"plots": not a.no_plots, "fast": a.fast, "run_external": not a.no_external, "run_cfd": a.cfd, "verbose": not a.quiet}
    if a.catalog:
        kw["catalog_dir"] = a.catalog
    ctx = Context.default(**kw)
    di = ctx.di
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
        m_new = float(state["m_auw"])
        dm = (m_new - m_prev) / m_prev
        state.history.append({"iteration": it, "m_auw": m_new, "dm_rel": dm, "prop_id": state.get("prop_id"),
                              "motor_id": state.get("motor_id"), "battery_id": state.get("battery_id"),
                              "L_wheelbase": state.get("L_wheelbase"), "t_hover": state.get("t_hover"),
                              "gripper_type": state.get("gripper_type"), "P_blower": state.get("P_blower")})
        ctx.log(f"  -> m_auw {m_prev:.4f} -> {m_new:.4f} kg ({dm:+.2%})")
        state.save(paths.DESIGN_STATE)
        m_prev = m_new
        if it >= 2 and abs(dm) < di.convergence_tol:
            converged = True
            break
    state.meta["converged"] = converged if last >= ORDER.index("m3") else None
    state.meta["iterations"] = state.iteration
    state.meta["timing"] = timing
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
