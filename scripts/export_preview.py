#!/usr/bin/env python
"""Pack the pipeline results into a static web preview: outputs/preview/.

    index.html          MATLAB-style viewer (copied from kestrel/m8_verify/preview/index.html)
    data/summary.json   requirements, checks, key values, mass budget, scenarios
    data/mesh.json      CAD preview mesh (mm, x forward, y left, z up)
    data/mission.json   pick-and-place mission log from M6, resampled to 20 Hz
    img/*.png           module plots and the 2-D drawing sheets (outputs/drawings/*/preview.png)

Run after scripts/run_pipeline.py.  Open index.html through any static web server.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kestrel.core import paths  # noqa: E402
from kestrel.core.io import load_requirements  # noqa: E402
from kestrel.core.state import DesignState  # noqa: E402

KEYS = ["m_auw", "m_payload", "prop_id", "motor_id", "battery_id", "esc_id", "blower_id", "prop_D", "prop_pitch",
        "L_wheelbase", "rpm_hover", "rpm_max", "throttle_hover", "P_hover", "P_hover_gripper", "t_hover",
        "t_hover_gripper", "tw_ratio", "FM_bemt", "T_hover", "T_max", "V_min_power", "V_best_range", "theta_cruise",
        "P_cruise", "D_total_cruise", "CD_body", "body_frontal_area", "arm_option", "hub_params", "leg_params",
        "m_arm_blades", "m_arm_sockets", "payload_limit_structure", "payload_capacity", "arm_download", "r_arm_root", "L_arm", "delta_tip", "f1_arm", "f1_ratio", "f_rotor_max", "plate_t", "SF_min", "F_impact", "drop_ok",
        "gripper_type", "R_g", "r_0", "h_star", "F_peak", "F_required", "gripper_payload_capacity", "P_blower",
        "m_gripper", "gripper_compare", "a_z_max", "a_xy_max", "I_motor_peak", "wind_pos_error", "margins",
        "m_cad", "m_cad_structure", "freecad_ran", "requirements_passed", "design_closed", "polar_source", "battery_v_nom", "battery_capacity"]


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def _pedestals(st: DesignState, mis: dict | None, payload) -> list:
    """[x, y, radius, top] per pedestal: from M6, else from the payload start/end (radius = half the payload's)."""
    peds = (st.get("mission_summary") or {}).get("pedestals")
    if peds:
        return [list(map(float, p)) for p in peds]
    if not mis:
        return []
    r = 0.5 * payload.diameter / 2
    return [[mis["payload_x"][i], mis["payload_y"][i], r, mis["payload_z"][i] - payload.thickness] for i in (0, -1)]


def summary(st: DesignState) -> dict:
    req = load_requirements()
    vals = {}
    for k in KEYS:
        if k in st:
            e = st.values[k]
            vals[k] = {"value": e.value, "unit": e.unit, "source": e.source, "note": e.note}
    mat = st.get("requirements_matrix") or []
    for r in mat:
        r["text"] = req.requirements[r["id"]].text
    mass = [{k: p.get(k) for k in ("part", "category", "material", "count", "mass", "source")} for p in st.get("mass_table") or []]
    meta = {k: st.meta.get(k) for k in ("converged", "iterations", "runtime_s", "catalog", "report_pdf_engine")}
    meta["author"] = getattr(req, "author", "") or ""
    return _clean({
        "meta": meta,
        "arm": arm_summary(st),
        "history": st.history,
        "values": vals,
        "requirements": mat,
        "cross_checks": st.get("cross_checks") or [],
        "scenarios": st.get("scenario_results") or [],
        "mission": st.get("mission_summary") or {},
        "mass_table": mass,
        "fea": st.get("fea_report") or {},
        "cfd": st.get("cfd_report") or {},
        "cad": {k: v for k, v in (st.get("cad_files") or {}).items()} if isinstance(st.get("cad_files"), dict) else {},
        "sensitivity_rows": (st.get("sensitivity") or {}).get("rows", []),
        "electronics": electronics(st),
    })


ARM_FIELDS = ("key", "option", "material", "c_root", "c_tip", "taper", "tc", "t_wall", "L", "L_blade", "L_socket",
              "r_root", "m_blade", "m_socket", "m_pod", "download", "delta_tip", "f_vertical", "f_sideways",
              "SF_strength", "SF_buckling", "SF_case")


def arm_summary(st: DesignState) -> dict:
    """The sized blade arm without its station arrays (M4 'arm')."""
    arm = st.get("arm") or {}
    return {k: arm.get(k) for k in ARM_FIELDS if k in arm}


def electronics(st: DesignState) -> dict:
    """M9 checks, board masses and the KiCad build status (outputs/pcb/build_report.json)."""
    rep = paths.OUTPUTS / "pcb" / "build_report.json"
    kicad = {}
    if rep.exists():
        for k, r in json.loads(rep.read_text()).items():
            kicad[k] = {"board": r["board"], "side_mm": r["side_mm"], "nets": r["nets"], "parts": r.get("parts"),
                        "erc": {x: r["erc"][x] for x in ("errors", "warnings", "by_type")},
                        "drc": {x: r["drc"][x] for x in ("errors", "warnings", "unconnected", "by_type")}}
    mass = {k: {x: v[x] for x in ("side", "n_parts", "total", "laminate", "copper", "parts")}
            for k, v in (st.get("pcb_mass") or {}).items()}
    return {"checks": st.get("electronics_checks") or [], "boards": mass,
            "px4": st.get("px4_params") or {}, "kicad": kicad}


def mesh(src: Path) -> dict:
    """M7 preview mesh: flat vertex list [x0, y0, z0, x1, ...] in mm and flat triangle indices."""
    d = json.loads(src.read_text())
    for p in d["parts"]:
        v = np.asarray(p["vertices"], float).ravel()
        p["vertices"] = [round(float(c), 1) for c in v]
        p["faces"] = [int(i) for i in np.asarray(p["faces"]).ravel()]
    return d


def mission(src: Path, hz: float = 20.0) -> dict:
    df = pd.read_csv(src)
    t = df["timestamp_us"].to_numpy() / 1e6
    tt = np.arange(t[0], t[-1], 1.0 / hz)
    cols = ["x", "y", "z", "roll", "pitch", "yaw", "z_sp", "x_sp", "power_total", "gripper_on", "payload_attached",
            "payload_x", "payload_y", "payload_z", "motor_0", "motor_1", "motor_2", "motor_3", "on_ground"]
    out = {"t": [round(x, 3) for x in tt]}
    for c in cols:
        if c not in df:
            continue
        y = np.interp(tt, t, df[c].to_numpy(dtype=float))
        if c in ("gripper_on", "payload_attached", "on_ground"):
            y = np.round(y)
        out[c] = [round(float(v), 4) for v in y]
    return out


def drawings(img: Path) -> list:
    """Sheet previews of the delivered 2-D drawings (outputs/drawings/<part>/), captioned with the result
    of the requirement check measured on the delivered DXF (acceptance.json)."""
    figs = []
    root = paths.OUTPUTS / "drawings"
    for png in sorted(root.glob("*/preview.png")) if root.is_dir() else []:
        part = png.parent.name
        cap = part.replace("_", " ")
        acc = png.parent / "acceptance.json"
        if acc.exists():
            a = json.loads(acc.read_text())
            n = a.get("counts", {})
            cap += (f" ({a.get('status', '?')}: {n.get('pass', 0)} of {n.get('required', 0)} dimensions "
                    f"measured on the DXF)")
        name = f"drawings__{part}.png"
        shutil.copy(png, img / name)
        figs.append({"module": "drawings", "name": part, "caption": cap, "file": f"img/{name}"})
    return figs


def main() -> int:
    req = load_requirements()
    st = DesignState.load(paths.DESIGN_STATE)
    if not st.values:
        print("no design_state.json — run scripts/run_pipeline.py first")
        return 1
    out = paths.OUTPUTS / "preview"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "img").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "kestrel" / "m8_verify" / "preview" / "index.html", out / "index.html")
    s = summary(st)
    mesh_src = paths.CAD / "kestrel_b_preview.json"
    if mesh_src.exists():
        (out / "data" / "mesh.json").write_text(json.dumps(mesh(mesh_src), separators=(",", ":")))
    log = paths.LOGS / "m6_mission.csv"
    mis = mission(log) if log.exists() else None
    if mis:
        (out / "data" / "mission.json").write_text(json.dumps(mis, separators=(",", ":")))
    figs = []
    for mod in sorted(p for p in paths.PLOTS.iterdir() if p.is_dir()):
        for png in sorted(mod.glob("*.png")):
            name = f"{mod.name}__{png.stem}.png"
            shutil.copy(png, out / "img" / name)
            figs.append({"module": mod.name, "name": png.stem, "file": f"img/{name}"})
    figs += drawings(out / "img")
    s["figures"] = figs
    pl = req.design_inputs.payload
    s["payload"] = {"diameter": pl.diameter, "thickness": pl.thickness, "mass": pl.mass,
                    "z_ref": "top face (M6 payload_z)"}
    s["pedestals"] = _pedestals(st, mis, pl)
    (out / "data" / "summary.json").write_text(json.dumps(s, separators=(",", ":"), allow_nan=False))
    print(f"preview -> {out}  ({len(figs)} figures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
