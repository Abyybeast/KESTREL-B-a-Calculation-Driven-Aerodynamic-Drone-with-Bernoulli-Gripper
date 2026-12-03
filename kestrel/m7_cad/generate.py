"""M7 — parametric CAD from design_state.json (PLAN §10).

Two CAD paths built from one parameter set (:mod:`kestrel.m7_cad.params`):

1. ``kestrel_b.FCMacro`` rendered from the Jinja2 template; it builds the FreeCAD
   model (Params spreadsheet + expression-bound parts), exports STEP/STL and
   writes mass properties.  Run headless with ``freecadcmd`` when installed.
2. A pure-numpy mesh model (:mod:`kestrel.m7_cad.geometry`) that always runs:
   STL export, volume/mass/CG per part, web preview, three-view plot.

The masses of the CAD solids are written back as ``cad_parts`` so M1 can close
the mass loop with real geometry.  Never edit the generated macro by hand.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from kestrel.core import paths

from . import geometry as G
from . import mesh as M
from .params import DERIVED_RATIOS, arm_angles, cad_params, canopy_factor, canopy_stations

SOURCE = "m7_cad"
TEMPLATE_DIR = Path(__file__).parent / "templates"
NACA_COEFFS = [0.2969, -0.1260, -0.3516, 0.2843, -0.1036, 5.0]  # NACA 4-digit, closed TE

# M1 part groups (cad key -> CAD parts).  M1 reads cad_parts[<group>]["mass"]; M8 compares each group with the
# sizing-module estimate (m_<group>).
GROUPS = {
    "canopy": ["canopy"],
    "canopy_ribs": ["canopy_rib"],
    "arm_trusses": ["truss_members", "truss_nodes"],
    "hub_webs": ["hub_web"],
    "plates": ["base_plate", "top_plate"],
    "motor_pods": ["motor_pod"],
    "leg_fins": ["leg_fin"],
    "gripper_structure": ["gripper_fairing", "gripper_disc"],
}

# parameter aliases each FreeCAD part needs
_ARM = ["n_rotors", "arm_psi0"]
_CANOPY = ["canopy_L", "canopy_W", "canopy_H", "canopy_xmax", "canopy_t", "canopy_zc", "canopy_xc", "canopy_inc"]
_PLATE = _ARM + ["plate_half_side", "plate_r_clip", "plate_t"]
_POD = _ARM + ["r_motor", "r_root", "truss_L", "b_tip", "pod_r", "pod_t", "pod_z0", "saddle_len", "saddle_w", "naca_xc"]
NEEDS_BASE = {
    "canopy": _CANOPY,
    "canopy_rib": _CANOPY + ["rib_n", "rib_t", "rib_depth"],
    "truss_members": _ARM + ["r_root", "naca_xc"],
    "truss_nodes": _ARM + ["r_root"],
    "hub_web": _ARM + ["hub_side", "t_web", "z_web_lo", "z_web_hi"],
    "base_plate": _PLATE + ["z_base_plate"],
    "top_plate": _PLATE + ["z_top_plate"],
    "motor_pod": _POD,
    "leg_fin": ["leg_chord", "leg_tc", "notch_depth", "leg_z_bottom", "leg_h", "notch_z_frac", "notch_h", "naca_xc", "notch_min"]
    + [f"leg{i}_{c}" for i in range(4) for c in "xy"],
    "gripper_fairing": ["z_face", "disc_t", "blower_d", "canopy_t", "R_g", "gfair_h"],
    "gripper_disc": ["R_g", "disc_t", "z_face", "r_0", "pad_count", "pad_size", "h_star"],
    "motor": _ARM + ["pod_z0", "pod_t", "motor_d", "motor_h", "r_motor"],
    "prop_disk": _ARM + ["prop_D", "prop_t", "r_motor", "z_rotor"],
    "battery": ["bat_L", "bat_W", "bat_H", "bat_x", "bat_y", "bat_z"],
    "fc": ["fc_L", "fc_W", "fc_H", "bat_z", "bat_H"],
    "blower": ["z_face", "disc_t", "gfair_h", "blower_l", "blower_d"],
    "payload": ["payload_d", "payload_t", "z_face", "h_star"],
}
# optional aliases: appended to a part when present (plate holes need the M9 stack pattern)
_STACK = ["stack_pattern", "stack_hole_d", "pcb_yaw"]
OPTIONAL_NEEDS = {"base_plate": _STACK, "top_plate": _STACK}
# KiCad board models stacked between the plates, bottom first (scripts/build_pcb.py writes them)
PCB_BOARDS = ["pdb", "fc"]
STRUCTURAL = ["canopy", "canopy_rib", "truss_members", "truss_nodes", "hub_web", "base_plate", "top_plate",
              "motor_pod", "leg_fin", "gripper_fairing", "gripper_disc"]
EXTERIOR = ["canopy", "truss_members", "truss_nodes", "motor_pod", "leg_fin", "gripper_fairing", "gripper_disc",
            "motor"]
# part kinds whose FreeCAD solids are fused and cut where the mesh path only sums closed shells:
# socket node = sphere U sleeves - bores; pod = floor U saddles - node seats (see freecad_vs_mesh)
BOOLEAN_PARTS = ["truss_nodes", "motor_pod"]
MACRO_STATIONS = 21


# ---------------------------------------------------------------------------
# macro
# ---------------------------------------------------------------------------

def macro_params(p: dict, n_stations: int = MACRO_STATIONS) -> tuple[list[dict], list[list[str]]]:
    """Params rows for the spreadsheet (mm at the CAD boundary) and canopy station aliases."""
    rows = []
    for k, v in p.items():
        if v.unit == "m":
            rows.append({"alias": k, "value": round(v.value * 1e3, 6), "unit": "mm", "desc": v.desc})
        else:
            rows.append({"alias": k, "value": round(v.value, 9), "unit": v.unit, "desc": v.desc})
    xi = canopy_stations(n_stations, p["canopy_xmax"].value, p["canopy_tip_xi"].value)
    f = canopy_factor(xi, p["canopy_xmax"].value, p["canopy_nnose"].value, p["canopy_ntail"].value)
    stations = []
    for i, (a, b) in enumerate(zip(xi, f)):
        ka, kb = f"cs_xi_{i:02d}", f"cs_f_{i:02d}"
        rows.append({"alias": ka, "value": round(float(a), 9), "unit": "-", "desc": f"canopy station {i}: s/L"})
        rows.append({"alias": kb, "value": round(float(b), 9), "unit": "-", "desc": f"canopy station {i}: section factor"})
        stations.append([ka, kb])
    return rows, stations


def rib_aliases(p: dict) -> list[list[str]]:
    """[xi alias, section-factor alias] of every canopy rib, nose first."""
    return [[f"rib_xi_{k:02d}", f"rib_f_{k:02d}"] for k in range(G.rib_count(p))]


def truss_macro_data(T: dict) -> dict:
    """The truss of params.truss_cad in mm (CAD boundary) for the macro's TRUSS block."""
    mm = 1e3

    def scale(rows, keys):
        return [{k: (v * mm if k in keys else v) for k, v in r.items()} for r in rows]

    return {
        "joint": T["joint"],
        "nodes": (np.asarray(T["nodes"]) * mm).round(6).tolist(),
        "members": T["members"],
        "kind": T["kind"],
        "deep": [d * mm for d in T["deep"]],
        "thin": [d * mm for d in T["thin"]],
        "axis": T["axis"],
        "deep_dir": T["deep_dir"],
        "length": [d * mm for d in T["length"]],
        "trim": (np.asarray(T["trim"]) * mm).tolist(),
        "node_R": [r * mm for r in T["node_R"]],
        "sleeves": scale(T["sleeves"], {"r_in", "r_out", "s0", "s1"}),
        "cheeks": scale(T["cheeks"], {"l_ov", "w", "thin", "t"}),
        "tip_top": T["tip_top"],
    }


def render_macro(p: dict, ctx, out_dir: Path, iteration: int = 0) -> str:
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), undefined=StrictUndefined, keep_trailing_newline=True)
    tpl = env.get_template("kestrel_b.FCMacro.j2")
    rows, stations = macro_params(p)
    st_aliases = [a for pair in stations for a in pair]
    ribs = rib_aliases(p)
    needs = {}
    for part, aliases in NEEDS_BASE.items():
        if any(a not in p for a in aliases):
            continue  # optional part (e.g. fc without fc_dims, no ribs)
        if part == "truss_nodes" and not p.truss["node_material"]:
            continue  # integral joints: no node solids
        extra = st_aliases if part == "canopy" else [a for pair in ribs for a in pair] if part == "canopy_rib" else []
        opt = [a for a in OPTIONAL_NEEDS.get(part, []) if a in p]
        needs[part] = aliases + extra + opt
    mat = G.part_materials(p)
    printed = [k for k in STRUCTURAL if k in mat and ctx.mats.materials[ctx.mats.assignments[mat[k]]].kind == "printed"]
    return tpl.render(
        iteration=iteration,
        out_dir=str(out_dir),
        params=rows,
        needs=needs,
        canopy_stations=stations,
        rib_stations=ribs,
        truss=truss_macro_data(p.truss),
        naca_coeffs=NACA_COEFFS,
        res={"naca": 40, "revolve": 24, "stl_lin_mm": 0.05, "stl_ang_rad": 0.2, "preview_mm": 0.5},
        structural=STRUCTURAL,
        printed=printed,
        exterior=EXTERIOR,
        pcb_steps=[[b, str(paths.OUTPUTS / "pcb" / b / f"kestrel_{b}.step")] for b in PCB_BOARDS],
    )


def find_freecadcmd() -> str | None:
    for cand in (os.environ.get("KESTREL_FREECADCMD"), "freecadcmd", "FreeCADCmd", "freecad-cmd"):
        if cand and shutil.which(cand):
            return shutil.which(cand)
    return None


def run_freecad(macro: Path, timeout: float = 600.0) -> dict:
    exe = find_freecadcmd()
    if not exe:
        return {"ran": False, "reason": "freecadcmd not found (set KESTREL_FREECADCMD or install FreeCAD)"}
    t0 = time.time()
    try:
        proc = subprocess.run([exe, str(macro)], capture_output=True, text=True, timeout=timeout, cwd=str(macro.parent))
    except subprocess.TimeoutExpired:
        return {"ran": False, "reason": f"freecadcmd timed out after {timeout:.0f} s"}
    log = macro.parent / "freecad_build.log"
    log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    mp = macro.parent / "kestrel_b_massprops_freecad.json"
    if not mp.exists():
        return {"ran": False, "reason": f"macro produced no mass properties (exit {proc.returncode}); see {log}"}
    data = json.loads(mp.read_text())
    data.update({"ran": True, "seconds": round(time.time() - t0, 1), "exit_code": proc.returncode})
    return data


# ---------------------------------------------------------------------------
# outputs of the mesh path
# ---------------------------------------------------------------------------

def write_stls(parts: dict, out: Path, printed: list[str]) -> dict:
    stl_dir = out / "stl"
    stl_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, part in parts.items():
        if name in printed or part.structural:
            files[name] = str(part.unit_mesh.write_stl(stl_dir / f"{name}.stl", name=name))
    ext = M.Mesh.merge([parts[k].mesh for k in EXTERIOR if k in parts])
    files["combined"] = str(ext.write_stl(out / "kestrel_b_combined.stl", name="kestrel_b_exterior"))
    return files


def write_preview(parts: dict, path: Path, mats, assignments) -> Path:
    data = {"units": "mm", "frame": "x forward, y left, z up", "parts": []}
    for name, part in parts.items():
        v = np.round(part.mesh.vertices * 1e3, 1)
        entry = {"name": name, "color": part.color, "structural": part.structural, "count": part.count,
                 "material": (mats.materials[assignments[part.material]].name if part.material else "reference body"),
                 "vertices": v.reshape(-1).tolist(), "faces": part.mesh.faces.reshape(-1).tolist()}
        data["parts"].append(entry)
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def add_board_meshes(preview: Path, board_mesh: Path) -> None:
    """Append the FreeCAD-tessellated KiCad boards and stack spacers to the preview mesh."""
    if not board_mesh.exists():
        return
    data = json.loads(preview.read_text())
    names = {e["name"] for e in data["parts"]}
    for e in json.loads(board_mesh.read_text())["parts"]:
        if e["name"] in names:
            continue
        data["parts"].append({"name": e["name"], "color": G.COLORS.get(e["name"], "#808080"), "structural": False,
                              "count": 1, "material": "KiCad 3D model (scripts/build_pcb.py), placed by FreeCAD",
                              "vertices": e["vertices"], "faces": e["faces"]})
    preview.write_text(json.dumps(data, separators=(",", ":")))


def plot_three_view(parts: dict, state, n_rotors: int = 4) -> Path | None:
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb

    from kestrel.core import plotting as P

    import matplotlib.pyplot as plt

    P.matlab_style()
    fig = plt.figure(figsize=(12.0, 6.4), constrained_layout=True)
    mos = fig.subplot_mosaic([["top", "side"], ["top", "front"]], width_ratios=[1.0, 1.25])
    axes = [mos["top"], mos["side"], mos["front"]]
    views = [("Top view (x-y)", 0, 1, 2, +1), ("Side view (x-z), looking from -y", 0, 2, 1, -1),
             ("Front view (y-z), looking from +x", 1, 2, 0, +1)]
    shown = {k: v for k, v in parts.items() if (v.exterior or k == "payload") and k != "prop_disk"}
    light = np.array([0.3, -0.4, 0.85])
    light /= np.linalg.norm(light)
    for ax, (title, i, j, k, sgn) in zip(axes, views):
        polys, cols, depth = [], [], []
        for part in shown.values():
            v = part.mesh.vertices[part.mesh.faces] * 1e3
            n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            nn = np.linalg.norm(n, axis=1)
            ok = nn > 0
            n = n[ok] / nn[ok, None]
            v = v[ok]
            facing = (n[:, k] * sgn) > 0
            v, n = v[facing], n[facing]
            shade = 0.45 + 0.55 * np.clip(np.abs(n @ light), 0, 1)
            base = np.array(to_rgb(part.color))
            polys.extend(v[:, :, [i, j]])
            cols.extend(np.clip(base[None, :] * shade[:, None], 0, 1))
            depth.extend(sgn * v[:, :, k].mean(axis=1))
        order = np.argsort(depth)
        pc = PolyCollection([polys[q] for q in order], facecolors=[cols[q] for q in order], edgecolors="none")
        ax.add_collection(pc)
        allv = np.vstack([p.mesh.vertices for p in parts.values() if p.name != "prop_disk"]) * 1e3
        ax.set_xlim(allv[:, i].min() - 10, allv[:, i].max() + 10)
        ax.set_ylim(allv[:, j].min() - 10, allv[:, j].max() + 10)
        if title.startswith("Top"):  # prop disks as dashed circles
            D = float(state.get("prop_D", 0.0)) * 1e3
            r = float(state.get("L_wheelbase", 0.0)) / 2.0 * 1e3
            t = np.linspace(0, 2 * np.pi, 120)
            for psi in arm_angles(n_rotors):
                c = np.array([r * np.cos(psi), r * np.sin(psi)])
                ax.plot(c[0] + D / 2 * np.cos(t), c[1] + D / 2 * np.sin(t), "--", color=P.color(0), lw=0.8)
        ax.set_aspect("equal", adjustable="box")
        lab = "xyz"
        ax.set_xlabel(f"{lab[i]} [mm]")
        ax.set_ylabel(f"{lab[j]} [mm]")
        ax.set_title(title)
    fig.suptitle(f"KESTREL-B assembly — iteration {state.iteration} (computed geometry)", fontweight="bold")
    return P.save(fig, "assembly_three_view", "m7_cad")


# ---------------------------------------------------------------------------
# mass bookkeeping
# ---------------------------------------------------------------------------

def group_masses(detail: dict) -> dict:
    out = {}
    for g, members in GROUPS.items():
        mem = [detail[m] for m in members if m in detail]
        if not mem:
            continue
        mass = sum(d["mass"] for d in mem)
        vol = sum(d["volume"] for d in mem)
        cg = (sum(np.asarray(d["cg"]) * d["mass"] for d in mem) / mass).tolist() if mass > 0 else [0, 0, 0]
        out[g] = {"mass": mass, "volume": vol, "cg": cg, "count": sum(d["count"] for d in mem),
                  "members": [m for m in members if m in detail],
                  "material": ",".join(sorted({d["material"] for d in mem})),
                  "source": mem[0].get("source", "mesh")}
    return out


def bought_mass(state, cad_struct: float, cad_gripper_struct: float) -> tuple[float, str]:
    """Mass of everything the CAD does not model as a solid, from M1's mass table."""
    table = state.get("mass_table") or []
    if not table:
        m = 4 * float(state.get("motor_mass", 0.0) or 0.0)
        return m, "mass_table missing: only motors counted"
    total = 0.0
    for row in table:
        cat = str(row.get("category", ""))
        if cat in ("structure", "margin", "payload"):
            continue
        if cat == "gripper":
            blower = state.get("blower_mass")
            total += float(blower) if blower is not None else max(float(row["mass"]) - cad_gripper_struct, 0.0)
            continue
        total += float(row["mass"])
    return total, "mass_table rows outside structure/margin/payload (gripper: blower only)"


# ---------------------------------------------------------------------------
# module entry point
# ---------------------------------------------------------------------------

def run(state, ctx) -> dict:
    t0 = time.time()
    out = paths.CAD
    out.mkdir(parents=True, exist_ok=True)
    p = cad_params(state, ctx)
    parts = G.build_assembly(p, G.Resolution.preview() if ctx.fast else G.Resolution())
    assign = ctx.mats.assignments
    detail = G.mass_properties(parts, ctx.mats, assign)
    notes = [f"{k}: {n}" for k, pt in parts.items() for n in pt.notes]
    printed = [k for k in STRUCTURAL if k in parts and ctx.mats.materials[assign[parts[k].material]].kind == "printed"]
    files = write_stls(parts, out, printed)
    files["preview"] = str(write_preview(G.build_assembly(p, G.Resolution.preview()), out / "kestrel_b_preview.json",
                                         ctx.mats, assign))
    macro_txt = render_macro(p, ctx, out, iteration=state.iteration)
    macro = out / "kestrel_b.FCMacro"
    macro.write_text(macro_txt)
    files["macro"] = str(macro)
    (out / "cad_params.json").write_text(json.dumps(
        {k: {"value": v.value, "unit": v.unit, "desc": v.desc} for k, v in p.items()}, indent=1))
    files["params"] = str(out / "cad_params.json")

    fc = {"ran": False, "reason": "external tools disabled (ctx.run_external=False)"}
    if ctx.run_external:
        fc = run_freecad(macro)
    freecad_ran = bool(fc.get("ran"))
    if freecad_ran:
        files["step"] = str(out / "kestrel_b_assembly.step")
        files["fcstd"] = str(out / "kestrel_b.FCStd")
        files["combined_freecad"] = str(out / "kestrel_b_combined_freecad.stl")
        for k, d in fc.get("parts", {}).items():
            if k in detail and d.get("volume_mm3", 0) > 0:
                mat = ctx.mats.materials[detail[k]["material"]]
                v = d["volume_mm3"] * 1e-9
                detail[k]["volume_mesh"] = detail[k]["volume"]
                detail[k]["volume"] = v
                detail[k]["mass"] = mat.rho * v * mat.infill_factor
                detail[k]["mass_each"] = detail[k]["mass"] / max(detail[k]["count"], 1)
                detail[k]["cg"] = [c * 1e-3 for c in d["cg_mm"]]
                detail[k]["source"] = "freecad"
                detail[k]["freecad_vs_mesh"] = v / detail[k]["volume_mesh"] - 1.0
        notes.extend(f"freecad: {e}" for e in fc.get("errors", []))
        stack = fc.get("pcb") or {}
        if stack.get("placed"):
            files["pcb_steps"] = {b["name"]: b["step"] for b in stack["boards"]}
            add_board_meshes(Path(files["preview"]), out / "kestrel_b_pcb_mesh.json")
            state.set("pcb_stack", stack, "mm", SOURCE,
                      note="KiCad boards stacked between the plates in the FreeCAD assembly (heights from the STEP models)")
        else:
            notes.append(f"boards not in the assembly: {stack.get('reason', 'n/a')}")
    else:
        notes.append(f"FreeCAD not run: {fc.get('reason')}")

    groups = group_masses(detail)
    m_struct = sum(d["mass"] for d in detail.values())
    m_grip = groups.get("gripper_structure", {}).get("mass", 0.0)
    m_bought, bought_note = bought_mass(state, m_struct, m_grip)
    k = ctx.di.k_margin
    m_cad = (1.0 + k) * (m_struct + m_bought)

    if ctx.plots:
        try:
            files["three_view"] = str(plot_three_view(parts, state, ctx.di.n_rotors))
        except Exception as exc:  # noqa: BLE001 - a plot must never stop the pipeline
            notes.append(f"three-view plot failed: {exc}")
        try:
            from .render import render_views

            for k, v in render_views(Path(files["preview"]), f"iteration {state.iteration}").items():
                files[k] = str(v)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"shaded views failed: {exc}")

    state.set("cad_parts", groups, "kg, m^3, m", SOURCE, note="M1 cad keys; members in cad_parts_detail")
    state.set("cad_parts_detail", detail, "kg, m^3, m", SOURCE)
    state.set("m_cad_structure", m_struct, "kg", SOURCE)
    state.set("m_cad", m_cad, "kg", SOURCE, note=f"(1+k_margin)(CAD structure + bought); bought: {bought_note}")
    state.set("cad_files", files, "-", SOURCE)
    state.set("freecad_ran", freecad_ran, "-", SOURCE, note=fc.get("reason", ""))
    state.set("cad_notes", notes, "-", SOURCE)
    m_auw = state.get("m_auw")
    summary = {
        "m_cad_structure": m_struct,
        "m_bought": m_bought,
        "m_cad": m_cad,
        "m_auw_M1": m_auw,
        "cad_vs_m1": (m_cad / m_auw - 1.0) if m_auw else None,
        "freecad_ran": freecad_ran,
        "freecad_errors": fc.get("errors", []) if freecad_ran else fc.get("reason"),
        "watertight": all(d.get("watertight", True) for d in detail.values()),
        "seconds": round(time.time() - t0, 2),
    }
    ctx.log(f"[M7] CAD structure {m_struct*1e3:.0f} g + bought {m_bought*1e3:.0f} g -> m_cad {m_cad:.3f} kg"
            f" | FreeCAD {'ran' if freecad_ran else 'skipped'} | {summary['seconds']} s")
    return summary


def template_numeric_literals(text: str) -> list[str]:
    """Numeric literals in the template outside the allowed set (test helper)."""
    # pure numbers, not dimensions: indices, halves, full turn / right angle in degrees,
    # polynomial powers of the NACA thickness law, version-tuple slice
    allowed = {"0", "1", "2", "3", "4", "0.0", "1.0", "2.0", "0.5", "360", "360.0", "90"}
    code = re.sub(r"#.*", "", text)
    code = re.sub(r"\"[^\"]*\"|'[^']*'", "", code)
    lits = re.findall(r"(?<![\w.%])(\d+\.\d+|\d+)(?![\w.])", code)
    return [x for x in lits if x not in allowed]


__all__ = ["run", "render_macro", "run_freecad", "find_freecadcmd", "DERIVED_RATIOS"]
