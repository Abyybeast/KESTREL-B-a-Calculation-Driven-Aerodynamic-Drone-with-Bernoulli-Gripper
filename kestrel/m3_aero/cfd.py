"""OpenFOAM driver for M3 (PLAN 3e): case writer, runner and result parser.

Three cases, each at three mesh levels (coarse / medium / fine):

1. **canopy_arms_cruise** - the wetted vehicle (canopy, truss arms, motor
   pods, motors, legs, gripper; rotors excluded) at the cruise speed and the
   cruise pitch ``theta_cruise`` (nose down), steady simpleFoam with k-omega SST.
   Gives C_D on the canopy frontal area, CdA and the force on every part group.
2. **arm_in_downwash** - a 2-D slab of the truss member that carries the largest
   download (m3_aero.truss_aero.download), its real section (rod circle, strip
   rectangle or NACA 00xx) turned as in the cross-flow model (deep direction along
   the stream), in a uniform jet at the member's effective normal speed
   V_n = sqrt(mean V_n(s)^2) over its wetted length.  Gives the drag area per metre
   c_dl = F' / (1/2 rho V_n^2) to compare with truss_aero.section_cdl, the member's
   download (F' x wetted length x sin phi) and the arm download scaled by the same ratio.
3. **hover_actuator_disks** - hover with the rotors as momentum disks
   (written only; run on request with ``force=True``).

Geometry comes from the M7 generator (``kestrel.m7_cad.geometry.cfd_solids``),
so the CFD always sees the current design.  Everything is written from
``cfd/templates/`` - never edit a case by hand.  Numbers are only returned
when OpenFOAM actually ran; otherwise ``ran`` is False with the reason.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from kestrel.core import paths
from kestrel.m3_aero import truss_aero as ta
from kestrel.m7_cad import mesh as M
from kestrel.m7_cad.geometry import Resolution, cfd_solids
from kestrel.m7_cad.params import arm_angles, cad_params

CASES = {1: "canopy_arms_cruise", 2: "arm_in_downwash", 3: "hover_actuator_disks"}
TITLES = {1: "Case 1 - vehicle body at cruise", 2: "Case 2 - truss member section in rotor downwash",
          3: "Case 3 - hover with actuator disks"}

# Mesh levels: background cell = reference length / (base_div * case scale);
# surface refinement levels (min, max) on top of it.  Successive levels refine
# the whole mesh by 1.5x, which is what the < 3 % C_D independence check needs.
LEVELS = {
    "coarse": {"base_div": 3.0, "surf": (4, 5), "n_iter": 500, "layers": 0, "timeout": 1200},
    "medium": {"base_div": 4.5, "surf": (4, 5), "n_iter": 800, "layers": 0, "timeout": 3600},
    "fine": {"base_div": 6.75, "surf": (4, 5), "n_iter": 1200, "layers": 0, "timeout": 4 * 3600},
}
CASE_SCALE = {1: 1.0, 2: 1.33, 3: 1.0}
# A bluff member section in a jet keeps oscillating in steady RANS (no steady
# wake): run it longer and average over the last part of the run.
CASE_ITER = {1: 1.0, 2: 4.0, 3: 1.0}
# Domain extents in reference lengths (upstream, downstream, lateral half-width)
DOMAIN = {1: {"up": 3.0, "down": 6.0, "side": 3.0}, 2: {"up": 5.0, "down": 10.0, "side": 5.0},
          3: {"up": 3.0, "down": 6.0, "side": 3.0}}
TURB_INTENSITY = 0.005
NUT_RATIO = 10.0          # inflow eddy-viscosity ratio nu_t / nu
SPAN_TO_SECTION = 0.5     # Case 2 slab span / section length
N_WRITES = 25             # field writes per run ...
N_AVERAGE = 10            # ... of which the last N_AVERAGE are kept and averaged (40 % of the run)

# blockMesh hex face lists (vertex order of the background box)
_FACES = {"xmin": "(0 4 7 3)", "xmax": "(2 6 5 1)", "ymin": "(1 5 4 0)", "ymax": "(3 7 6 2)",
          "zmin": "(0 3 2 1)", "zmax": "(4 5 6 7)"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _env() -> Environment:
    return Environment(loader=FileSystemLoader(str(paths.CFD_TEMPLATES)), undefined=StrictUndefined,
                       keep_trailing_newline=True, trim_blocks=True, lstrip_blocks=True)


def _fmt(x) -> str:
    return f"{float(x):.6g}"


def _vec(v) -> list[str]:
    return [_fmt(a) for a in v]


def case_dir(case: int, level: str, root: Path | None = None) -> Path:
    return Path(root or paths.CFD_RESULTS) / f"case{case}_{CASES[case]}" / level


def mean_induced_velocity(state) -> float:
    """Area-weighted mean induced velocity at the disk from M2's profile [m/s]."""
    prof = state["induced_velocity_profile"]
    r = np.asarray(prof["r"], float)
    v = np.asarray(prof["v_i"], float)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(v * r, r) / trap(r, r))


def naca_section(c: float, tc: float, n: int = 40) -> np.ndarray:
    """Closed NACA 00xx outline in (u along the chord, LE at u = +c/2; v across), counter-clockwise.
    Half-thickness y_t = 5 tc c (0.2969 sqrt x - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 - 0.1036 x^4) (closed TE)."""
    b = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n)))           # cosine spacing, 0 = LE
    yt = 5.0 * tc * (0.2969 * np.sqrt(b) - 0.1260 * b - 0.3516 * b**2 + 0.2843 * b**3 - 0.1036 * b**4)
    u = c / 2.0 - b * c
    upper = np.stack([u, yt * c], axis=1)                              # LE -> TE on +v
    lower = np.stack([u[::-1], -yt[::-1] * c], axis=1)[1:-1]           # TE -> LE on -v
    return np.vstack([upper, lower])


def member_section_outline(sec: dict, n_circ: int = 64) -> np.ndarray:
    """2-D outline of a truss member section in (u = deep direction, v = thin direction), centred."""
    if sec["kind"] == "rod":
        return M.circle(sec["deep"] / 2.0, n_circ)
    if sec["kind"] == "strip":
        a, b = sec["deep"] / 2.0, sec["thin"] / 2.0
        return np.array([[a, b], [-a, b], [-a, -b], [a, -b]])
    if sec["kind"] == "airfoil":
        return naca_section(sec["deep"], sec["thin"] / sec["deep"])
    raise ValueError(sec["kind"])


def governing_member(state, ctx, n_seg: int = 24) -> dict:
    """The truss member with the largest hover download, its effective normal speed and model numbers.

    The member is the largest entry of M3's ``arm_download_members``; without it (a state before M3 saw a
    truss) the download is recomputed with truss_aero.download on the same inputs as M3 (truss record, M2
    induced-velocity profile, rotor plane z_rotor in the arm frame).  Along the member the normal speed is
    V_n(s) = V(s) sin(phi) (phi = angle to the vertical); the CFD runs at V_n,eff = sqrt(mean V_n^2) over
    the wetted part (V > 0).  For a constant c_dl the normal force is 1/2 rho V_n,eff^2 c_dl L_wet, and the
    download (its vertical component) that times sin(phi): the cross-flow sin^3(phi) law.
    """
    # lazy import: the M4 package imports M3 at load time
    from kestrel.m4_structure.truss import Section

    rec = state["truss"]
    nodes = np.asarray(rec["nodes"], float)
    members = np.asarray(rec["members"], int)
    secs = [Section(s["kind"], s["A"], s["I_min"], s["deep"], s["thin"], s.get("label", "")) for s in rec["sections"]]
    prof = state["induced_velocity_profile"]
    r_vi, v_i = np.asarray(prof["r"], float), np.asarray(prof["v_i"], float)
    R = float(state["prop_D"]) / 2.0
    z_disk = float(state["z_rotor"])
    rho, nu = float(ctx.env.rho), float(ctx.env.nu)
    per = state.get("arm_download_members")
    if per is not None and len(per) == len(members):
        per = np.asarray(per, float)
        D_arm = float(state.get("arm_download", per.sum()))
    else:
        D_arm, per = ta.download(nodes, members, secs, (float(rec["L"]), 0.0), z_disk, R, r_vi, v_i, rho, nu, n_seg)
    i = int(np.argmax(per))
    p0, p1 = nodes[members[i, 0]], nodes[members[i, 1]]
    L = float(np.linalg.norm(p1 - p0))
    a = (p1 - p0) / L
    s = (np.arange(n_seg) + 0.5) / n_seg
    pts = p0 + np.outer(s, p1 - p0)
    V = ta.slipstream_speed(np.hypot(pts[:, 0] - float(rec["L"]), pts[:, 1]), z_disk - pts[:, 2], R, r_vi, v_i)
    sin_phi = math.sqrt(max(0.0, 1.0 - a[2] ** 2))
    wet = V > 0.0
    Vn_eff = float(np.sqrt(np.mean((V[wet] * sin_phi) ** 2))) if wet.any() else 0.0
    sec = rec["sections"][i]
    return {"member": i, "group": (rec.get("group") or [""] * len(members))[i], "section": dict(sec),
            "length": L, "L_wetted": L * float(wet.mean()), "sin_phi": sin_phi,
            "phi_deg": math.degrees(math.asin(min(1.0, sin_phi))),
            "V_max": float(V.max()), "V_n_eff": Vn_eff,
            "cdl_model": ta.section_cdl(secs[i], 1.0, max(Vn_eff, 0.1), nu),
            "D_member_model": float(per[i]), "D_arm_model": float(D_arm)}


def _domain_patches(kinds: dict[str, tuple[str, str, str]]) -> list[dict]:
    """kinds: face -> (patch name, blockMesh type, BC kind).  Faces sharing a name are merged."""
    out: dict[str, dict] = {}
    for face, (name, typ, kind) in kinds.items():
        d = out.setdefault(name, {"name": name, "type": typ, "kind": kind, "faces": []})
        d["faces"].append(_FACES[face])
    return list(out.values())


def _write_surfaces(groups: dict[str, list[M.Mesh]], tri_dir: Path, R: np.ndarray | None = None) -> tuple[list, np.ndarray, np.ndarray]:
    tri_dir.mkdir(parents=True, exist_ok=True)
    surfaces, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
    for name, meshes in groups.items():
        m = M.Mesh.merge(meshes)
        if R is not None:
            m = m.transformed(R)
        m.write_stl(tri_dir / f"{name}.stl", scale=1.0, name=name)
        a, b = m.bounds()
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        surfaces.append({"name": name, "file": f"{name}.stl", "emesh": f"{name}.eMesh", "n_tri": len(m.faces)})
    return surfaces, lo, hi


def _background(lo: np.ndarray, hi: np.ndarray, h0: float) -> tuple[list[float], list[float], list[int]]:
    cells = [max(1, int(math.ceil((hi[i] - lo[i]) / h0 - 1e-6))) for i in range(3)]
    hi = [lo[i] + cells[i] * h0 for i in range(3)]          # exact cubes
    return list(lo), hi, cells


def _render_case(d: Path, ctx_vars: dict, topo: bool) -> None:
    env = _env()
    files = ["system/blockMeshDict", "system/surfaceFeatureExtractDict", "system/snappyHexMeshDict",
             "system/meshQualityDict", "system/decomposeParDict", "system/fvSchemes", "system/fvSolution",
             "system/controlDict", "constant/transportProperties", "constant/turbulenceProperties"]
    if topo:
        files += ["system/topoSetDict", "system/fvOptions"]
    for f in files:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text(env.get_template(f + ".j2").render(**ctx_vars))
    for fld in ("U", "p", "k", "omega", "nut"):
        (d / "0.orig").mkdir(parents=True, exist_ok=True)
        (d / "0.orig" / fld).write_text(env.get_template(f"0/{fld}.j2").render(**ctx_vars))
    allrun = d / "Allrun"
    allrun.write_text(env.get_template("Allrun.j2").render(topo=topo, **ctx_vars))
    allrun.chmod(0o755)


# ---------------------------------------------------------------------------
# case writer
# ---------------------------------------------------------------------------

def clear_case(d: Path) -> None:
    """Remove everything an earlier ``write_case`` / ``Allrun`` left in the case directory ``d``.

    Allrun starts from ``latestTime``: a time directory left by an earlier run would make snappyHexMesh
    write the snapped mesh there (not into constant/polyMesh) and simpleFoam start at ``endTime``, so the
    new case would silently re-use the old mesh and fields. Only a directory written by this module
    (it holds case.json or the generated Allrun) is cleared; anything else raises ValueError.
    """
    d = Path(d)
    if not d.is_dir() or not any(d.iterdir()):
        return
    allrun = d / "Allrun"
    ours = (d / "case.json").is_file() or (
        allrun.is_file() and "GENERATED by kestrel/m3_aero/cfd.py" in allrun.read_text(errors="replace"))
    if not ours:
        raise ValueError(f"{d} is not a KESTREL-B CFD case directory; not clearing it")
    for p in d.iterdir():
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()


def write_case(state, ctx, case: int, level: str = "coarse", root: Path | None = None,
               n_procs: int | None = None) -> Path:
    """Write a complete OpenFOAM case directory and return its path."""
    if case not in CASES:
        raise ValueError(f"unknown CFD case {case}; choose from {sorted(CASES)}")
    if level not in LEVELS:
        raise ValueError(f"unknown mesh level {level!r}; choose from {list(LEVELS)}")
    lv = LEVELS[level]
    d = case_dir(case, level, root)
    clear_case(d)
    d.mkdir(parents=True, exist_ok=True)
    env = ctx.env
    rho, nu = float(env.rho), float(env.nu)
    n_procs = int(n_procs or min(4, os.cpu_count() or 1))
    n_iter = int(lv["n_iter"] * CASE_ITER[case])
    n_iter = min(n_iter, 150) if ctx.fast else n_iter
    timeout = lv["timeout"] * CASE_ITER[case]
    info: dict = {"case": case, "name": CASES[case], "level": level, "iteration": state.iteration,
                  "rho": rho, "nu": nu, "n_procs": n_procs, "n_iter": n_iter, "timeout_s": timeout,
                  "write_only": case == 3}
    disks: list[dict] = []
    regions: list[dict] = []
    s_lo, s_hi = lv["surf"]

    if case in (1, 3):
        # outer skin only: M3 writes this before M4 sizes the ribs of the new dome
        p = cad_params(state, ctx, ribs=False)
        groups = cfd_solids(p, Resolution())
        theta = float(state.get("theta_cruise", 0.0) or 0.0) if case == 1 else 0.0
        R = M.rot_y(theta)                      # rot_y(+theta): nose (+x) down
        surfaces, blo, bhi = _write_surfaces(groups, d / "constant" / "triSurface", R)
        c = 0.5 * (blo + bhi)
        D = float(np.max(bhi - blo))
        dom = DOMAIN[case]
        h0 = D / (lv["base_div"] * CASE_SCALE[case])
        if case == 1:
            V = float(ctx.di.cruise_speed)
            lo = np.array([c[0] - dom["down"] * D, c[1] - dom["side"] * D, c[2] - dom["side"] * D])
            hi = np.array([c[0] + dom["up"] * D, c[1] + dom["side"] * D, c[2] + dom["side"] * D])
            patches = _domain_patches({"xmax": ("inlet", "patch", "inlet"), "xmin": ("outlet", "patch", "outlet"),
                                       "ymin": ("farfield", "patch", "slip"), "ymax": ("farfield", "patch", "slip"),
                                       "zmin": ("farfield", "patch", "slip"), "zmax": ("farfield", "patch", "slip")})
            U_inf = (-V, 0.0, 0.0)
            pad = 0.3 * D
            regions = [{"name": "near", "kind": "box", "min": _vec(blo - pad), "max": _vec(bhi + pad), "level": 3},
                       {"name": "wake", "kind": "box", "min": _vec([blo[0] - 2.0 * D, blo[1] - pad, blo[2] - pad]),
                        "max": _vec([bhi[0], bhi[1] + pad, bhi[2] + pad]), "level": 2}]
            R_c, c_c = p["canopy_R"].value, p["canopy_c"].value
            A_ref, l_ref = math.pi * R_c * c_c, 2.0 * R_c
            info.update({"V": V, "theta_cruise": theta, "A_ref": A_ref, "A_ref_def": "lens-dome frontal pi R c",
                         "l_ref": l_ref, "drag_dir": [-1.0, 0.0, 0.0]})
            coeffs = {"coeffs": True, "U_ref": _fmt(V), "A_ref": _fmt(A_ref), "l_ref": _fmt(l_ref),
                      "drag_dir": ["-1", "0", "0"], "lift_dir": ["0", "0", "1"], "pitch_axis": ["0", "1", "0"]}
        else:
            V = mean_induced_velocity(state)
            lo = np.array([c[0] - dom["side"] * D, c[1] - dom["side"] * D, c[2] - dom["down"] * D])
            hi = np.array([c[0] + dom["side"] * D, c[1] + dom["side"] * D, c[2] + dom["up"] * D])
            patches = _domain_patches({f: ("farfield", "patch", "open") for f in _FACES})
            U_inf = (0.0, 0.0, 0.0)
            Rp = p["prop_D"].value / 2.0
            h_disk = h0 / 2 ** s_lo
            t_disk = max(3.0 * h_disk, p["prop_t"].value)
            T = float(state["T_hover"])
            for i, psi in enumerate(arm_angles(int(round(p["n_rotors"].value)))):
                ctr = np.array([p["r_motor"].value * math.cos(math.radians(psi)),
                                p["r_motor"].value * math.sin(math.radians(psi)), p["z_rotor"].value])
                disks.append({"name": f"rotor{i}", "p1": _vec(ctr - [0, 0, t_disk / 2]),
                              "p2": _vec(ctr + [0, 0, t_disk / 2]), "radius": _fmt(Rp),
                              "source": _vec([0.0, 0.0, -T / rho])})
                regions.append({"name": f"rotor{i}_zone", "kind": "cylinder", "p1": _vec(ctr - [0, 0, 2 * t_disk]),
                                "p2": _vec(ctr + [0, 0, 2 * t_disk]), "radius": _fmt(1.05 * Rp), "level": s_lo})
            regions.append({"name": "near", "kind": "box", "min": _vec(blo - 0.3 * D), "max": _vec(bhi + 0.3 * D),
                            "level": 2})
            info.update({"T_hover": T, "v_i_mean": V, "disk_thickness": t_disk, "A_ref": None, "l_ref": D})
            coeffs = {"coeffs": False, "U_ref": _fmt(max(V, 1.0)), "A_ref": "1", "l_ref": "1",
                      "drag_dir": ["0", "0", "-1"], "lift_dir": ["1", "0", "0"], "pitch_axis": ["0", "1", "0"]}
        location = c + np.array([0.37 * D + dom["side"] * 0.5 * D, 0.71 * D, 0.53 * D])
        cofr = c
    else:  # case 2: the governing truss member section in the slipstream
        gm = governing_member(state, ctx)
        sec = member_section_outline(gm["section"])        # (deep = along the stream, thin), LE up
        c_v = float(np.ptp(sec[:, 0]))
        w = float(np.ptp(sec[:, 1]))
        Lc = max(c_v, w)
        span = SPAN_TO_SECTION * Lc
        body = M.extrude(sec, -span, span, e_u=(0, 0, 1), e_v=(1, 0, 0), axis=(0, 1, 0))
        surfaces, blo, bhi = _write_surfaces({"member": [body]}, d / "constant" / "triSurface")
        dom = DOMAIN[2]
        h0 = Lc / (lv["base_div"] * CASE_SCALE[2])
        h0 = span / max(1, round(span / h0))               # whole cells across the slab span
        lo = np.array([-dom["side"] * Lc, -span / 2.0, -dom["down"] * Lc])
        hi = np.array([dom["side"] * Lc, span / 2.0, dom["up"] * Lc])
        patches = _domain_patches({"zmax": ("inlet", "patch", "inlet"), "zmin": ("outlet", "patch", "outlet"),
                                   "xmin": ("sides", "patch", "slip"), "xmax": ("sides", "patch", "slip"),
                                   "ymin": ("symFront", "symmetry", "symmetry"),
                                   "ymax": ("symBack", "symmetry", "symmetry")})
        v_i = mean_induced_velocity(state)
        V = gm["V_n_eff"]
        if V <= 0.0:
            raise ValueError("case 2: the governing member sees no slipstream")
        U_inf = (0.0, 0.0, -V)
        A_ref = w * span                                    # projected width normal to the jet x slab span
        info.update({"V": V, "v_i_mean": v_i, "member": gm["member"], "group": gm["group"],
                     "section": gm["section"], "section_length": c_v, "section_width": w, "span": span,
                     "phi_deg": gm["phi_deg"], "sin_phi": gm["sin_phi"], "V_max": gm["V_max"],
                     "L_wetted": gm["L_wetted"],
                     "cdl_model": gm["cdl_model"], "D_member_model": gm["D_member_model"],
                     "D_arm_model": gm["D_arm_model"], "A_ref": A_ref,
                     "A_ref_def": "section width normal to the jet x slab span", "l_ref": c_v,
                     "force_arm_def": "D_arm_model x (CFD member download / model member download)",
                     "drag_dir": [0.0, 0.0, -1.0]})
        regions = [{"name": "near", "kind": "box", "min": _vec([-1.0 * Lc, lo[1] - Lc, -3.0 * Lc]),
                    "max": _vec([1.0 * Lc, hi[1] + Lc, 1.0 * Lc]), "level": 2}]
        coeffs = {"coeffs": True, "U_ref": _fmt(V), "A_ref": _fmt(A_ref), "l_ref": _fmt(c_v),
                  "drag_dir": ["0", "0", "-1"], "lift_dir": ["1", "0", "0"], "pitch_axis": ["0", "1", "0"]}
        location = np.array([0.61 * dom["side"] * Lc, 0.013 * span, 0.57 * dom["up"] * Lc])
        cofr = np.zeros(3)
        D = Lc

    lo, hi, cells = _background(np.asarray(lo, float), np.asarray(hi, float), h0)
    Vk = max(abs(np.asarray(U_inf)).max(), float(info.get("V") or 1.0))
    k_inf = 1.5 * (TURB_INTENSITY * Vk) ** 2
    omega_inf = k_inf / (NUT_RATIO * nu)
    for s in surfaces:
        s["level"] = (s_lo, s_hi)
    names = [s["name"] for s in surfaces]
    force_groups = [{"name": "total", "patches": names}] + [{"name": n, "patches": [n]} for n in names] \
        if len(names) > 1 else [{"name": "total", "patches": names}]
    h_surf = h0 / 2 ** s_hi
    info.update({"h0": h0, "h_surface_min": h_surf, "cells_background": cells, "domain_lo": lo, "domain_hi": hi,
                 "patches": names, "U_inf": list(U_inf), "k_inf": k_inf, "omega_inf": omega_inf,
                 "ref_length": D, "disks": [dd["name"] for dd in disks]})
    v = {"case_title": TITLES[case], "level": level, "iteration": state.iteration,
         "lo": _vec(lo), "hi": _vec(hi), "cells": cells, "domain_patches": patches,
         "surfaces": surfaces, "regions": regions, "feature_angle": 150, "layers": lv["layers"],
         "max_local_cells": 2_000_000, "max_global_cells": 20_000_000, "location": _vec(location),
         "n_procs": n_procs, "div_U": "linearUpwind grad(U)", "write_interval": max(1, n_iter // N_WRITES), "n_keep": N_AVERAGE,
         "function_objects": os.environ.get("KESTREL_FOAM_FUNCTIONS", "0") == "1",
         "residual_p": "1e-4", "residual_U": "1e-5", "n_iter": n_iter, "rho": _fmt(rho), "nu": _fmt(nu),
         "cofr": _vec(cofr), "body_patches": names, "force_groups": force_groups,
         "U_inf": _vec(U_inf), "k_inf": _fmt(k_inf), "omega_inf": _fmt(omega_inf), "disks": disks, **coeffs}
    _render_case(d, v, topo=bool(disks))
    (d / "case.json").write_text(json.dumps(info, indent=2, default=lambda o: np.asarray(o).tolist()))
    return d


# ---------------------------------------------------------------------------
# runner and parser
# ---------------------------------------------------------------------------

def openfoam_available() -> tuple[bool, str]:
    if shutil.which("simpleFoam") and shutil.which("snappyHexMesh"):
        return True, "on PATH"
    for rc in (os.environ.get("KESTREL_FOAM_BASHRC"), "/usr/share/openfoam/etc/bashrc"):
        if rc and Path(rc).is_file():
            return True, rc
    return False, "OpenFOAM (simpleFoam/snappyHexMesh) not found"


def _read_dat(path: Path) -> tuple[list[str], np.ndarray]:
    header, rows = [], []
    for ln in path.read_text().splitlines():
        if ln.startswith("#"):
            toks = ln.lstrip("#").split()
            if toks and toks[0].lower() == "time":
                header = toks
            continue
        vals = ln.replace("(", " ").replace(")", " ").split()
        if vals:
            try:
                rows.append([float(x) for x in vals])
            except ValueError:
                continue
    if not rows:
        return header, np.zeros((0, 0))
    n = min(len(r) for r in rows)
    return header, np.asarray([r[:n] for r in rows])


def _latest_dat(d: Path, fo: str, stem: str) -> Path | None:
    base = d / "postProcessing" / fo
    if not base.is_dir():
        return None
    files = sorted(base.glob(f"*/{stem}*.dat"), key=lambda f: float(f.parent.name) if f.parent.name.replace(".", "", 1).isdigit() else 0.0)
    return files[-1] if files else None


def _total_force(header: list[str], a: np.ndarray) -> np.ndarray:
    if "total_x" in header:
        i = header.index("total_x")
        return a[:, i:i + 3]
    # older layout: time (px py pz) (vx vy vz) [(porous)]
    return a[:, 1:4] + a[:, 4:7]


def _tail_mean(x: np.ndarray, frac: float = 0.2) -> tuple[float, float]:
    n = max(1, int(len(x) * frac))
    t = x[-n:]
    m = float(np.mean(t))
    return m, float(np.std(t) / abs(m)) if m else float("nan")


# --- ASCII OpenFOAM readers (no function objects needed) ---------------------
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _list_body(text: str, pos: int = 0) -> tuple[int, str, int]:
    """Count and body of the first ``N ( ... )`` list at or after pos (closing paren on its own line)."""
    m = re.compile(r"(\d+)\s*\(").search(text, pos)
    if m is None:
        raise ValueError("no list found")
    n = int(m.group(1))
    if n == 0:
        return 0, "", m.end()
    end = text.find("\n)", m.end())
    if end < 0:                                   # short list on one line
        end = text.find(")", m.end())
    return n, text[m.end():end], end + 2


def _numbers(body: str) -> np.ndarray:
    return np.array(_NUM_RE.findall(body), dtype=float)


def _read_field_values(text: str, key_pos: int, ncomp: int, n_expected: int | None = None):
    """Value after a 'uniform' / 'nonuniform List<...>' keyword at key_pos."""
    seg = text[key_pos:key_pos + 200]
    if re.match(r"\s*uniform", seg):
        val = _numbers(seg.split(";")[0].split("uniform", 1)[1])
        return np.tile(val, (n_expected or 1, 1)) if ncomp > 1 else np.full(n_expected or 1, val[0])
    _, body, _ = _list_body(text, key_pos)
    a = _numbers(body)
    return a.reshape(-1, ncomp) if ncomp > 1 else a


def read_internal(path: Path, ncomp: int, n_cells: int):
    text = _strip_comments(path.read_text())
    i = text.index("internalField") + len("internalField")
    return _read_field_values(text, i, ncomp, n_cells)


def read_patch_value(path: Path, patch: str, ncomp: int, n_faces: int):
    text = _strip_comments(path.read_text())
    bf = text.index("boundaryField")
    m = re.compile(r"\b" + re.escape(patch) + r"\s*\{").search(text, bf)
    if m is None:
        return None
    blk_end = text.index("}", m.end())
    v = text.find("value", m.end(), blk_end)
    if v < 0:
        return None
    return _read_field_values(text, v + len("value"), ncomp, n_faces)


def read_poly_mesh(mesh_dir: Path) -> dict:
    """points, faces, owner, neighbour and boundary of an ASCII polyMesh."""
    def body(name):
        return _list_body(_strip_comments((mesh_dir / name).read_text()))

    pts = _numbers(body("points")[1]).reshape(-1, 3)
    nf, fbody, _ = body("faces")
    arr = np.array(fbody.replace("(", " ").replace(")", " ").split(), dtype=np.int64)
    faces, i = [], 0
    while i < len(arr):
        k = int(arr[i])
        faces.append(arr[i + 1:i + 1 + k])
        i += 1 + k
    if len(faces) != nf:
        raise ValueError(f"faces: parsed {len(faces)} of {nf}")
    owner = _numbers(body("owner")[1]).astype(np.int64)
    neigh = _numbers(body("neighbour")[1]).astype(np.int64)
    patches = {}
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", _strip_comments((mesh_dir / "boundary").read_text())):
        blk = m.group(2)
        a = re.search(r"nFaces\s+(\d+);", blk)
        b = re.search(r"startFace\s+(\d+);", blk)
        t = re.search(r"\btype\s+(\w+);", blk)
        if a and b:
            patches[m.group(1)] = {"n": int(a.group(1)), "start": int(b.group(1)), "type": t.group(1) if t else ""}
    return {"points": pts, "faces": faces, "owner": owner, "neighbour": neigh, "patches": patches}


def face_geometry(pts: np.ndarray, faces: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Area vectors and centres of polygonal faces (triangle fan about the vertex mean)."""
    Sf = np.zeros((len(faces), 3))
    Cf = np.zeros((len(faces), 3))
    by_k: dict[int, list[int]] = {}
    for i, f in enumerate(faces):
        by_k.setdefault(len(f), []).append(i)
    for k, idx in by_k.items():
        idx = np.asarray(idx)
        F = np.stack([faces[i] for i in idx])
        P = pts[F]                                          # (n, k, 3)
        c0 = P.mean(axis=1)
        a_tot = np.zeros((len(idx), 3))
        c_acc = np.zeros((len(idx), 3))
        m_acc = np.zeros(len(idx))
        for j in range(k):
            p1, p2 = P[:, j], P[:, (j + 1) % k]
            a = 0.5 * np.cross(p1 - c0, p2 - c0)
            ma = np.linalg.norm(a, axis=1)
            a_tot += a
            c_acc += ma[:, None] * (c0 + p1 + p2) / 3.0
            m_acc += ma
        Sf[idx] = a_tot
        Cf[idx] = c_acc / np.where(m_acc > 0, m_acc, 1.0)[:, None]
    return Sf, Cf


def latest_time_dirs(d: Path) -> list[Path]:
    out = []
    for p in d.iterdir():
        try:
            t = float(p.name)
        except ValueError:
            continue
        if t > 0 and (p / "U").is_file():
            out.append((t, p))
    return [p for _, p in sorted(out)]


def wall_forces(d: Path, time_dir: Path, patches: list[str], rho: float, nu: float, mesh: dict | None = None) -> dict:
    """Pressure + viscous force on each wall patch [N] from the written fields.

    Pressure: F_p = rho sum(p_f S_f) with p_f = owner-cell p (zeroGradient wall),
    S_f pointing out of the fluid (into the body).  Viscous: wall-function shear
    rho (nu + nut_w) U_t / delta, U_t the tangential owner-cell velocity and delta
    the normal distance from the face to the owner-cell centre.
    """
    mesh = mesh or read_poly_mesh(d / "constant" / "polyMesh")
    pts, faces, own, nei = mesh["points"], mesh["faces"], mesh["owner"], mesh["neighbour"]
    n_cells = int(max(own.max(), nei.max() if len(nei) else 0)) + 1
    Sf, Cf = face_geometry(pts, faces)
    mag = np.linalg.norm(Sf, axis=1)
    w = np.concatenate([mag, mag[:len(nei)]])
    cells = np.concatenate([own, nei])
    cc = np.stack([np.bincount(cells, weights=w * np.concatenate([Cf[:, k], Cf[:len(nei), k]]), minlength=n_cells)
                   for k in range(3)], axis=1) / np.bincount(cells, weights=w, minlength=n_cells)[:, None]
    U = read_internal(time_dir / "U", 3, n_cells)
    p = read_internal(time_dir / "p", 1, n_cells)
    out = {}
    for name in patches:
        pi = mesh["patches"][name]
        sl = slice(pi["start"], pi["start"] + pi["n"])
        S, C, o = Sf[sl], Cf[sl], own[sl]
        A = np.linalg.norm(S, axis=1)
        n = S / A[:, None]
        nut = read_patch_value(time_dir / "nut", name, 1, pi["n"])
        nut = np.zeros(pi["n"]) if nut is None else nut
        Fp = rho * (p[o][:, None] * S).sum(axis=0)
        Uc = U[o]
        Ut = Uc - (Uc * n).sum(axis=1)[:, None] * n
        delta = np.abs(((C - cc[o]) * n).sum(axis=1))
        tau = (nu + nut)[:, None] * Ut / np.maximum(delta, 1e-12)[:, None]
        Fv = rho * (tau * A[:, None]).sum(axis=0)
        out[name] = {"pressure": Fp.tolist(), "viscous": Fv.tolist(), "total": (Fp + Fv).tolist(), "area": float(A.sum())}
    return out


def parse_results(d: Path) -> dict:
    info = json.loads((d / "case.json").read_text())
    out: dict = {"groups": {}}
    log = d / "log.simpleFoam"
    if log.is_file():
        txt = log.read_text()
        out["converged"] = "SIMPLE solution converged" in txt
        its = re.findall(r"^Time = (\d+)", txt, flags=re.M)
        out["iterations"] = int(its[-1]) if its else 0
    log = d / "log.checkMesh"
    if log.is_file():
        txt = log.read_text()
        m = re.search(r"^\s*cells:\s+(\d+)", txt, flags=re.M)
        if m:
            out["cells"] = int(m.group(1))
        out["mesh_ok"] = "Mesh OK" in txt
    times = latest_time_dirs(d)
    dd = np.asarray(info["drag_dir"], float)
    q_A = 0.5 * info["rho"] * (info.get("V") or 0.0) ** 2 * (info.get("A_ref") or 0.0)
    if times:
        mesh = read_poly_mesh(d / "constant" / "polyMesh")
        hist = []
        for tdir in times:
            wf = wall_forces(d, tdir, info["patches"], info["rho"], info["nu"], mesh)
            hist.append((float(tdir.name), wf, np.sum([wf[k]["total"] for k in wf], axis=0)))
        names = list(hist[-1][1])
        tot = np.mean([h[2] for h in hist], axis=0)
        out["times_averaged"] = [h[0] for h in hist]
        out["groups"] = {k: np.mean([h[1][k]["total"] for h in hist], axis=0).tolist() for k in names}
        out["groups_detail"] = {k: {c: np.mean([h[1][k][c] for h in hist], axis=0).tolist()
                                    for c in ("pressure", "viscous", "total")} | {"area": hist[-1][1][k]["area"]}
                                for k in names}
        out["force"] = tot.tolist()
        if q_A > 0:
            cd_t = np.array([np.dot(h[2], dd) / q_A for h in hist])
            out["CD"] = float(np.dot(tot, dd) / q_A)
            out["CD_history"] = cd_t.tolist()
            out["CD_unsteadiness"] = float(np.std(cd_t) / abs(out["CD"])) if out["CD"] else None
            out["CD_by_patch"] = {k: float(np.dot(v, dd) / q_A) for k, v in out["groups"].items()}
            visc = np.sum([v["viscous"] for v in out["groups_detail"].values()], axis=0)
            out["CD_viscous_share"] = float(np.dot(visc, dd) / q_A / out["CD"]) if out["CD"] else None
    else:  # function-object output, when the build supports it
        f = _latest_dat(d, "forces_total", "force")
        if f is not None:
            h, a = _read_dat(f)
            if a.size:
                F = _total_force(h, a)
                out["force"] = [_tail_mean(F[:, k])[0] for k in range(3)]
                if q_A > 0:
                    out["CD"] = float(np.dot(out["force"], dd) / q_A)
    if out.get("CD") is not None and info.get("A_ref"):
        out["CdA"] = out["CD"] * info["A_ref"]
    if info["case"] == 2 and out.get("force") is not None:
        Fz = float(np.dot(out["force"], dd))
        out["force_per_m"] = Fz / info["span"]
        q = 0.5 * info["rho"] * info["V"] ** 2
        out["cdl_cfd"] = out["force_per_m"] / q                     # drag area per metre [m]
        out["cdl_ratio"] = out["cdl_cfd"] / info["cdl_model"]
        out["force_member"] = out["force_per_m"] * info["L_wetted"] * info["sin_phi"]   # vertical component
        out["force_arm"] = info["D_arm_model"] * out["force_member"] / info["D_member_model"]
    return out


def run_case(path: Path, ctx, timeout: float | None = None, n_procs: int | None = None, force: bool = False) -> dict:
    """Run ``Allrun`` in a written case and parse it.

    Returns {'ran', 'CD', 'force', 'reason', ...}; 'CD' and 'force' are None unless OpenFOAM ran.
    """
    d = Path(path)
    res = {"ran": False, "CD": None, "force": None, "reason": "", "case_dir": str(d)}
    info = json.loads((d / "case.json").read_text())
    if not ctx.run_external:
        res["reason"] = "external tools disabled (ctx.run_external=False)"
        return res
    if info.get("write_only") and not force:
        res["reason"] = f"case {info['case']} is write-only (run with force=True)"
        return res
    ok, why = openfoam_available()
    if not ok:
        res["reason"] = why
        return res
    env = dict(os.environ)
    if not shutil.which("simpleFoam") or not os.environ.get("WM_PROJECT_DIR"):
        if why.endswith("bashrc"):
            env.setdefault("KESTREL_FOAM_BASHRC", why)
    env["KESTREL_CFD_NPROCS"] = str(n_procs or info.get("n_procs", 1))
    env.setdefault("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
    t0 = time.time()
    try:
        proc = subprocess.run(["bash", str(d / "Allrun")], cwd=str(d), env=env, capture_output=True, text=True,
                              timeout=timeout or info.get("timeout_s", 3600))
    except subprocess.TimeoutExpired:
        res["reason"] = f"timed out after {timeout or info.get('timeout_s')} s"
        res["seconds"] = round(time.time() - t0, 1)
        return res
    res["seconds"] = round(time.time() - t0, 1)
    (d / "log.Allrun").write_text(proc.stdout + "\n" + proc.stderr)
    if proc.returncode != 0:
        tail = [ln for ln in proc.stdout.splitlines() if "FAILED" in ln]
        res["reason"] = (tail[-1] if tail else f"Allrun exit {proc.returncode}")
        return res
    parsed = parse_results(d)
    res.update(parsed)
    res["ran"] = parsed.get("force") is not None
    res["reason"] = "ok" if res["ran"] else "OpenFOAM finished but no force output was found"
    (d / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def mesh_study(state, ctx, case: int = 1, levels=("coarse", "medium", "fine"), root: Path | None = None) -> dict:
    """Run one case on successive meshes; C_D is mesh-independent when the last change is < 3 %."""
    out = {"case": case, "levels": {}, "CD": []}
    for lv in levels:
        r = run_case(write_case(state, ctx, case, lv, root), ctx)
        out["levels"][lv] = r
        if not r["ran"]:
            out["reason"] = f"{lv}: {r['reason']}"
            break
        out["CD"].append(r["CD"])
    cd = [c for c in out["CD"] if c is not None]
    if len(cd) >= 2:
        out["change_last"] = abs(cd[-1] - cd[-2]) / abs(cd[-1])
        out["independent"] = out["change_last"] < 0.03
    return out
