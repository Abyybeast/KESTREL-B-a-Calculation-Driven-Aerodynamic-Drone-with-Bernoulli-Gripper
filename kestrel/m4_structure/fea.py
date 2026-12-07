"""FEA driver for M4 (PLAN 4f): CalculiX shell model of the chosen blade arm.

The beam model of blade.py (Euler-Bernoulli bending, Bredt torsion, the tip body as a rigid mass) is checked
against a CalculiX model of the same shell, built from the M4 record ``state["arm"]`` (arm frame: x along
the arm from the root clamp, z up, leading edge at z = 0; SI units):

    S4 shell elements on the mid-surface of the tapered NACA 00xx shell (the outer contour offset t/2
    inward, mitred at the vertices), wall t, one element per beam element along the arm;
    the root section clamped (all six degrees of freedom);
    the tip section tied to a rigid body that carries the tip body (motor, propeller, pod, blade stub)
    as a cluster of seven point masses with its mass m and inertias I_h (horizontal axes) and I_v
    (vertical axis) about its centre (x = L, z = z_tip):  six masses p at +-a on the axes and m0 in the
    middle, p_x = p_y = I_v / (4 a^2), p_z = I_h / (2 a^2) - p_x, m0 = m - 2 (p_x + p_y + p_z) >= 0.

Static step: the R8 case (k_dyn T_max upward at the rigid-body node on the motor axis); the tip deflection
is that node's vertical displacement.  Modal step: the first modes.  CalculiX's material is isotropic:
nu_eff = E / (2 G) - 1 keeps the shell's in-plane shear modulus G that the beam model uses for torsion.

The shell captures what the beam model leaves out (cross-section distortion, warping restraint at the
clamp, shear lag, local flexibility), so the two must agree within ``fea_tolerance``.  The decks are
rendered from ``fea/templates/blade_*.inp.j2`` plus a generated mesh include; never edit them by hand.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from kestrel.core import paths

from . import blade as bl

N_HALF = 17          # chord stations per surface (LE to TE); the contour has 2 (N_HALF - 1) nodes


# ---------------------------------------------------------------------------
# model from the M4 record
# ---------------------------------------------------------------------------
@dataclass
class BladeModel:
    stations: np.ndarray     # x of the sections [m]
    chord: np.ndarray        # chord at the stations [m]
    tc: float
    t: float                 # wall [m]
    E: float
    G: float
    rho: float
    F: float                 # k_dyn T_max [N]
    m_tip: float             # tip body [kg]
    z_tip: float             # its centre height (arm frame) [m]
    I_h: float               # about horizontal axes through its centre [kg m^2]
    I_v: float               # about the vertical axis [kg m^2]
    beam: dict               # the beam model's numbers for these inputs

    @property
    def nu_eff(self) -> float:
        return self.E / (2.0 * self.G) - 1.0


def blade_model(state, ctx) -> BladeModel:
    a = state["arm"]
    return BladeModel(stations=np.asarray(a["stations"], float), chord=np.asarray(a["chord"], float),
                      tc=float(a["tc"]), t=float(a["t_wall"]), E=float(a["E"]), G=float(a["G"]),
                      rho=float(a["rho"]), F=float(a.get("F_R8", ctx.di.k_dyn * float(state["T_max"]))),
                      m_tip=float(a["m_tip"]), z_tip=float(a["z_tip"]), I_h=float(a["I_tip_h"]),
                      I_v=float(a["I_tip_v"]),
                      beam={"delta_tip": float(a["delta_tip"]), "f1": float(a["modes"][0][0]),
                            "modes": [list(m) for m in a["modes"]]})


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def unit_contour(tc: float, n_half: int = N_HALF) -> np.ndarray:
    """Outer contour of a unit-chord NACA 00xx (closed TE), counter-clockwise in (u, v) like blade.outline,
    with the stations clustered at the leading edge only (u = 1 - cos(pi s / 2)), so that the mitred
    inward offset does not cross itself at the trailing edge."""
    s = np.linspace(0.0, 1.0, n_half)
    u = 1.0 - np.cos(0.5 * math.pi * s)
    v = bl.naca_half_thickness(u, tc)
    v[0] = v[-1] = 0.0
    up = np.column_stack([u, v])
    low = up[1:-1] * np.array([1.0, -1.0])
    return np.vstack([up[:1], low, up[-1:], up[-2:0:-1]])


def offset_inward(P: np.ndarray, d: float) -> np.ndarray:
    """Vertices of a counter-clockwise polygon moved inward by d (mitred: the offset edges stay parallel
    to the original ones at distance d)."""
    nxt, prv = np.roll(P, -1, axis=0), np.roll(P, 1, axis=0)

    def left(e):
        n = np.column_stack([-e[:, 1], e[:, 0]])
        return n / np.linalg.norm(n, axis=1)[:, None]

    n_in, n_out = left(P - prv), left(nxt - P)          # left normals of the edges before / after
    m = n_in + n_out
    m /= np.linalg.norm(m, axis=1)[:, None]
    cos_half = np.sum(m * n_out, axis=1)
    return P + m * (d / np.maximum(cos_half, 0.2))[:, None]


def mesh(m: BladeModel, n_half: int = N_HALF) -> dict:
    """Node coordinates (stations x contour), S4 connectivity, root / tip node ids (1-based)."""
    U = unit_contour(m.tc, n_half)
    nc = len(U)
    nodes = []
    for x, c in zip(m.stations, m.chord):
        P = offset_inward(U * c, m.t / 2.0)
        nodes += [[x, p[1], -p[0]] for p in P]          # (u, v) -> (y, z) = (v, -u): chord downward
    nodes = np.asarray(nodes)
    ns = len(m.stations)
    elems = []
    for k in range(ns - 1):
        for i in range(nc):
            j = (i + 1) % nc
            elems.append([k * nc + i + 1, k * nc + j + 1, (k + 1) * nc + j + 1, (k + 1) * nc + i + 1])
    root = np.arange(nc) + 1
    tip = (ns - 1) * nc + np.arange(nc) + 1
    return {"nodes": nodes, "elems": np.asarray(elems), "root": root, "tip": tip, "nc": nc}


def mass_cluster(m_tot: float, I_h: float, I_v: float, a: float | None = None) -> tuple[float, list, float]:
    """Seven point masses with mass m_tot and inertias I_h (x, y axes) and I_v (z axis) about their centre:
    returns (m0, [(offset vector, mass) x 6], a)."""
    if a is None:
        a = 1.5 * math.sqrt((I_h + 0.5 * I_v) / m_tot)
    px = I_v / (4.0 * a * a)
    pz = I_h / (2.0 * a * a) - px
    if pz < 0:
        raise ValueError("tip body with I_h < I_v / 2 cannot be represented by an axis cluster")
    m0 = m_tot - 2.0 * (2.0 * px + pz)
    pts = []
    for axis, p in ((0, px), (1, px), (2, pz)):
        for sgn in (1.0, -1.0):
            e = np.zeros(3)
            e[axis] = sgn * a
            pts.append((e, p))
    return m0, pts, a


# ---------------------------------------------------------------------------
# decks
# ---------------------------------------------------------------------------
def _f(x: float) -> str:
    return f"{x:.9e}"


def _id_lines(ids, per_line: int = 16) -> str:
    ids = list(map(int, ids))
    return "\n".join(", ".join(str(v) for v in ids[i:i + per_line]) for i in range(0, len(ids), per_line))


def write_mesh(m: BladeModel, path: Path, n_half: int = N_HALF) -> dict:
    """Mesh include: nodes, S4 elements, the tip mass cluster (MASS elements), node sets NROOT, NTIP
    (tip section + cluster), NREF (the rigid-body node, no element)."""
    g = mesh(m, n_half)
    nodes = g["nodes"]
    n0 = len(nodes)
    L = float(m.stations[-1])
    c0 = np.array([L, 0.0, m.z_tip])
    m0, pts, a = mass_cluster(m.m_tip, m.I_h, m.I_v)
    cluster = [(c0, m0)] + [(c0 + e, p) for e, p in pts]
    ref = n0 + len(cluster) + 1
    lines = ["*NODE"]
    lines += [f"{i + 1}, {_f(p[0])}, {_f(p[1])}, {_f(p[2])}" for i, p in enumerate(nodes)]
    lines += [f"{n0 + k + 1}, {_f(p[0])}, {_f(p[1])}, {_f(p[2])}" for k, (p, _) in enumerate(cluster)]
    lines += [f"{ref}, {_f(L)}, {_f(0.0)}, {_f(m.z_tip)}"]
    lines += ["*ELEMENT, TYPE=S4, ELSET=EBLADE"]
    lines += [f"{e + 1}, " + ", ".join(str(v) for v in q) for e, q in enumerate(g["elems"])]
    e0 = len(g["elems"])
    for k, (_, mk) in enumerate(cluster):
        if mk <= 0.0:
            continue
        e = e0 + k + 1
        lines += [f"*ELEMENT, TYPE=MASS, ELSET=EMS{e}", f"{e}, {n0 + k + 1}", f"*MASS, ELSET=EMS{e}", _f(mk)]
    lines += ["*NSET, NSET=NROOT", _id_lines(g["root"])]
    lines += ["*NSET, NSET=NTIP", _id_lines(list(g["tip"]) + [n0 + k + 1 for k in range(len(cluster))])]
    lines += ["*NSET, NSET=NREF", str(ref)]
    path.write_text("\n".join(lines) + "\n")
    return {"ref": ref, "n_nodes": n0, "n_elems": e0, "cluster_a": a, "cluster_m0": m0}


def _render(name: str, **kw) -> str:
    env = Environment(loader=FileSystemLoader(str(paths.FEA_TEMPLATES)), undefined=StrictUndefined,
                      keep_trailing_newline=True)
    return env.get_template(name).render(**kw)


def write_decks(m: BladeModel, out_dir: Path, iteration: int = 0, n_modes: int = 6, author: str = "") -> dict:
    """Mesh include and the static / modal decks; returns the job names and the mesh summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = write_mesh(m, out_dir / "blade_mesh.inp")
    kw = dict(iteration=iteration, author=author, E=_f(m.E), nu=f"{m.nu_eff:.4f}", G=_f(m.G), rho=_f(m.rho),
              t=_f(m.t), F=_f(m.F), m_tip=_f(m.m_tip), ref_node=info["ref"], n_modes=n_modes,
              mesh_file="blade_mesh.inp", n_elems=info["n_elems"])
    (out_dir / "blade_static.inp").write_text(_render("blade_static.inp.j2", **kw))
    (out_dir / "blade_modal.inp").write_text(_render("blade_modal.inp.j2", **kw))
    return {"static": "blade_static", "modal": "blade_modal", **info}


# ---------------------------------------------------------------------------
# solver and parsers
# ---------------------------------------------------------------------------
def find_ccx() -> str | None:
    for cand in (os.environ.get("KESTREL_CCX"), "ccx", "ccx_2.22", "ccx_2.21", "calculix"):
        if cand and shutil.which(cand):
            return shutil.which(cand)
    return None


def ccx_version() -> str:
    exe = find_ccx()
    if not exe:
        return "CalculiX (not installed)"
    try:
        out = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "CalculiX"
    m = re.search(r"Version\s+(\S+)", out)
    return f"CalculiX {m.group(1)}" if m else "CalculiX"


def run_ccx(job: str, cwd: Path, timeout: float = 600.0) -> tuple[bool, str]:
    exe = find_ccx()
    if not exe:
        return False, "ccx (CalculiX) not found"
    env = dict(os.environ, OMP_NUM_THREADS="1")
    try:
        proc = subprocess.run([exe, "-i", job], cwd=str(cwd), capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return False, f"ccx timed out after {timeout:.0f} s"
    (cwd / f"{job}.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0 or "*ERROR" in proc.stdout:
        msg = [ln.strip() for ln in proc.stdout.splitlines() if "ERROR" in ln][:3]
        return False, f"ccx failed on {job} (exit {proc.returncode}): {' | '.join(msg)}"
    return True, "ok"


_NUM = r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?"


def parse_displacements(dat: Path) -> dict[int, np.ndarray]:
    """Node -> (ux, uy, uz) from the last 'displacements' block of a .dat file."""
    txt = dat.read_text()
    blocks = txt.split(" displacements (vx,vy,vz)")
    if len(blocks) < 2:
        return {}
    out = {}
    for ln in blocks[-1].splitlines()[1:]:
        mm = re.match(rf"^\s*(\d+)\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$", ln)
        if mm:
            out[int(mm.group(1))] = np.array([float(mm.group(i).replace("D", "E")) for i in (2, 3, 4)])
        elif out and ln.strip():
            break
    return out


def parse_eigenfrequencies(dat: Path) -> list[float]:
    """Frequencies [Hz] (column 'FREQUENCY (CYCLES/TIME)') of the eigenvalue table."""
    txt = dat.read_text()
    if "E I G E N V A L U E   O U T P U T" not in txt:
        return []
    sec = txt.split("E I G E N V A L U E   O U T P U T")[1]
    out = []
    for ln in sec.splitlines():
        parts = ln.split()
        if len(parts) == 5 and parts[0].isdigit():
            out.append(float(parts[3]))
        elif out and not parts:
            break
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_blade_fea(state, ctx, out_dir: Path | None = None) -> dict:
    """Static and modal CalculiX runs of the chosen blade shell.

    Returns {'ran', 'solver', 'delta_tip', 'f1', 'freqs', 'beam': the beam model's numbers, 'F', 'm_tip',
    'mesh', 'reason', 'files'}."""
    t0 = time.time()
    res: dict = {"ran": False, "delta_tip": None, "f1": None, "reason": ""}
    try:
        m = blade_model(state, ctx)
    except (KeyError, ValueError, TypeError) as exc:
        res["reason"] = f"cannot build the blade model: {exc}"
        return res
    out = Path(out_dir or paths.FEA_RESULTS / "blade")
    jobs = write_decks(m, out, getattr(state, "iteration", 0), author=getattr(ctx.req, "author", ""))
    res.update({"F": m.F, "m_tip": m.m_tip, "beam": m.beam, "nu_eff": m.nu_eff,
                "mesh": {k: jobs[k] for k in ("n_nodes", "n_elems", "cluster_a", "cluster_m0")},
                "files": sorted(str(p) for p in out.glob("*.inp"))})
    if not ctx.run_external:
        res["reason"] = "external tools disabled (ctx.run_external=False)"
        return res
    if not find_ccx():
        res["reason"] = "ccx (CalculiX) not installed"
        return res
    res["solver"] = ccx_version()
    ok, msg = run_ccx(jobs["static"], out)
    if not ok:
        res["reason"] = msg
        return res
    u = parse_displacements(out / f"{jobs['static']}.dat")
    if jobs["ref"] not in u:
        res["reason"] = "rigid-body node displacement not found in the .dat file"
        return res
    res["delta_tip"] = float(u[jobs["ref"]][2])
    ok, msg = run_ccx(jobs["modal"], out)
    if not ok:
        res["reason"] = msg
        return res
    fr = parse_eigenfrequencies(out / f"{jobs['modal']}.dat")
    res["freqs"] = fr
    res["f1"] = fr[0] if fr else None
    res["ran"] = True
    res["seconds"] = round(time.time() - t0, 1)
    res["reason"] = "ok"
    return res
