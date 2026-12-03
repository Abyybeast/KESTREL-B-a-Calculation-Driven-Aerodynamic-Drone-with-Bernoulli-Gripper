"""FEA driver for M4 (PLAN 4f): CalculiX model of the arm tube.

The arm is meshed as the real tube (outer diameter, wall, free length L_arm) with
structured C3D8I hexahedra (incompatible modes, accurate in bending with one
element per wall layer).  The root is clamped; the tip face is tied by a rigid
body to a reference node at the motor axis, where the load case puts
k_dyn x T_max (vertical) and Q_max (torque about the arm axis).  A second deck
runs the modal analysis with motor + prop + pod as a point mass on the
reference node.

The decks are rendered from ``fea/templates/*.inp.j2``; never edit them by hand.
This module only returns numbers; M4 compares them with beam theory.
"""

from __future__ import annotations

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


@dataclass
class ArmMesh:
    nodes: np.ndarray          # (N, 3), ids 1..N
    elements: np.ndarray       # (E, 8) node ids
    root: np.ndarray           # node ids at x = 0
    tip: np.ndarray            # node ids at x = L
    root_elems: np.ndarray     # element ids in the first ring
    n_theta: int
    n_r: int
    n_x: int


def arm_mesh(do: float, wall: float, L: float, n_theta: int = 32, n_r: int = 2, n_x: int = 40) -> ArmMesh:
    """Structured hex mesh of a tube along +x; cross-section in (y, z)."""
    ro, ri = do / 2.0, do / 2.0 - wall
    r = np.linspace(ri, ro, n_r + 1)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    x = np.linspace(0.0, L, n_x + 1)
    K, J, I = np.meshgrid(np.arange(n_x + 1), np.arange(n_r + 1), np.arange(n_theta), indexing="ij")
    nodes = np.column_stack([x[K.ravel()], r[J.ravel()] * np.cos(th[I.ravel()]), r[J.ravel()] * np.sin(th[I.ravel()])])

    def nid(k, j, i):
        return 1 + (i % n_theta) + n_theta * (j + (n_r + 1) * k)

    elems = []
    for k in range(n_x):
        for j in range(n_r):
            for i in range(n_theta):
                bottom = [nid(k, j, i), nid(k, j + 1, i), nid(k, j + 1, i + 1), nid(k, j, i + 1)]
                top = [nid(k + 1, j, i), nid(k + 1, j + 1, i), nid(k + 1, j + 1, i + 1), nid(k + 1, j, i + 1)]
                elems.append(bottom + top)
    elems = np.asarray(elems, dtype=np.int64)
    root = np.array([nid(0, j, i) for j in range(n_r + 1) for i in range(n_theta)])
    tip = np.array([nid(n_x, j, i) for j in range(n_r + 1) for i in range(n_theta)])
    root_elems = np.arange(1, n_r * n_theta + 1)
    return ArmMesh(nodes, elems, root, tip, root_elems, n_theta, n_r, n_x)


def _id_lines(ids, per_line: int = 16) -> str:
    ids = list(map(int, ids))
    return "\n".join(", ".join(str(v) for v in ids[i:i + per_line]) for i in range(0, len(ids), per_line))


def write_mesh_file(m: ArmMesh, path: Path, ref_node: int, rot_node: int, L: float) -> Path:
    lines = ["** KESTREL-B arm mesh (generated)", "*NODE, NSET=NALL"]
    lines += [f"{i + 1}, {p[0]:.9e}, {p[1]:.9e}, {p[2]:.9e}" for i, p in enumerate(m.nodes)]
    lines += ["*NODE, NSET=NREF", f"{ref_node}, {L:.9e}, 0.0, 0.0", "*NODE, NSET=NROT", f"{rot_node}, {L:.9e}, 0.0, 0.0"]
    lines += ["*ELEMENT, TYPE=C3D8I, ELSET=EALL"]
    lines += [f"{e + 1}, " + ", ".join(str(int(v)) for v in row) for e, row in enumerate(m.elements)]
    lines += ["*NSET, NSET=NROOT", _id_lines(m.root), "*NSET, NSET=NTIP", _id_lines(m.tip),
              "*ELSET, ELSET=EROOT", _id_lines(m.root_elems)]
    path.write_text("\n".join(lines) + "\n")
    return path


def find_ccx() -> str | None:
    for cand in (os.environ.get("KESTREL_CCX"), "ccx", "ccx_2.21", "calculix"):
        if cand and shutil.which(cand):
            return shutil.which(cand)
    return None


def run_ccx(job: str, cwd: Path, timeout: float = 600.0) -> tuple[bool, str]:
    exe = find_ccx()
    if not exe:
        return False, "ccx (CalculiX) not found"
    env = dict(os.environ, OMP_NUM_THREADS=str(os.cpu_count() or 1))
    try:
        proc = subprocess.run([exe, "-i", job], cwd=str(cwd), capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return False, f"ccx timed out after {timeout:.0f} s"
    (cwd / f"{job}.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0 or "*ERROR" in proc.stdout:
        msg = [ln for ln in proc.stdout.splitlines() if "ERROR" in ln][:3]
        return False, f"ccx failed (exit {proc.returncode}): {' | '.join(msg)}"
    return True, "ok"


_NUM = r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?"


def parse_node_displacement(dat: Path, node: int) -> np.ndarray | None:
    txt = dat.read_text()
    m = list(re.finditer(rf"^\s*{node}\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$", txt, re.M))
    if not m:
        return None
    return np.array([float(m[-1].group(i)) for i in (1, 2, 3)])


def parse_element_stresses(dat: Path) -> np.ndarray:
    """Rows (sxx, syy, szz, sxy, sxz, syz) of the *EL PRINT block."""
    txt = dat.read_text()
    blk = txt.split("stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz)")
    if len(blk) < 2:
        return np.zeros((0, 6))
    rows = []
    for ln in blk[-1].splitlines()[1:]:
        parts = ln.split()
        if len(parts) == 8:
            try:
                rows.append([float(v) for v in parts[2:]])
            except ValueError:
                break
        elif rows and parts:
            break
    return np.asarray(rows)


def parse_eigenfrequencies(dat: Path) -> list[float]:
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


def von_mises(s: np.ndarray) -> np.ndarray:
    sxx, syy, szz, sxy, sxz, syz = s.T
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy**2 + sxz**2 + syz**2))


def tip_mass(state) -> tuple[float, str]:
    """Motor + prop + one motor pod, from design_state."""
    m = float(state.get("motor_mass", 0.0) or 0.0)
    m += float(state.get("prop_mass", 0.0) or 0.0)
    pod = (state.get("cad_parts_detail") or {}).get("motor_pod", {}).get("mass_each")
    if pod is None:
        pods = (state.get("cad_parts") or {}).get("motor_pods", {})
        pod = pods.get("mass", 0.0) / max(pods.get("count", 4), 1) if pods else 0.0
    m += float(pod or 0.0)
    return m, "motor_mass + prop_mass + motor pod (CAD)"


def _render(name: str, **kw) -> str:
    env = Environment(loader=FileSystemLoader(str(paths.FEA_TEMPLATES)), undefined=StrictUndefined,
                      keep_trailing_newline=True)
    return env.get_template(name).render(**kw)


def write_arm_decks(state, ctx, out_dir: Path | None = None, m_tip: float | None = None,
                    mesh_counts: tuple[int, int, int] | None = None) -> dict:
    """Render the static and modal decks for the current arm; returns paths and inputs."""
    out = Path(out_dir or paths.FEA_RESULTS / "arm")
    out.mkdir(parents=True, exist_ok=True)
    mat = ctx.mats.materials[ctx.mats.assignments["arm_tube"]]
    do, wall, L = float(state["tube_do"]), float(state["tube_wall"]), float(state["L_arm"])
    k_dyn = ctx.di.k_dyn
    F = k_dyn * float(state["T_max"])
    Q = float(state.get("Q_max", 0.0) or 0.0)
    nt, nr, nx = mesh_counts or ((24, 1, 24) if ctx.fast else (32, 2, 48))
    mesh = arm_mesh(do, wall, L, nt, nr, nx)
    n_nodes = len(mesh.nodes)
    ref, rot = n_nodes + 1, n_nodes + 2
    write_mesh_file(mesh, out / "arm_mesh.inp", ref, rot, L)
    if m_tip is None:
        m_tip, _ = tip_mass(state)
    common = dict(iteration=state.iteration, mesh_file="arm_mesh.inp", E=f"{mat.E:.6e}", nu=f"{mat.nu:.4f}",
                  rho=f"{mat.rho:.6e}", ref_node=ref, rot_node=rot, do=do, wall=wall, L=L)
    (out / "arm_static.inp").write_text(_render("arm_static.inp.j2", case_name="max thrust x k_dyn + Q_max",
                                                F_z=f"{F:.6e}", M_x=f"{Q:.6e}", **common))
    (out / "arm_modal.inp").write_text(_render("arm_modal.inp.j2", m_tip=f"{m_tip:.6e}", mass_elem=len(mesh.elements) + 1,
                                               n_modes=6, **common))
    return {"dir": out, "ref_node": ref, "F": F, "Q": Q, "m_tip": m_tip, "E": mat.E, "do": do, "wall": wall, "L": L,
            "mesh": (nt, nr, nx), "n_elements": len(mesh.elements)}


def run_arm_fea(state, ctx, m_tip: float | None = None, out_dir: Path | None = None,
                mesh_counts: tuple[int, int, int] | None = None) -> dict:
    """Static + modal CalculiX run of one arm.

    Returns {'ran', 'delta_tip' [m], 'sigma_max' [Pa, max |sxx| at the root], 'sigma_vm_max' [Pa],
    'f1' [Hz], 'freqs' [Hz], 'm_tip' [kg], 'reason', 'files'}.
    """
    t0 = time.time()
    res = {"ran": False, "delta_tip": None, "sigma_max": None, "sigma_vm_max": None, "f1": None, "freqs": [],
           "reason": ""}
    try:
        info = write_arm_decks(state, ctx, out_dir, m_tip, mesh_counts)
    except KeyError as exc:
        res["reason"] = f"missing design_state key: {exc}"
        return res
    res.update({"m_tip": info["m_tip"], "F": info["F"], "Q": info["Q"], "mesh": info["mesh"],
                "files": {"static": str(info["dir"] / "arm_static.inp"), "modal": str(info["dir"] / "arm_modal.inp")}})
    if not ctx.run_external:
        res["reason"] = "external tools disabled (ctx.run_external=False)"
        return res
    if not find_ccx():
        res["reason"] = "ccx (CalculiX) not installed"
        return res
    d = info["dir"]
    ok, msg = run_ccx("arm_static", d)
    if not ok:
        res["reason"] = msg
        return res
    u = parse_node_displacement(d / "arm_static.dat", info["ref_node"])
    s = parse_element_stresses(d / "arm_static.dat")
    if u is not None:
        res["delta_tip"] = float(abs(u[2]))
        res["u_tip"] = u.tolist()
    if len(s):
        res["sigma_max"] = float(np.abs(s[:, 0]).max())
        res["sigma_vm_max"] = float(von_mises(s).max())
    ok, msg = run_ccx("arm_modal", d)
    if ok:
        fr = parse_eigenfrequencies(d / "arm_modal.dat")
        res["freqs"] = fr
        res["f1"] = fr[0] if fr else None
    else:
        res["reason"] = "modal: " + msg
    res["ran"] = res["delta_tip"] is not None
    res["seconds"] = round(time.time() - t0, 1)
    if not res["reason"]:
        res["reason"] = "ok"
    return res


def beam_reference(E: float, F: float, L: float, do: float, wall: float, m_tip: float, rho: float) -> dict:
    """Euler-Bernoulli cantilever values for the same inputs (for tests and quick checks)."""
    di = do - 2 * wall
    I = np.pi / 64.0 * (do**4 - di**4)
    A = np.pi / 4.0 * (do**2 - di**2)
    delta = F * L**3 / (3 * E * I)
    sigma = F * L * (do / 2) / I
    mu = rho * A
    f1 = 1.0 / (2 * np.pi) * np.sqrt(3 * E * I / (L**3 * (m_tip + 0.2357 * mu * L)))
    return {"delta_tip": delta, "sigma_max": sigma, "f1": f1, "I": I}
