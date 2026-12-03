"""FEA driver for M4 (PLAN 4f): CalculiX models of the chosen truss arm.

Two models of the same arm, both built from the M4 record ``state["truss"]`` (arm frame: x along the arm
from the root, z up; SI units):

truss   pin-jointed: one T3D2 element per member, area A.  Same nodes, EA, supports, loads and lumped
        masses as the direct stiffness method of truss.py, so it must reproduce the DSM tip deflection and
        frequencies; it verifies the solver chain (geometry, units, load and mass bookkeeping).
frame   rigid-jointed: B32R beams, each member cut into ``n_sub`` elements; CalculiX joins the beams that
        meet at a node rigidly.  Real sections: rod -> CIRC; strip -> RECT (deep x thin, the deep axis turned
        as in m3_aero.truss_aero.deep_direction); airfoil -> RECT with the same area and weak-axis I (so the
        strong-axis I is that of the rectangle, not of the NACA section).  Shows what the bonded joints add
        to the pin-jointed design model (expected: stiffer, higher f1).

Both models: the three root nodes pinned (translations fixed, as in the DSM); the R8 case (k_dyn T_max
shared by the two tip top nodes, no torque); the modal step carries the DSM's lumped masses as *MASS
elements (joint masses + half of each member + the tip mass shared by the two tip top nodes) and the
members are given a negligible density, so the DSM and both CalculiX models carry the same mass.  The
CalculiX material is isotropic (G = E / 2(1 + nu)); a pultruded rod's real shear modulus is lower, which
only matters for the frame model's torsion.

The decks are rendered from ``fea/templates/truss_*.inp.j2`` plus a generated mesh include; never edit
them by hand.  This module only returns numbers; M4 and M8 compare them with the DSM.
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

from . import truss as tr

MASS_DENSITY_FACTOR = 1e-9   # member density in CalculiX, relative to the real one (mass is lumped instead)
OPTION_MATERIAL = {"A": "truss_strip", "B": "truss_printed", "C": "truss_rod"}


# ---------------------------------------------------------------------------
# model from the M4 record
# ---------------------------------------------------------------------------
@dataclass
class ArmModel:
    nodes: np.ndarray            # (N, 3) [m]
    members: np.ndarray          # (M, 2) node indices
    sections: list[dict]         # kind, A, I_min, deep, thin
    E: float
    nu: float
    rho: float                   # member density (real, for the record)
    node_mass: np.ndarray        # joint masses [kg]
    m_tip: float                 # motor + prop + pod [kg]
    F: float                     # k_dyn T_max [N]
    root: np.ndarray             # pinned node indices
    tip_top: np.ndarray          # the two tip top-chord nodes

    @property
    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]], axis=1)

    def loads(self) -> np.ndarray:
        """R8: k_dyn T_max upward, half on each tip top node (truss.thrust_loads with Q = 0)."""
        P = np.zeros_like(self.nodes)
        P[self.tip_top, 2] = self.F / len(self.tip_top)
        return P

    def lumped_masses(self) -> np.ndarray:
        """Joint masses + half of each member + the tip mass on the tip top nodes (as truss.size)."""
        m = np.asarray(self.node_mass, float).copy()
        m_mem = self.rho * np.array([s["A"] for s in self.sections]) * self.lengths
        np.add.at(m, self.members[:, 0], m_mem / 2.0)
        np.add.at(m, self.members[:, 1], m_mem / 2.0)
        m[self.tip_top] += self.m_tip / len(self.tip_top)
        return m


def tip_mass(state, n_rotors: int) -> float:
    """Tip mass of the DSM model: the record's own value when M4 stores it, else motor + prop + one pod."""
    rec = state["truss"]
    if rec.get("m_tip") is not None:
        return float(rec["m_tip"])
    g = lambda k: float(state.get(k, 0.0) or 0.0)
    return g("motor_mass") + g("prop_mass") + g("m_motor_pods") / n_rotors


def arm_model(state, ctx) -> ArmModel:
    rec = state["truss"]
    nodes = np.asarray(rec["nodes"], float)
    members = np.asarray(rec["members"], int)
    n = int(rec["n_bays"])
    root = np.flatnonzero(np.isclose(nodes[:, 0], 0.0, atol=1e-12))
    if len(root) != 3:
        raise ValueError(f"expected 3 root nodes at x = 0, found {len(root)}")
    mats = ctx.mats.materials
    asg = ctx.mats.assignments.get(OPTION_MATERIAL.get(str(rec.get("key", "")), ""), None)
    nu = float(mats[asg].nu) if asg in mats else 0.3
    return ArmModel(nodes=nodes, members=members, sections=list(rec["sections"]), E=float(rec["E"]), nu=nu,
                    rho=float(rec["rho_member"]), node_mass=np.asarray(rec["node_mass"], float),
                    m_tip=tip_mass(state, ctx.di.n_rotors), F=ctx.di.k_dyn * float(state["T_max"]), root=root,
                    tip_top=np.array([3 * n + tr.TOP_P, 3 * n + tr.TOP_M]))


def dsm_reference(m: ArmModel, n_modes: int = 6) -> dict:
    """The direct-stiffness numbers for exactly the inputs given to CalculiX."""
    EA = m.E * np.array([s["A"] for s in m.sections])
    U, N, _ = tr.solve_static(m.nodes, m.members, EA, m.root, m.loads())
    fr, _ = tr.modal(m.nodes, m.members, EA, m.root, m.lumped_masses(), n_modes)
    return {"delta_tip": float(abs(U[m.tip_top, 2].mean())), "f1": float(fr[0]), "freqs": fr.tolist(),
            "N": N.tolist()}


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------
def deep_direction(axis: np.ndarray) -> np.ndarray:
    """Unit normal to the member axis, as close to +z as possible (+x for a vertical member); same rule as
    m3_aero.truss_aero.deep_direction."""
    a = axis / np.linalg.norm(axis)
    for ref in (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])):
        d = ref - np.dot(ref, a) * a
        if np.linalg.norm(d) > 1e-9:
            return d / np.linalg.norm(d)
    raise ValueError("degenerate member axis")


def beam_section(sec: dict) -> tuple[str, list[float]]:
    """CalculiX *BEAM SECTION type and dimensions (1-direction = deep direction).

    rod      CIRC, given as the DIAMETER d: CalculiX 2.21 takes the CIRC value as the full section size in the
             1- and 2-directions, like RECT's thicknesses (a single B32R cantilever reproduces EA/L and
             P L^3 / 3 EI only with d; with d/2 it is 4x too soft axially; tests/test_fea_cfd.py pins this)
    strip    RECT, deep x thin
    airfoil  RECT with the airfoil's area A and weak-axis I: thin b = sqrt(12 I / A), deep a = A / b
    """
    if sec["kind"] == "rod":
        return "CIRC", [sec["deep"]]
    if sec["kind"] == "strip":
        return "RECT", [sec["deep"], sec["thin"]]
    if sec["kind"] == "airfoil":
        b = (12.0 * sec["I_min"] / sec["A"]) ** 0.5
        return "RECT", [sec["A"] / b, b]
    raise ValueError(sec["kind"])


# ---------------------------------------------------------------------------
# decks
# ---------------------------------------------------------------------------
def _f(x: float) -> str:
    return f"{x:.9e}"


def _id_lines(ids, per_line: int = 16) -> str:
    ids = list(map(int, ids))
    return "\n".join(", ".join(str(v) for v in ids[i:i + per_line]) for i in range(0, len(ids), per_line))


def _mass_lines(m: np.ndarray, first_elem: int) -> list[str]:
    lines = []
    for k, (i, mi) in enumerate((i, mi) for i, mi in enumerate(m) if mi > 0.0):
        e = first_elem + k
        lines += ["*ELEMENT, TYPE=MASS, ELSET=EMS%d" % e, f"{e}, {i + 1}", "*MASS, ELSET=EMS%d" % e, _f(mi)]
    return lines


def write_truss_mesh(m: ArmModel, path: Path) -> Path:
    """Pin-jointed model: nodes, one T3D2 per member (own ELSET and area), node sets, lumped masses."""
    lines = ["** KESTREL-B truss arm, pin-jointed (generated by kestrel/m4_structure/fea.py; do not edit)",
             "*NODE, NSET=NALL"]
    lines += [f"{i + 1}, {_f(p[0])}, {_f(p[1])}, {_f(p[2])}" for i, p in enumerate(m.nodes)]
    for i, (a, b) in enumerate(m.members):
        lines += [f"*ELEMENT, TYPE=T3D2, ELSET=EM{i + 1}", f"{i + 1}, {a + 1}, {b + 1}"]
    lines += ["*ELSET, ELSET=EALL", _id_lines(range(1, len(m.members) + 1))]
    for i, s in enumerate(m.sections):
        lines += [f"*SOLID SECTION, ELSET=EM{i + 1}, MATERIAL=ROD", _f(s["A"])]
    lines += ["*NSET, NSET=NROOT", _id_lines(m.root + 1), "*NSET, NSET=NTIP", _id_lines(m.tip_top + 1)]
    lines += _mass_lines(m.lumped_masses(), len(m.members) + 1)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_frame_mesh(m: ArmModel, path: Path, n_sub: int = 4) -> Path:
    """Rigid-jointed model: each member cut into n_sub B32R elements (three nodes, the middle one second)
    with its real section and its own ELSET.  Quadratic beams: CalculiX 2.21 expands a circular section
    only for B32/B32R."""
    N = len(m.nodes)
    lines = ["** KESTREL-B truss arm, rigid-jointed frame (generated by kestrel/m4_structure/fea.py; do not edit)",
             "*NODE, NSET=NALL"]
    lines += [f"{i + 1}, {_f(p[0])}, {_f(p[1])}, {_f(p[2])}" for i, p in enumerate(m.nodes)]
    nid, eid = N, 0
    elem_blocks, sec_blocks = [], []
    for i, (a, b) in enumerate(m.members):
        pa, pb = m.nodes[a], m.nodes[b]
        chain = [a + 1]
        for k in range(1, 2 * n_sub):
            nid += 1
            p = pa + (pb - pa) * k / (2 * n_sub)
            lines.append(f"{nid}, {_f(p[0])}, {_f(p[1])}, {_f(p[2])}")
            chain.append(nid)
        chain.append(b + 1)
        elem_blocks.append(f"*ELEMENT, TYPE=B32R, ELSET=EM{i + 1}")
        for k in range(n_sub):
            eid += 1
            elem_blocks.append(f"{eid}, {chain[2 * k]}, {chain[2 * k + 1]}, {chain[2 * k + 2]}")
        kind, dims = beam_section(m.sections[i])
        n1 = deep_direction(pb - pa)
        sec_blocks += [f"*BEAM SECTION, ELSET=EM{i + 1}, MATERIAL=ROD, SECTION={kind}",
                       ", ".join(_f(v) for v in dims), ", ".join(_f(v) for v in n1)]
    lines += elem_blocks
    lines += ["*ELSET, ELSET=EALL", _id_lines(range(1, eid + 1))]
    lines += sec_blocks
    lines += ["*NSET, NSET=NROOT", _id_lines(m.root + 1), "*NSET, NSET=NTIP", _id_lines(m.tip_top + 1)]
    lines += _mass_lines(np.concatenate([m.lumped_masses(), np.zeros(nid - N)]), eid + 1)
    path.write_text("\n".join(lines) + "\n")
    return path


def _render(name: str, **kw) -> str:
    env = Environment(loader=FileSystemLoader(str(paths.FEA_TEMPLATES)), undefined=StrictUndefined,
                      keep_trailing_newline=True)
    return env.get_template(name).render(**kw)


def write_decks(m: ArmModel, out_dir: Path, iteration: int = 0, n_sub: int = 4, n_modes: int = 6) -> dict:
    """Mesh includes and the static / modal decks of both models; returns the job names per model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_truss_mesh(m, out_dir / "truss_mesh.inp")
    write_frame_mesh(m, out_dir / "frame_mesh.inp", n_sub)
    loads = m.loads()
    cloads = [(int(i) + 1, _f(loads[i, 2])) for i in m.tip_top]
    common = dict(iteration=iteration, E=_f(m.E), nu=f"{m.nu:.4f}", rho=_f(m.rho * MASS_DENSITY_FACTOR),
                  F=_f(m.F), m_tip=_f(m.m_tip), cloads=cloads, n_modes=n_modes)
    jobs = {}
    for model, desc in (("truss", "pin-jointed, T3D2 truss elements"),
                        ("frame", f"rigid-jointed, B32R beams ({n_sub} per member)")):
        kw = dict(common, model=model, description=desc, mesh_file=f"{model}_mesh.inp")
        (out_dir / f"{model}_static.inp").write_text(_render("truss_static.inp.j2", **kw))
        (out_dir / f"{model}_modal.inp").write_text(_render("truss_modal.inp.j2", **kw))
        jobs[model] = (f"{model}_static", f"{model}_modal")
    return jobs


# ---------------------------------------------------------------------------
# solver and parsers
# ---------------------------------------------------------------------------
def find_ccx() -> str | None:
    for cand in (os.environ.get("KESTREL_CCX"), "ccx", "ccx_2.21", "calculix"):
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
def run_truss_fea(state, ctx, out_dir: Path | None = None, n_sub: int | None = None) -> dict:
    """Pin-jointed and rigid-jointed CalculiX runs of the chosen arm.

    Returns {'ran', 'solver', 'truss': {delta_tip, f1, freqs}, 'frame': {...}, 'delta_tip', 'f1' (frame
    values), 'dsm': the DSM on the same inputs, 'truss_vs_dsm': ratios, 'm_tip', 'F', 'reason', 'files'}.
    """
    t0 = time.time()
    res: dict = {"ran": False, "delta_tip": None, "f1": None, "reason": ""}
    try:
        m = arm_model(state, ctx)
    except (KeyError, ValueError) as exc:
        res["reason"] = f"cannot build the arm model: {exc}"
        return res
    out = Path(out_dir or paths.FEA_RESULTS / "truss")
    n_sub = n_sub or (2 if ctx.fast else 4)
    jobs = write_decks(m, out, getattr(state, "iteration", 0), n_sub)
    ref = dsm_reference(m)
    res.update({"m_tip": m.m_tip, "F": m.F, "n_sub": n_sub, "dsm": {k: ref[k] for k in ("delta_tip", "f1", "freqs")},
                "files": sorted(str(p) for p in out.glob("*.inp"))})
    if not ctx.run_external:
        res["reason"] = "external tools disabled (ctx.run_external=False)"
        return res
    if not find_ccx():
        res["reason"] = "ccx (CalculiX) not installed"
        return res
    res["solver"] = ccx_version()
    tip_ids = [int(i) + 1 for i in m.tip_top]
    for model, (j_static, j_modal) in jobs.items():
        r: dict = {"delta_tip": None, "f1": None, "freqs": []}
        ok, msg = run_ccx(j_static, out)
        if not ok:
            res["reason"] = msg
            return res
        u = parse_displacements(out / f"{j_static}.dat")
        if all(i in u for i in tip_ids):
            r["delta_tip"] = float(abs(np.mean([u[i][2] for i in tip_ids])))
        ok, msg = run_ccx(j_modal, out)
        if not ok:
            res["reason"] = msg
            return res
        fr = parse_eigenfrequencies(out / f"{j_modal}.dat")
        r["freqs"] = fr
        r["f1"] = fr[0] if fr else None
        res[model] = r
    t, f = res["truss"], res["frame"]
    if t["delta_tip"] is None or f["delta_tip"] is None:
        res["reason"] = "tip displacements not found in the .dat files"
        return res
    res["truss_vs_dsm"] = {"delta": t["delta_tip"] / ref["delta_tip"],
                           "f1": (t["f1"] / ref["f1"]) if t["f1"] else None}
    res["frame_vs_dsm"] = {"delta": f["delta_tip"] / ref["delta_tip"],
                           "f1": (f["f1"] / ref["f1"]) if f["f1"] else None}
    res["delta_tip"], res["f1"] = f["delta_tip"], f["f1"]
    res["ran"] = True
    res["seconds"] = round(time.time() - t0, 1)
    res["reason"] = "ok"
    return res
