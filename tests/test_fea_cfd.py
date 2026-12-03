"""FEA (CalculiX) and CFD (OpenFOAM) drivers: decks and cases are complete; solver runs only when installed."""

import json
import math
import os

import numpy as np
import pytest

from kestrel.core.context import Context
from kestrel.core.reference_state import reference_state
from kestrel.m3_aero import cfd
from kestrel.m4_structure import fea
from kestrel.m7_cad import mesh as M


@pytest.fixture(scope="module")
def ctx():
    return Context.default(verbose=False, plots=False, run_external=True, fast=True)


@pytest.fixture(scope="module")
def st():
    return reference_state()


# --- FEA ---------------------------------------------------------------------
def test_arm_mesh_is_valid():
    do, wall, L = 0.018, 0.001, 0.2
    m = fea.arm_mesh(do, wall, L, n_theta=24, n_r=2, n_x=10)
    assert len(m.nodes) == 24 * 3 * 11
    assert len(m.elements) == 24 * 2 * 10
    X = m.nodes[m.elements - 1]                      # (E, 8, 3)
    jac = np.einsum("ij,ij->i", np.cross(X[:, 1] - X[:, 0], X[:, 3] - X[:, 0]), X[:, 4] - X[:, 0])
    assert np.all(jac > 0), "C3D8 node order must give a positive Jacobian"
    assert np.allclose(m.nodes[m.root - 1, 0], 0.0) and np.allclose(m.nodes[m.tip - 1, 0], L)
    r = np.hypot(m.nodes[:, 1], m.nodes[:, 2])
    assert r.min() == pytest.approx(do / 2 - wall) and r.max() == pytest.approx(do / 2)


def test_fea_decks_render(st, ctx, tmp_path):
    info = fea.write_arm_decks(st, ctx, out_dir=tmp_path)
    static = (tmp_path / "arm_static.inp").read_text()
    modal = (tmp_path / "arm_modal.inp").read_text()
    for txt in (static, modal):
        assert "{{" not in txt and "{%" not in txt
        assert "*INCLUDE, INPUT=arm_mesh.inp" in txt and "*RIGID BODY" in txt
    assert "*STATIC" in static and "*CLOAD" in static
    assert "*FREQUENCY" in modal and "*MASS" in modal
    assert info["F"] == pytest.approx(ctx.di.k_dyn * st["T_max"])
    assert f"{info['F']:.6e}" in static
    mesh_txt = (tmp_path / "arm_mesh.inp").read_text()
    for s in ("*NODE, NSET=NALL", "*ELEMENT, TYPE=C3D8I", "NSET=NROOT", "NSET=NTIP", "ELSET=EROOT"):
        assert s in mesh_txt


def test_fea_skips_cleanly_without_external(st, tmp_path):
    c = Context.default(verbose=False, plots=False, run_external=False, fast=True)
    r = fea.run_arm_fea(st, c, out_dir=tmp_path)
    assert r["ran"] is False and r["delta_tip"] is None and r["f1"] is None
    assert "disabled" in r["reason"]


@pytest.mark.external
def test_fea_matches_beam_theory(st, ctx, tmp_path):
    if fea.find_ccx() is None:
        pytest.skip("CalculiX (ccx) not installed")
    r = fea.run_arm_fea(st, ctx, out_dir=tmp_path)
    assert r["ran"], r["reason"]
    mat = ctx.mats.materials[ctx.mats.assignments["arm_tube"]]
    b = fea.beam_reference(mat.E, r["F"], st["L_arm"], st["tube_do"], st["tube_wall"], r["m_tip"], mat.rho)
    assert r["delta_tip"] == pytest.approx(b["delta_tip"], rel=0.15)
    assert r["sigma_max"] == pytest.approx(b["sigma_max"], rel=0.15)
    assert r["f1"] == pytest.approx(b["f1"], rel=0.15)


# --- CFD ---------------------------------------------------------------------
COMMON = ["Allrun", "case.json", "system/blockMeshDict", "system/snappyHexMeshDict", "system/surfaceFeatureExtractDict",
          "system/meshQualityDict", "system/decomposeParDict", "system/controlDict", "system/fvSchemes",
          "system/fvSolution", "constant/transportProperties", "constant/turbulenceProperties",
          "0.orig/U", "0.orig/p", "0.orig/k", "0.orig/omega", "0.orig/nut"]


@pytest.mark.parametrize("case", [1, 2, 3])
def test_cfd_case_directory_complete(st, ctx, tmp_path, case):
    d = cfd.write_case(st, ctx, case, "coarse", root=tmp_path)
    extra = ["system/topoSetDict", "system/fvOptions"] if case == 3 else []
    for f in COMMON + extra:
        assert (d / f).is_file(), f
        txt = (d / f).read_text()
        assert "{{" not in txt and "{%" not in txt, f
    assert os.access(d / "Allrun", os.X_OK)
    info = json.loads((d / "case.json").read_text())
    for name in info["patches"]:
        stl = d / "constant" / "triSurface" / f"{name}.stl"
        assert stl.is_file()
        m = M.read_stl(stl, scale=1.0)
        assert len(m.faces) > 0 and m.volume > 0
        assert name in (d / "system" / "snappyHexMeshDict").read_text()
    assert info["n_iter"] > 0 and all(c > 0 for c in info["cells_background"])
    if case == 1:
        assert info["V"] == pytest.approx(ctx.di.cruise_speed)
        cp = st["canopy_params"]
        assert info["A_ref"] == pytest.approx(math.pi * cp["W"] * cp["H"] / 4)
    if case == 2:
        assert info["V"] > info["v_i_mean"] > 0          # slipstream speed below the disk
    if case == 3:
        assert info["write_only"] is True and len(info["disks"]) == ctx.di.n_rotors


def test_cfd_rewrite_clears_stale_solver_output(st, ctx, tmp_path):
    # Allrun starts from latestTime: a time directory left by an earlier run would make snappyHexMesh
    # write the snapped mesh there and simpleFoam start at endTime, so a rewrite must clear them.
    d = cfd.write_case(st, ctx, 2, "coarse", root=tmp_path)
    stale = [d / "2000" / "U", d / "processor0" / "2000" / "U", d / "constant" / "polyMesh" / "boundary",
             d / "postProcessing" / "forces" / "0" / "force.dat", d / "log.simpleFoam", d / "results.json"]
    for f in stale:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("stale")
    d2 = cfd.write_case(st, ctx, 2, "coarse", root=tmp_path)
    assert d2 == d
    for f in stale:
        assert not f.exists(), f
    assert not any(p.name.startswith("processor") for p in d.iterdir())
    assert cfd.latest_time_dirs(d) == []
    for f in COMMON:
        assert (d / f).is_file(), f


def test_cfd_clear_refuses_a_foreign_directory(tmp_path):
    (tmp_path / "notes.txt").write_text("keep")
    with pytest.raises(ValueError):
        cfd.clear_case(tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "keep"


def test_cfd_levels_refine(st, ctx, tmp_path):
    h = [json.loads((cfd.write_case(st, ctx, 1, lv, root=tmp_path) / "case.json").read_text())["h0"]
         for lv in ("coarse", "medium", "fine")]
    assert h[0] > h[1] > h[2]
    assert h[0] / h[1] == pytest.approx(1.5, rel=1e-6) and h[1] / h[2] == pytest.approx(1.5, rel=1e-6)


def test_cfd_never_fabricates(st, tmp_path):
    c = Context.default(verbose=False, plots=False, run_external=False, fast=True)
    d = cfd.write_case(st, c, 2, "coarse", root=tmp_path)
    r = cfd.run_case(d, c)
    assert r["ran"] is False and r["CD"] is None and r["force"] is None
    d3 = cfd.write_case(st, c, 3, "coarse", root=tmp_path)
    c2 = Context.default(verbose=False, plots=False, run_external=True, fast=True)
    r3 = cfd.run_case(d3, c2)
    assert r3["ran"] is False and "write-only" in r3["reason"]


def test_face_geometry_unit_square():
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    S, C = cfd.face_geometry(pts, [np.array([0, 1, 2, 3])])
    assert S[0] == pytest.approx([0, 0, 1])
    assert C[0] == pytest.approx([0.5, 0.5, 0])


@pytest.mark.external
@pytest.mark.slow
def test_cfd_case2_runs(st, ctx, tmp_path):
    ok, why = cfd.openfoam_available()
    if not ok:
        pytest.skip(why)
    d = cfd.write_case(st, ctx, 2, "coarse", root=tmp_path)    # ctx.fast: short run
    r = cfd.run_case(d, ctx)
    assert r["ran"], r["reason"]
    assert r["cells"] > 1000 and r["mesh_ok"]
    assert r["force"][2] < 0                                  # download on the arm
    assert r["CD"] > 0 and r["force_per_m"] > 0
