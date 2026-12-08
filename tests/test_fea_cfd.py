"""FEA (CalculiX) and CFD (OpenFOAM) drivers: decks and cases are complete; solver runs only when installed."""

import json
import math
import os

import numpy as np
import pytest

from kestrel.core.context import Context
from kestrel.core.reference_state import reference_state
from kestrel.m1_mass.layout import layout
from kestrel.m3_aero import arm_aero as aa
from kestrel.m3_aero import cfd
from kestrel.m4_structure import fea
from kestrel.m7_cad import mesh as M


@pytest.fixture(scope="module")
def ctx():
    return Context.default(verbose=False, plots=False, run_external=True, fast=True)


@pytest.fixture(scope="module")
def st():
    return reference_state()


def _poly_area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


# --- FEA ---------------------------------------------------------------------
def test_blade_model_from_record(st, ctx):
    m = fea.blade_model(st, ctx)
    arm = st["arm"]
    assert m.stations == pytest.approx(arm["stations"]) and m.chord == pytest.approx(arm["chord"])
    assert (m.tc, m.t, m.E, m.G) == (arm["tc"], arm["t_wall"], arm["E"], arm["G"])
    assert m.F == pytest.approx(arm["F_R8"]) and m.m_tip == pytest.approx(arm["m_tip"])
    # the isotropic shell keeps the laminate's G: nu = E / (2 G) - 1
    assert m.nu_eff == pytest.approx(arm["E"] / (2 * arm["G"]) - 1)
    assert m.beam["delta_tip"] == pytest.approx(arm["delta_tip"]) and m.beam["f1"] == pytest.approx(arm["modes"][0][0])


def test_unit_contour():
    U = fea.unit_contour(0.20)
    assert len(U) == 2 * (fea.N_HALF - 1)
    assert _poly_area(U) > 0                                     # counter-clockwise
    assert U[0] == pytest.approx([0.0, 0.0]) and U[:, 0].max() == pytest.approx(1.0)
    # closed NACA 0020: thickness 20 % of the chord, polygon area 0.68088 t c (17 stations: within 3 %)
    assert np.ptp(U[:, 1]) <= 0.20 + 1e-12 and np.ptp(U[:, 1]) > 0.19
    assert _poly_area(U) == pytest.approx(0.68088 * 0.20, rel=0.03)


def test_offset_inward_square():
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    # every edge moves in by 0.1: a 0.8 square
    assert fea.offset_inward(sq, 0.1) == pytest.approx(np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]))


def test_shell_mesh(st, ctx):
    m = fea.blade_model(st, ctx)
    g = fea.mesh(m)
    nc, ns = 2 * (fea.N_HALF - 1), len(m.stations)
    assert g["nc"] == nc and len(g["nodes"]) == nc * ns and len(g["elems"]) == nc * (ns - 1)
    assert g["root"].tolist() == list(range(1, nc + 1))
    assert np.allclose(g["nodes"][g["root"] - 1, 0], 0.0) and np.allclose(g["nodes"][g["tip"] - 1, 0], m.stations[-1])
    # mid-surface at the root: inside the outer contour by half the wall, chord pointing down from z = 0
    root = g["nodes"][g["root"] - 1]
    assert root[:, 2].max() < 0 and -root[:, 2].min() < m.chord[0]
    assert np.ptp(root[:, 1]) < m.tc * m.chord[0]


def test_mass_cluster_hand_calc():
    # m = 0.1 kg, I_h = 2e-5, I_v = 3e-5 kg m^2, arm a = 20 mm:
    # p_x = p_y = I_v / (4 a^2) = 0.01875, p_z = I_h / (2 a^2) - p_x = 0.00625, m0 = 0.1 - 2 (2 p_x + p_z) = 0.0125
    m0, pts, a = fea.mass_cluster(0.1, 2e-5, 3e-5, a=0.02)
    assert m0 == pytest.approx(0.0125) and a == 0.02
    assert sorted(p for _, p in pts) == pytest.approx([0.00625] * 2 + [0.01875] * 4)
    assert m0 + sum(p for _, p in pts) == pytest.approx(0.1)
    # the cluster reproduces the inertias: I_z = sum p (x^2 + y^2), I_x = sum p (y^2 + z^2)
    assert sum(p * (e[0] ** 2 + e[1] ** 2) for e, p in pts) == pytest.approx(3e-5)
    assert sum(p * (e[1] ** 2 + e[2] ** 2) for e, p in pts) == pytest.approx(2e-5)
    with pytest.raises(ValueError):
        fea.mass_cluster(0.1, 1e-5, 3e-5, a=0.02)                 # I_h < I_v / 2


def test_blade_decks_render(st, ctx, tmp_path):
    m = fea.blade_model(st, ctx)
    jobs = fea.write_decks(m, tmp_path, iteration=3, author="A. Designer")
    assert (jobs["static"], jobs["modal"]) == ("blade_static", "blade_modal")
    msh = (tmp_path / "blade_mesh.inp").read_text()
    assert msh.count("\n") > jobs["n_nodes"] and "TYPE=S4, ELSET=EBLADE" in msh
    for tag in ("NSET=NROOT", "NSET=NTIP", "NSET=NREF"):
        assert tag in msh
    lines = msh.splitlines()
    masses = [float(lines[i + 1]) for i, ln in enumerate(lines) if ln.startswith("*MASS,")]
    assert sum(masses) == pytest.approx(m.m_tip, rel=1e-8)
    for name in ("blade_static.inp", "blade_modal.inp"):
        txt = (tmp_path / name).read_text()
        assert "{{" not in txt and "{%" not in txt
        assert "** by A. Designer" in txt and "(iteration 3)" in txt
        assert "*INCLUDE, INPUT=blade_mesh.inp" in txt and "NROOT, 1, 6" in txt
        assert f"*RIGID BODY, NSET=NTIP, REF NODE={jobs['ref']}" in txt
    static = (tmp_path / "blade_static.inp").read_text()
    cl = static.split("*CLOAD")[1].splitlines()[1].split(",")
    assert int(cl[0]) == jobs["ref"] and int(cl[1]) == 3 and float(cl[2]) == pytest.approx(m.F, rel=1e-8)
    assert "*FREQUENCY" in (tmp_path / "blade_modal.inp").read_text()


DAT_STATIC = """
                        S T E P       1


                                INCREMENT     1


 displacements (vx,vy,vz) for set NTIP and time  0.1000000E+01

        13 -1.543933E-05 -6.098762E-06  2.358769E-04
        14 -1.476646E-05 -5.754096E-06  2.314354E-04
"""

DAT_MODAL = """
                        S T E P       1


     E I G E N V A L U E   O U T P U T

 MODE NO    EIGENVALUE                       FREQUENCY
                                     REAL PART            IMAGINARY PART
                           (RAD/TIME)      (CYCLES/TIME     (RAD/TIME)

      1   0.1198174E+07   0.1094611E+04   0.1742128E+03   0.0000000E+00
      2   0.1352368E+07   0.1162914E+04   0.1850835E+03   0.0000000E+00

     P A R T I C I P A T I O N   F A C T O R S

MODE NO.   X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION

      1   0.3087724E-02   0.3423615E+00  -0.7733229E-01   0.5434501E-03   0.1657199E-01   0.7382217E-01
"""


def test_ccx_parsers(tmp_path):
    (tmp_path / "s.dat").write_text(DAT_STATIC)
    (tmp_path / "m.dat").write_text(DAT_MODAL)
    u = fea.parse_displacements(tmp_path / "s.dat")
    assert sorted(u) == [13, 14] and u[13][2] == pytest.approx(2.358769e-4)
    assert fea.parse_eigenfrequencies(tmp_path / "m.dat") == pytest.approx([174.2128, 185.0835])
    (tmp_path / "e.dat").write_text("nothing here\n")
    assert fea.parse_displacements(tmp_path / "e.dat") == {} and fea.parse_eigenfrequencies(tmp_path / "e.dat") == []


def test_ccx_parsers(tmp_path):
    (tmp_path / "s.dat").write_text(DAT_STATIC)
    (tmp_path / "m.dat").write_text(DAT_MODAL)
    u = fea.parse_displacements(tmp_path / "s.dat")
    assert sorted(u) == [13, 14] and u[13][2] == pytest.approx(2.358769e-4)
    assert fea.parse_eigenfrequencies(tmp_path / "m.dat") == pytest.approx([174.2128, 185.0835])
    (tmp_path / "e.dat").write_text("nothing here\n")
    assert fea.parse_displacements(tmp_path / "e.dat") == {} and fea.parse_eigenfrequencies(tmp_path / "e.dat") == []


def test_fea_skips_cleanly_without_external(st, tmp_path):
    c = Context.default(verbose=False, plots=False, run_external=False, fast=True)
    r = fea.run_blade_fea(st, c, out_dir=tmp_path)
    assert r["ran"] is False and r["delta_tip"] is None and r["f1"] is None
    assert "disabled" in r["reason"]
    for f in ("blade_mesh.inp", "blade_static.inp", "blade_modal.inp"):
        assert (tmp_path / f).is_file(), f
    assert r["beam"]["delta_tip"] > 0 and r["beam"]["f1"] > 0          # the beam reference is always there


@pytest.mark.external
def test_blade_fea_runs(st, ctx, tmp_path):
    """The shell model runs and gives an upward tip deflection and a first frequency; how far they sit from the
    beam model is M8's cross-check (reported, never tuned)."""
    if fea.find_ccx() is None:
        pytest.skip("CalculiX (ccx) not installed")
    r = fea.run_blade_fea(st, ctx, out_dir=tmp_path)
    assert r["ran"], r["reason"]
    assert r["delta_tip"] > 0 and r["f1"] > 0 and len(r["freqs"]) >= 2
    assert all(b >= a for a, b in zip(r["freqs"], r["freqs"][1:]))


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
        assert info["A_ref"] == pytest.approx(st["body_frontal_area"]) and info["l_ref"] > 0
    if case == 2:
        gm = cfd.governing_segment(st, ctx)
        sec = gm["section"]
        assert info["member"] == gm["member"] and info["section"] == sec
        assert info["V"] == pytest.approx(gm["V_n_eff"]) and info["V"] > 0
        assert info["section_length"] == pytest.approx(sec["deep"], rel=1e-3)   # chord along the jet
        assert info["section_width"] == pytest.approx(sec["thin"], rel=5e-3)
        assert info["A_ref"] == pytest.approx(info["section_width"] * info["span"])
        assert info["cdl_model"] > 0 and info["D_member_model"] > 0 and info["L_wetted"] > 0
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


def test_blade_section_outline():
    """Outline in (u = chord, along the jet, leading edge up at +c/2; v = thickness): closed NACA 00xx."""
    o = cfd.blade_section_outline({"kind": "airfoil", "deep": 0.020, "thin": 0.003})
    area = _poly_area(o)
    assert area > 0                                                        # counter-clockwise
    assert np.ptp(o[:, 0]) == pytest.approx(0.020) and np.ptp(o[:, 1]) == pytest.approx(0.003, rel=2e-3)
    assert o[np.argmax(o[:, 0])] == pytest.approx([0.010, 0.0])           # leading edge up (into the jet)
    # closed-TE NACA 00xx (x^4 coefficient -0.1036, as M7): area = 10 t c (0.2969 * 2/3 - 0.1260/2 - 0.3516/3
    # + 0.2843/4 - 0.1036/5) = 0.68088 t c
    assert area == pytest.approx(0.68088 * 0.003 * 0.020, rel=3e-3)
    with pytest.raises(ValueError):
        cfd.blade_section_outline({"kind": "rod", "deep": 0.006, "thin": 0.006})


def test_governing_segment(st, ctx):
    """Without M3's per-segment download the segment is found by the same arm_aero.download call as M3."""
    from kestrel.m3_aero import arm_geometry

    lay = layout(st, ctx)
    nodes, mem, secs, L = arm_geometry(st, ctx, lay)
    prof = st["induced_velocity_profile"]
    D, per = aa.download(nodes, mem, secs, (L, 0.0), lay["z_rotor"], st["prop_D"] / 2, np.asarray(prof["r"]),
                         np.asarray(prof["v_i"]), ctx.env.rho, ctx.env.nu)
    gm = cfd.governing_segment(st, ctx)
    assert gm["member"] == int(np.argmax(per)) and gm["D_member_model"] == pytest.approx(per.max())
    assert gm["D_arm_model"] == pytest.approx(D)
    assert gm["section"]["kind"] == "airfoil" and 0 < gm["L_wetted"] <= gm["length"] + 1e-12
    assert 0.99 < gm["sin_phi"] <= 1.0                                    # the blade is (nearly) horizontal
    # M3's per-segment download picks the segment when it is in the state
    st2 = reference_state()
    fake = [0.0] * len(mem)
    fake[3] = 0.05
    st2.set("arm_download_segments", fake, "N", "test", "")
    st2.set("arm_download", 0.2, "N", "test", "")
    g2 = cfd.governing_segment(st2, ctx)
    assert g2["member"] == 3 and g2["D_member_model"] == 0.05 and g2["D_arm_model"] == 0.2


def test_cfd_case2_parse_from_force_file(st, ctx, tmp_path):
    d = cfd.write_case(st, ctx, 2, "coarse", root=tmp_path)
    info = json.loads((d / "case.json").read_text())
    f = d / "postProcessing" / "forces_total" / "0" / "force.dat"
    f.parent.mkdir(parents=True)
    Fz = -0.01
    f.write_text("# Time total_x total_y total_z\n" + "".join(f"{k} 0 0 {Fz}\n" for k in range(1, 11)))
    r = cfd.parse_results(d)
    q = 0.5 * info["rho"] * info["V"] ** 2
    assert r["force_per_m"] == pytest.approx(-Fz / info["span"])
    assert r["cdl_cfd"] == pytest.approx(-Fz / info["span"] / q)
    assert r["cdl_ratio"] == pytest.approx(r["cdl_cfd"] / info["cdl_model"])
    assert r["force_member"] == pytest.approx(r["force_per_m"] * info["L_wetted"] * info["sin_phi"])
    assert r["force_arm"] == pytest.approx(info["D_arm_model"] * r["force_member"] / info["D_member_model"])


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
    assert r["force"][2] < 0                                  # download on the member
    assert r["CD"] > 0 and r["force_per_m"] > 0 and r["cdl_cfd"] > 0 and r["force_member"] > 0
