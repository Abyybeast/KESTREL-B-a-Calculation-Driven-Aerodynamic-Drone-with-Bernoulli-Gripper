"""FEA (CalculiX) and CFD (OpenFOAM) drivers: decks and cases are complete; solver runs only when installed."""

import json
import math
import os

import numpy as np
import pytest

from kestrel.core.context import Context
from kestrel.core.reference_state import reference_state
from kestrel.m3_aero import cfd
from kestrel.m3_aero import truss_aero as ta
from kestrel.m4_structure import fea
from kestrel.m4_structure import truss as tr
from kestrel.m7_cad import mesh as M


@pytest.fixture(scope="module")
def ctx():
    return Context.default(verbose=False, plots=False, run_external=True, fast=True)


@pytest.fixture(scope="module")
def st():
    return reference_state()


# --- FEA ---------------------------------------------------------------------
def _dsm_from_record(st, F, m_tip):
    """Pin-jointed DSM recomputed from the M4 record alone (independent of fea.py's bookkeeping)."""
    rec = st["truss"]
    nodes = np.asarray(rec["nodes"], float)
    members = np.asarray(rec["members"], int)
    A = np.array([s["A"] for s in rec["sections"]])
    L = np.linalg.norm(nodes[members[:, 1]] - nodes[members[:, 0]], axis=1)
    root = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
    n = int(rec["n_bays"])
    tip = [3 * n + tr.TOP_P, 3 * n + tr.TOP_M]
    P = np.zeros_like(nodes)
    P[tip, 2] = F / 2.0
    U, _, _ = tr.solve_static(nodes, members, float(rec["E"]) * A, root, P)
    m = np.asarray(rec["node_mass"], float).copy()
    m_mem = float(rec["rho_member"]) * A * L
    np.add.at(m, members[:, 0], m_mem / 2.0)
    np.add.at(m, members[:, 1], m_mem / 2.0)
    m[tip] += m_tip / 2.0
    fr, _ = tr.modal(nodes, members, float(rec["E"]) * A, root, m, 6)
    return {"delta_tip": float(abs(U[tip, 2].mean())), "f1": float(fr[0]), "freqs": np.asarray(fr), "mass": m.sum()}


def _mass_sum(txt: str) -> float:
    lines = txt.splitlines()
    return sum(float(lines[i + 1]) for i, ln in enumerate(lines) if ln.startswith("*MASS,"))


def test_arm_model_from_record(st, ctx):
    m = fea.arm_model(st, ctx)
    rec = st["truss"]
    assert len(m.root) == 3 and np.allclose(m.nodes[m.root, 0], 0.0)
    # the two tip top nodes sit at the tip station, on the top-chord plane z = 0, either side of the axis
    assert np.allclose(m.nodes[m.tip_top, 0], rec["L"]) and np.allclose(m.nodes[m.tip_top, 2], 0.0)
    assert m.nodes[m.tip_top, 1].prod() < 0
    assert m.F == pytest.approx(ctx.di.k_dyn * st["T_max"])
    P = m.loads()
    assert P[:, 2].sum() == pytest.approx(m.F) and np.count_nonzero(P) == 2
    # lumped mass = joints + members + tip mass
    m_members = rec["rho_member"] * sum(s["A"] * L for s, L in zip(rec["sections"], m.lengths))
    assert m.lumped_masses().sum() == pytest.approx(sum(rec["node_mass"]) + m_members + m.m_tip, rel=1e-12)


def test_beam_section_conventions():
    rod, strip, foil = tr.rod(0.006), tr.strip(0.002, 0.012), tr.airfoil(0.020, 0.15)
    as_dict = lambda s: {"kind": s.kind, "A": s.A, "I_min": s.I_min, "deep": s.deep, "thin": s.thin}
    assert fea.beam_section(as_dict(rod)) == ("CIRC", [0.006])            # CalculiX 2.21: the diameter
    assert fea.beam_section(as_dict(strip)) == ("RECT", [0.012, 0.002])   # 1-direction = deep
    kind, (a, b) = fea.beam_section(as_dict(foil))
    assert kind == "RECT"
    assert a * b == pytest.approx(foil.A, rel=1e-12)                        # same area
    assert a * b**3 / 12.0 == pytest.approx(foil.I_min, rel=1e-12)          # same weak-axis I
    assert a > b


def test_deep_direction_matches_truss_aero():
    rng = np.random.default_rng(3)
    for ax in [*rng.normal(size=(20, 3)), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]:
        d = fea.deep_direction(ax)
        assert d == pytest.approx(ta.deep_direction(ax), abs=1e-12)
        assert abs(np.dot(d, ax)) < 1e-12 * np.linalg.norm(ax)


def test_truss_decks_render(st, ctx, tmp_path):
    m = fea.arm_model(st, ctx)
    jobs = fea.write_decks(m, tmp_path, iteration=3, n_sub=2)
    assert jobs == {"truss": ("truss_static", "truss_modal"), "frame": ("frame_static", "frame_modal")}
    n_mem = len(m.members)
    tmesh = (tmp_path / "truss_mesh.inp").read_text()
    fmesh = (tmp_path / "frame_mesh.inp").read_text()
    assert tmesh.count("TYPE=T3D2") == n_mem and tmesh.count("*SOLID SECTION") == n_mem
    assert fmesh.count("*BEAM SECTION") == n_mem and fmesh.count("TYPE=B32R") == n_mem
    # n_sub three-node elements per member
    n_b32 = sum(1 for blk in fmesh.split("*ELEMENT, TYPE=B32R")[1:] for ln in blk.splitlines()[1:]
                if ln and not ln.startswith("*") and len(ln.split(",")) == 4)
    assert n_b32 == 2 * n_mem
    for txt in (tmesh, fmesh):
        assert "*NODE, NSET=NALL" in txt and "NSET=NROOT" in txt and "NSET=NTIP" in txt
        assert _mass_sum(txt) == pytest.approx(m.lumped_masses().sum(), rel=1e-8)
    for model in ("truss", "frame"):
        static = (tmp_path / f"{model}_static.inp").read_text()
        modal = (tmp_path / f"{model}_modal.inp").read_text()
        for txt in (static, modal):
            assert "{{" not in txt and "{%" not in txt
            assert f"*INCLUDE, INPUT={model}_mesh.inp" in txt and "NROOT, 1, 3" in txt
        assert "*STATIC" in static and "*FREQUENCY" in modal
        cl = static.split("*CLOAD")[1].splitlines()[1:3]
        assert [int(c.split(",")[0]) for c in cl] == [int(i) + 1 for i in m.tip_top]
        assert sum(float(c.split(",")[2]) for c in cl) == pytest.approx(m.F, rel=1e-8)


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


def test_fea_skips_cleanly_without_external(st, tmp_path):
    c = Context.default(verbose=False, plots=False, run_external=False, fast=True)
    r = fea.run_truss_fea(st, c, out_dir=tmp_path)
    assert r["ran"] is False and r["delta_tip"] is None and r["f1"] is None
    assert "disabled" in r["reason"]
    assert (tmp_path / "truss_static.inp").is_file() and (tmp_path / "frame_modal.inp").is_file()
    assert r["dsm"]["delta_tip"] > 0 and r["dsm"]["f1"] > 0          # the reference is always there


def _cantilever(tmp_path, name, kind, dims, n1, E, L, P, n_el=8):
    """One B32R cantilever along x, clamped at x = 0, tip loads P = (Px, Py, Pz).
    Returns {node: (ux, uy, uz)} for all nodes (node 1 at the root, node 2 n_el + 1 at the tip)."""
    nn = 2 * n_el + 1
    lines = ["*NODE, NSET=NALL"] + [f"{i + 1}, {L * i / (nn - 1):.9e}, 0, 0" for i in range(nn)]
    lines += ["*ELEMENT, TYPE=B32R, ELSET=EB"]
    lines += [f"{k + 1}, {2 * k + 1}, {2 * k + 2}, {2 * k + 3}" for k in range(n_el)]
    lines += ["*MATERIAL, NAME=M", "*ELASTIC", f"{E:.6e}, 0.3",
              f"*BEAM SECTION, ELSET=EB, MATERIAL=M, SECTION={kind}", ", ".join(f"{v:.9e}" for v in dims),
              ", ".join(f"{v:.6f}" for v in n1), "*BOUNDARY", "1, 1, 6", "*STEP", "*STATIC", "*CLOAD"]
    lines += [f"{nn}, {j + 1}, {Pj:.9e}" for j, Pj in enumerate(P) if Pj]
    lines += ["*NODE PRINT, NSET=NALL", "U", "*END STEP"]
    (tmp_path / f"{name}.inp").write_text("\n".join(lines) + "\n")
    ok, msg = fea.run_ccx(name, tmp_path)
    assert ok, msg
    u = fea.parse_displacements(tmp_path / f"{name}.dat")
    assert len(u) == nn
    return u


@pytest.mark.external
def test_ccx_beam_sections_match_hand_values(tmp_path):
    """Pins how CalculiX 2.21 reads the sections fea.beam_section writes (a wrong convention is off by 4x for
    CIRC radius/diameter, by (w/t)^2 = 36x for swapped RECT axes).

    Axial: the stretch between x = L/4 and 3L/4 against P (L/2) / EA.  The tip node itself is not used: the
    point load entering the expanded section adds a local compliance that grows with refinement (strip,
    8 elements: tip ux 5 % above P L / EA; interior strain within 1 %).  Bending: tip deflection against
    P L^3 / 3 EI (L/t >= 25, shear < 1 %; one brick through the thickness is ~3 % soft on the strip's weak
    axis at 8 elements)."""
    if fea.find_ccx() is None:
        pytest.skip("CalculiX (ccx) not installed")
    E, L, P, n_el = 30e9, 0.15, 1.0, 8
    q1, q3, tip = n_el // 2 + 1, 3 * n_el // 2 + 1, 2 * n_el + 1        # nodes at L/4, 3L/4, L

    def stretch(u):
        return u[q3][0] - u[q1][0]

    d = 0.006
    rod = tr.rod(d)
    kind, dims = fea.beam_section({"kind": "rod", "deep": d, "thin": d, "A": rod.A, "I_min": rod.I_min})
    u = _cantilever(tmp_path, "rod", kind, dims, (0, 0, 1), E, L, (100.0, 0.0, P), n_el)
    assert stretch(u) == pytest.approx(100.0 * (L / 2) / (E * rod.A), rel=0.02)
    assert u[tip][2] == pytest.approx(P * L**3 / (3 * E * rod.I_min), rel=0.05)
    # strip on edge: deep (12 mm) along z = the 1-direction given on the third line
    w, t = 0.012, 0.002
    kind, dims = fea.beam_section({"kind": "strip", "deep": w, "thin": t, "A": w * t, "I_min": w * t**3 / 12})
    u = _cantilever(tmp_path, "strip", kind, dims, (0, 0, 1), E, L, (100.0, P, P), n_el)
    assert stretch(u) == pytest.approx(100.0 * (L / 2) / (E * w * t), rel=0.02)
    assert u[tip][2] == pytest.approx(P * L**3 / (3 * E * t * w**3 / 12), rel=0.05)     # strong axis
    assert u[tip][1] == pytest.approx(P * L**3 / (3 * E * w * t**3 / 12), rel=0.05)     # weak axis


@pytest.mark.external
def test_truss_fea_pin_jointed_matches_dsm(st, ctx, tmp_path):
    if fea.find_ccx() is None:
        pytest.skip("CalculiX (ccx) not installed")
    r = fea.run_truss_fea(st, ctx, out_dir=tmp_path, n_sub=2)
    assert r["ran"], r["reason"]
    ref = _dsm_from_record(st, r["F"], r["m_tip"])
    # same nodes, EA, supports, loads and masses: the T3D2 model is the DSM
    assert r["truss"]["delta_tip"] == pytest.approx(ref["delta_tip"], rel=1e-4)
    assert r["truss"]["f1"] == pytest.approx(ref["f1"], rel=1e-4)
    assert np.asarray(r["truss"]["freqs"][:4]) == pytest.approx(ref["freqs"][:4], rel=1e-4)
    assert r["dsm"]["delta_tip"] == pytest.approx(ref["delta_tip"], rel=1e-10)
    # rigid joints and real sections: a few per cent off the pin-jointed model at most
    assert 0.85 < r["frame_vs_dsm"]["delta"] < 1.05
    assert 0.95 < r["frame_vs_dsm"]["f1"] < 1.20
    assert r["delta_tip"] == r["frame"]["delta_tip"] and r["f1"] == r["frame"]["f1"]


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
        gm = cfd.governing_member(st, ctx)
        sec = st["truss"]["sections"][info["member"]]
        assert info["member"] == gm["member"] and info["section"] == sec
        assert info["V"] == pytest.approx(gm["V_n_eff"]) and info["V"] > 0
        assert info["section_length"] == pytest.approx(sec["deep"], rel=1e-3)   # deep axis along the jet
        assert info["section_width"] == pytest.approx(sec["thin"], rel=1e-3)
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


def test_member_section_outlines():
    """Outlines in (u = deep, along the jet; v = thin): rod circle, strip rectangle, NACA 00xx with closed TE."""
    def area(o):
        x, y = o[:, 0], o[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    o = cfd.member_section_outline({"kind": "rod", "deep": 0.006, "thin": 0.006}, n_circ=256)
    assert area(o) == pytest.approx(math.pi * 0.003**2, rel=1e-3) and np.ptp(o[:, 0]) == pytest.approx(0.006, rel=1e-3)
    o = cfd.member_section_outline({"kind": "strip", "deep": 0.012, "thin": 0.002})
    assert area(o) == pytest.approx(0.012 * 0.002) and np.ptp(o[:, 0]) == pytest.approx(0.012)
    o = cfd.member_section_outline({"kind": "airfoil", "deep": 0.020, "thin": 0.003})
    assert area(o) > 0                                                     # counter-clockwise
    assert np.ptp(o[:, 0]) == pytest.approx(0.020) and np.ptp(o[:, 1]) == pytest.approx(0.003, rel=2e-3)
    assert o[np.argmax(o[:, 0])] == pytest.approx([0.010, 0.0])           # leading edge up (into the jet)
    # closed-TE NACA 00xx (x^4 coefficient -0.1036, as M7): area = 10 t c (0.2969 * 2/3 - 0.1260/2 - 0.3516/3
    # + 0.2843/4 - 0.1036/5) = 0.68088 t c
    assert area(o) == pytest.approx(0.68088 * 0.003 * 0.020, rel=3e-3)


def test_governing_member(st, ctx):
    rec = st["truss"]
    gm = cfd.governing_member(st, ctx)
    nodes, mem = np.asarray(rec["nodes"]), np.asarray(rec["members"])
    secs = [tr.Section(s["kind"], s["A"], s["I_min"], s["deep"], s["thin"], s["label"]) for s in rec["sections"]]
    prof = st["induced_velocity_profile"]
    D, per = ta.download(nodes, mem, secs, (rec["L"], 0.0), st["z_rotor"], st["prop_D"] / 2, np.asarray(prof["r"]),
                         np.asarray(prof["v_i"]), ctx.env.rho, ctx.env.nu)
    assert gm["member"] == int(np.argmax(per)) and gm["D_member_model"] == pytest.approx(per.max())
    assert gm["D_arm_model"] == pytest.approx(D)
    # cross-flow law, constant c_dl (a rod's 1.1 d): download = 1/2 rho V_n,eff^2 c_dl L_wet sin(phi)
    if gm["section"]["kind"] == "rod":
        assert gm["cdl_model"] == pytest.approx(1.1 * gm["section"]["deep"])
        assert gm["D_member_model"] == pytest.approx(
            0.5 * ctx.env.rho * gm["V_n_eff"] ** 2 * gm["cdl_model"] * gm["L_wetted"] * gm["sin_phi"], rel=1e-9)
    # M3's per-member download picks the member when it is in the state
    st2 = reference_state()
    fake = [0.0] * len(mem)
    fake[3] = 0.05
    st2.set("arm_download_members", fake, "N", "test", "")
    st2.set("arm_download", 0.2, "N", "test", "")
    g2 = cfd.governing_member(st2, ctx)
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
