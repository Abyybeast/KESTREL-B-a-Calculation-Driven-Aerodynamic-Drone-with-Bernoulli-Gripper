"""M7 parametric CAD: mesh kernel checks against analytic volumes, then the module on the reference state."""

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from kestrel.core import paths
from kestrel.core.context import Context
from kestrel.core.reference_state import reference_state
from kestrel.m7_cad import geometry as G
from kestrel.m7_cad import mesh as M
from kestrel.m7_cad.generate import TEMPLATE_DIR, find_freecadcmd, render_macro, template_numeric_literals
from kestrel.m7_cad.params import canopy_factor, cad_params


@pytest.fixture(scope="module")
def ctx():
    return Context.default(verbose=False, plots=True, run_external=False, fast=True)


@pytest.fixture(scope="module")
def ref_run(ctx):
    import kestrel.m7_cad as m7

    st = reference_state()
    summary = m7.run(st, ctx)
    return st, summary


# --- mesh kernel -------------------------------------------------------------
def test_cylinder_volume_and_watertight():
    r, h, n = 0.02, 0.1, 256
    m = M.cylinder(r, 0.0, h, n=n)
    exact_polygon = 0.5 * n * r * r * math.sin(2 * math.pi / n) * h
    assert m.is_watertight()
    assert m.volume == pytest.approx(exact_polygon, rel=1e-9)
    assert m.volume == pytest.approx(math.pi * r * r * h, rel=1e-3)
    assert m.centroid() == pytest.approx([0.0, 0.0, h / 2], abs=1e-9)


def test_tube_along_oblique_axis():
    m = M.tube(0.01, 0.008, 0.0, 0.2, n=256, axis=(1.0, 1.0, 0.0))
    assert m.is_watertight()
    assert m.volume == pytest.approx(math.pi * (0.01**2 - 0.008**2) * 0.2, rel=1e-3)


def test_box_volume_and_centroid():
    m = M.box((-0.01, 0.0, 0.02), (0.03, 0.05, 0.03))
    assert m.is_watertight()
    assert m.volume == pytest.approx(0.04 * 0.05 * 0.01, rel=1e-12)
    assert m.centroid() == pytest.approx([0.01, 0.025, 0.025], abs=1e-12)


def test_ellipsoid_by_revolution():
    a, c = 0.03, 0.05
    th = np.linspace(0.0, math.pi, 201)
    z = -c * np.cos(th)
    r = a * np.sin(th)
    m = M.revolve(r, z, n=256)
    assert m.is_watertight()
    assert m.volume == pytest.approx(4.0 / 3.0 * math.pi * a * a * c, rel=2e-3)


def test_nested_shell_volume():
    outer = M.box((0, 0, 0), (0.1, 0.1, 0.1))
    inner = M.box((0.01, 0.01, 0.01), (0.09, 0.09, 0.09))
    shell = M.Mesh.merge([outer, inner.flipped()])
    assert shell.is_watertight()
    assert shell.volume == pytest.approx(0.1**3 - 0.08**3, rel=1e-12)


def test_binary_stl_roundtrip(tmp_path):
    m = M.cylinder(0.01, 0.0, 0.02, n=32)
    f = m.write_stl(tmp_path / "c.stl")                  # metres -> mm
    data = f.read_bytes()
    assert struct.unpack("<I", data[80:84])[0] == len(m.faces)
    back = M.read_stl(f)
    assert back.volume == pytest.approx(m.volume, rel=1e-5)


def test_canopy_shape_matches_m3():
    from kestrel.m3_aero.canopy import Canopy

    st = reference_state()
    cp = dict(st["canopy_params"])
    try:
        c = Canopy(**cp)
    except TypeError:
        pytest.skip("M3 Canopy signature differs from canopy_params")
    s = np.linspace(0.0, 1.0, 51)
    f_m3 = np.asarray(c.f(s * c.L), float)
    f_m7 = canopy_factor(s, cp["x_max_frac"], cp["n_nose"], cp["n_tail"])
    assert np.allclose(f_m7, f_m3, atol=1e-9)


# --- assembly ----------------------------------------------------------------
def test_assembly_parts_watertight_and_positive(ctx):
    p = cad_params(reference_state(), ctx)
    parts = G.build_assembly(p, G.Resolution.preview())
    for name in ("canopy", "arm_tube", "motor_pod", "arm_clamp", "base_plate", "top_plate", "leg_fin",
                 "gripper_fairing", "gripper_disc"):
        assert name in parts, name
        assert parts[name].mesh.is_watertight(), name
        assert parts[name].mesh.volume > 0, name


def test_cfd_solids_closed(ctx):
    p = cad_params(reference_state(), ctx)
    groups = G.cfd_solids(p, G.Resolution.preview())
    assert {"canopy", "arms", "pods", "legs", "gripper"} <= set(groups)
    for name, meshes in groups.items():
        for m in meshes:
            assert m.is_watertight(), name
            assert m.volume > 0, name


def test_run_on_reference_state(ref_run):
    from pathlib import Path

    st, summary = ref_run
    files = st["cad_files"]
    for key in ("macro", "preview", "params", "combined"):
        assert Path(files[key]).is_file(), key
    parts = st["cad_parts"]
    for grp in ("canopy", "arm_tubes", "motor_pods", "arm_clamps", "plates", "leg_fins", "gripper_structure"):
        assert parts[grp]["mass"] > 0, grp
    assert st["m_cad"] > summary["m_cad_structure"] > 0
    assert summary["watertight"] is True
    assert st["freecad_ran"] is False                  # run_external=False in this test
    assert len(list((paths.CAD / "stl").glob("*.stl"))) >= 5


def test_preview_json(ref_run):
    data = json.loads((paths.CAD / "kestrel_b_preview.json").read_text())
    names = {p["name"] for p in data["parts"]}
    assert {"canopy", "arm_tube", "motor_pod"} <= names
    for p in data["parts"]:
        assert len(p["vertices"]) % 3 == 0 and len(p["faces"]) % 3 == 0
        assert max(p["faces"]) < len(p["vertices"]) // 3


def test_three_view_plot(ref_run):
    assert (paths.PLOTS / "m7_cad" / "assembly_three_view.png").exists()


# --- FreeCAD macro ------------------------------------------------------------
def test_macro_renders_without_placeholders(ctx, tmp_path):
    p = cad_params(reference_state(), ctx)
    txt = render_macro(p, ctx, tmp_path, iteration=3)
    assert "{{" not in txt and "{%" not in txt and "}}" not in txt
    compile(txt, "kestrel_b.FCMacro", "exec")          # valid Python
    assert "Spreadsheet::Sheet" in txt and "setExpression" in txt
    # stack holes in both plates and the KiCad board models (pattern and yaw come from M9 inputs)
    assert p["pcb_yaw"].value == pytest.approx(225.0) and p["stack_pattern"].value == pytest.approx(0.0305)
    assert "PCB_STEPS" in txt and "kestrel_pdb.step" in txt and "kestrel_fc.step" in txt


def test_template_has_no_hard_coded_geometry():
    text = (TEMPLATE_DIR / "kestrel_b.FCMacro.j2").read_text()
    assert template_numeric_literals(text) == []


@pytest.mark.external
@pytest.mark.slow
def test_freecad_build(tmp_path):
    if find_freecadcmd() is None:
        pytest.skip("freecadcmd not installed")
    import kestrel.m7_cad as m7

    ctx = Context.default(verbose=False, plots=False, run_external=True, fast=False)
    st = reference_state()
    summary = m7.run(st, ctx)
    assert st["freecad_ran"] is True, summary.get("freecad_errors")
    assert not summary["freecad_errors"]
    for name, d in st["cad_parts_detail"].items():
        if d.get("source") == "freecad":
            assert abs(d["freecad_vs_mesh"]) < 0.02, name
    steps = [paths.OUTPUTS / "pcb" / b / f"kestrel_{b}.step" for b in ("pdb", "fc")]
    if all(f.exists() for f in steps):
        stack = st["pcb_stack"]
        assert stack["placed"] and [b["name"] for b in stack["boards"]] == ["pdb", "fc"]
        assert len(stack["spacer_lengths"]) == 3 and min(stack["spacer_lengths"]) > 0


def test_run_on_pipeline_state(state_m1_m5, ctx_min):
    """M7 must run on a state written by M1-M5 themselves, not only on the hand-written fixture."""
    import copy

    import kestrel.m7_cad as m7

    st = copy.deepcopy(state_m1_m5)
    summary = m7.run(st, ctx_min)
    assert summary["m_cad"] > 0 and summary["watertight"]
    assert "gripper_structure" in st["cad_parts"]
    # M1 then uses the CAD solids for the gripper: disc + fairing from M7, drive from M5
    import kestrel.m1_mass as m1

    m1.run(st, ctx_min)
    row = next(r for r in st["mass_table"] if r["category"] == "gripper")
    assert row["mass"] == pytest.approx(st["cad_parts"]["gripper_structure"]["mass"] + st["blower_mass"])


def test_vortex_cup_without_inlet():
    """r_0 = 0 (vortex gripper): closed disc, no zero-radius cut in the macro either."""
    from kestrel.m7_cad.params import cad_params

    ctx = Context.default(verbose=False, plots=False, run_external=False, fast=True)
    st = reference_state()
    st.set("r_0", 0.0, "m", "test")
    p = cad_params(st, ctx)
    disc = G.build_gripper_disc(p, G.Resolution.preview())
    R, t = p["R_g"].value, p["disc_t"].value
    pads = p["pad_count"].value * p["pad_size"].value ** 2 * p["h_star"].value
    assert disc.volume == pytest.approx(math.pi * R**2 * t + pads, rel=0.02)
    tpl = (Path(G.__file__).parent / "templates" / "kestrel_b.FCMacro.j2").read_text()
    assert "if o.r_0 > 0" in tpl
