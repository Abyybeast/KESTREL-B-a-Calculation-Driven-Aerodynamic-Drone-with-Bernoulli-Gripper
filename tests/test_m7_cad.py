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
from kestrel.m7_cad.generate import (BOOLEAN_PARTS, GROUPS, TEMPLATE_DIR, find_freecadcmd, render_macro,
                                     template_numeric_literals)
from kestrel.m7_cad.params import (blade_inner_loop, cad_params, loop_area, naca00_loop, plate_polygon,
                                   section_points, sleeve_outer_loop)

STRUCT_PARTS = ("arm_blade", "arm_socket", "hub_web", "base_plate", "top_plate", "motor_pod", "leg_fin",
                "gripper_fairing", "gripper_disc")


@pytest.fixture(scope="module")
def ctx():
    return Context.default(verbose=False, plots=True, run_external=False, fast=True)


@pytest.fixture(scope="module")
def ref_run(ctx):
    import kestrel.m7_cad as m7

    st = reference_state()
    summary = m7.run(st, ctx)
    return st, summary


@pytest.fixture(scope="module")
def ref(ctx):
    st = reference_state()
    return st, cad_params(st, ctx)


def _v(p, k):
    return p[k].value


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


# --- blade arm sections: hand calculations ------------------------------------------
def test_naca_loop():
    loop = naca00_loop(0.05, 0.20, 40)
    assert len(loop) == 80 and loop[0] == pytest.approx([0.05, 0.0])          # TE first
    assert loop[:, 0].min() == pytest.approx(0.0)                             # LE at u = 0
    # closed NACA 0020, chord 50 mm: area = 10 t c (0.2969 * 2/3 - 0.1260/2 - 0.3516/3 + 0.2843/4 - 0.1036/5)
    # = 0.68088 t c = 0.68088 x 0.010 x 0.050 = 3.4044e-4 m^2 (40 cosine stations: within 0.3 %)
    assert loop_area(loop) == pytest.approx(3.4044e-4, rel=3e-3)
    assert np.ptp(loop[:, 1]) == pytest.approx(0.010, rel=5e-3)


def test_section_points():
    # (u, v) -> arm frame (x, v, -u): chord running down from the leading edge at z = 0
    assert section_points(np.array([[0.01, 0.002]]), 0.3) == pytest.approx(np.array([[0.3, 0.002, -0.01]]))


def test_blade_inner_and_sleeve_loops():
    c, tc, t, w = 0.06, 0.5, 0.0015, 0.0012
    outer = naca00_loop(c, tc, 40)
    inner = blade_inner_loop(c, tc, t, 40)
    sleeve = sleeve_outer_loop(c, tc, w, 40)
    assert len(inner) == len(outer) == len(sleeve) == 80                       # ruled loft: same point count
    assert loop_area(inner) > 0 and loop_area(sleeve) > loop_area(outer) > loop_area(inner)
    # Steiner: a convex section offset by d has area A + P d + pi d^2 (outward) or A - P d + pi d^2 (inward),
    # P = 0.14274 m here: skin = P t - pi t^2 = 2.0704e-4 m^2, sleeve ring = P w + pi w^2 = 1.7581e-4 m^2
    # (the closed trailing edge, a corner, moves the mitred offsets by a little more)
    perim = float(np.sum(np.linalg.norm(np.roll(outer, -1, axis=0) - outer, axis=1)))
    assert loop_area(outer) - loop_area(inner) == pytest.approx(perim * t - math.pi * t * t, rel=0.01)
    assert loop_area(sleeve) - loop_area(outer) == pytest.approx(perim * w + math.pi * w * w, rel=0.01)
    # the sleeve is w thick behind the trailing edge too: no mitre spike past chord + w
    assert sleeve[:, 0].max() == pytest.approx(c + w, abs=1e-12)
    # the same skin area as M4's thin-wall section of the blade
    from kestrel.m4_structure import blade as bl
    assert loop_area(outer) - loop_area(inner) == pytest.approx(bl.section_fast(c, tc, t).A, rel=0.02)
    # a wall thicker than the half-thickness closes the section
    with pytest.raises(ValueError):
        blade_inner_loop(0.01, 0.10, 0.001, 40)


def test_blade_volume_matches_frustum_and_m4(ref, ctx):
    st, p = ref
    B = p.blade
    Lsock, L, xs = _v(p, "L_socket"), _v(p, "blade_L"), _v(p, "x_stub")
    Ar, At = loop_area(B["root"]["outer"]), loop_area(B["tip"]["outer"])
    # outer skin: root prism in the socket, a frustum of similar sections over the free span, a tip prism in the pod
    # V = L_s A_r + L/3 (A_r + A_t + sqrt(A_r A_t)) + x_stub A_t
    solid = G.blade_outer_solid(p)
    assert solid.is_watertight()
    assert solid.volume == pytest.approx(Lsock * Ar + L / 3 * (Ar + At + math.sqrt(Ar * At)) + xs * At, rel=1e-9)
    # hollow shell: watertight, and the same mass as M4's blade (root piece + free span + stub)
    shell = G.blade_mesh(p)
    assert shell.is_watertight() and 0 < shell.volume < solid.volume
    arm = st["arm"]
    assert shell.volume * arm["rho"] == pytest.approx(arm["m_blade"], rel=0.01)


def test_socket_pod_and_clamp_volumes(ref, ctx):
    st, p = ref
    B, res = p.blade, G.Resolution()
    Lsock, b, w = _v(p, "L_socket"), _v(p, "b_socket"), _v(p, "w_tab")
    ring = lambda sec: loop_area(sec["sleeve"]) - loop_area(sec["outer"])
    # socket: sleeve ring x L_socket + two tabs b x w_tab x L_socket (prisms: exact)
    sock = M.Mesh.merge(G.socket_meshes(p))
    assert sock.volume == pytest.approx(ring(B["root"]) * Lsock + 2 * b * w * Lsock, rel=1e-9)
    # A sleeve on the tapering blade is ruled between its end sections; every vertex is linear in the chord,
    # so the ring area is quadratic along the arm and Simpson's rule is exact: V = l/6 (A0 + 4 A_mid + A1),
    # A_mid the ring at the mean chord.
    arm = st["arm"]
    def ring_c(c):
        return (loop_area(sleeve_outer_loop(c, arm["tc"], arm["w_socket"], 40))
                - loop_area(naca00_loop(c, arm["tc"], 40)))

    def taper_vol(a, b, l):
        ca, cb = float(a["outer"][:, 0].max()), float(b["outer"][:, 0].max())
        return l / 6.0 * (ring(a) + 4.0 * ring_c((ca + cb) / 2.0) + ring(b))

    assert ring_c(arm["c_tip"]) == pytest.approx(ring(B["tip"]), rel=1e-12)
    # pod: floor disc pi r^2 t (polygon scaled to the true area) + the sleeve, r_floor long on the taper
    # (pod_in -> tip) and r_floor long on the stub (tip chord)
    pod = M.Mesh.merge(G.pod_meshes(p, res))
    r, t, hp = _v(p, "pod_r"), _v(p, "pod_t"), _v(p, "pod_sleeve_len") / 2.0
    assert pod.volume == pytest.approx(math.pi * r * r * t + taper_vol(B["pod_in"], B["tip"], hp)
                                       + ring(B["tip"]) * hp, rel=1e-9)
    assert ring(B["pod_in"]) > ring(B["tip"])
    # leg clamp: the sleeve from the chord at x_leg - l/2 to the chord at x_leg + l/2
    clamp = G.clamp_mesh(p)
    assert clamp.is_watertight()
    assert clamp.volume == pytest.approx(taper_vol(B["leg_in"], B["leg_out"], _v(p, "leg_clamp_len")), rel=1e-9)
    assert B["leg_in"]["outer"][:, 0].max() > _v(p, "c_leg") > B["leg_out"]["outer"][:, 0].max()
    # the leg fin top sits under the clamp: z = -c(x_leg) - w_s
    assert _v(p, "leg_z_bottom") + _v(p, "leg_h") == pytest.approx(-_v(p, "c_leg") - _v(p, "w_s"), abs=1e-9)
    # M4's sizing masses (P_out w perimeter model) within M8's CAD-mass tolerance
    arm, tol = st["arm"], ctx.di.cad_mass_tolerance
    mats, asg = ctx.mats.materials, ctx.mats.assignments
    assert sock.volume * mats[asg["arm_socket"]].rho == pytest.approx(arm["m_socket"], rel=tol)
    assert pod.volume * mats[asg["motor_pod"]].rho == pytest.approx(arm["m_pod"], rel=tol)


def test_socket_bolts(ref):
    _, p = ref
    xy = G.socket_bolt_xy(p)
    assert len(xy) == 2 * _v(p, "n_rotors")
    # two bolts per arm on the arm axis, inside the socket and inside the plate, bolt_edge diameters from its end
    x1, x2 = _v(p, "bolt_x1"), _v(p, "bolt_x2")
    assert -_v(p, "L_socket") < x2 < x1 < 0
    r = sorted({round(math.hypot(*q), 9) for q in xy})
    assert r == pytest.approx(sorted([_v(p, "r_root") + x1, _v(p, "r_root") + x2]))
    assert _v(p, "r_root") + x1 <= _v(p, "plate_half_side") - _v(p, "bolt_hole_d") / 2


def test_hub_webs_and_plates(ref, ctx):
    _, p = ref
    a, t, h = _v(p, "hub_side"), _v(p, "t_web"), _v(p, "z_web_hi") - _v(p, "z_web_lo")
    # webs: two run past the corners (a + t), two stop inside them (a - t): 4 a t h in all
    webs = M.Mesh.merge(G.build_webs(p))
    assert webs.is_watertight()
    assert webs.volume == pytest.approx(4 * a * t * h, rel=1e-9)
    # plates: octagon of layout.plate_outline, area (2 h)^2 - 4 d^2, d = h sqrt 2 - r_clip
    from kestrel.m1_mass.layout import plate_outline
    hs = _v(p, "plate_half_side")
    fd = ctx.di.frame
    ref_ = plate_outline(a, t, hs, fd.bolt_edge * fd.bolt_d)
    assert ref_["r_clip"] == pytest.approx(_v(p, "plate_r_clip"), rel=1e-12)
    d = max(0.0, hs * math.sqrt(2) - _v(p, "plate_r_clip"))
    assert ref_["area"] == pytest.approx((2 * hs) ** 2 - 4 * d * d, rel=1e-12)
    plate = G.build_plate(p, _v(p, "z_base_plate"))
    assert plate.volume == pytest.approx(ref_["area"] * _v(p, "plate_t"), rel=1e-9)
    poly = G.plate_outline(p)
    assert len(poly) == 8
    # first-quadrant vertices on the clip lines: (r_clip, h sqrt 2 - r_clip) and its mirror
    q = poly[(poly[:, 0] > 1e-12) & (poly[:, 1] > 1e-12)]
    rc = _v(p, "plate_r_clip")
    assert sorted(np.round(q[:, 0], 9)) == pytest.approx(sorted([rc, hs * math.sqrt(2) - rc]), abs=1e-9)
    oct_ = plate_polygon(hs, rc, math.radians(45.0))
    assert loop_area(oct_) == pytest.approx(ref_["area"], rel=1e-9)


# --- assembly ----------------------------------------------------------------
def test_assembly_parts_watertight_and_positive(ref):
    _, p = ref
    parts = G.build_assembly(p, G.Resolution.preview())
    for name in STRUCT_PARTS:
        assert name in parts, name
        assert parts[name].mesh.is_watertight(), name
        assert parts[name].mesh.volume > 0, name
    for name in ("arm_blade", "arm_socket", "hub_web", "motor_pod", "leg_fin"):
        assert parts[name].count == 4, name
    # every part of every group exists, and nothing of the dome / truss frame is left
    assert {m for g in GROUPS.values() for m in g} == set(STRUCT_PARTS)
    assert not any(k.startswith(("canopy", "truss", "arm_tube", "arm_clamp")) for k in parts)


def test_part_masses_match_m4(ref, ctx):
    st, p = ref
    parts = G.build_assembly(p, G.Resolution())
    det = G.mass_properties(parts, ctx.mats, ctx.mats.assignments)
    arm = st["arm"]
    # the blade material follows the chosen option (D: moulded CF shell)
    assert det["arm_blade"]["material"] == ctx.mats.assignments[{"D": "arm_shell", "P": "arm_printed"}[arm["key"]]]
    assert det["arm_blade"]["mass_each"] == pytest.approx(arm["m_blade"], rel=0.01)
    tol = ctx.di.cad_mass_tolerance
    assert det["arm_socket"]["mass_each"] == pytest.approx(arm["m_socket"], rel=tol)
    assert det["motor_pod"]["mass_each"] == pytest.approx(arm["m_pod"], rel=tol)


def test_cfd_solids_closed(ref):
    _, p = ref
    groups = G.cfd_solids(p, G.Resolution.preview())
    assert {"hub", "arms", "pods", "motors", "legs", "gripper"} <= set(groups)
    assert "canopy" not in groups
    assert len(groups["arms"]) == 4 and len(groups["pods"]) == 8 and len(groups["legs"]) == 4
    for name, meshes in groups.items():
        for m in meshes:
            assert m.is_watertight(), name
            assert m.volume > 0, name


def test_run_on_reference_state(ref_run):
    st, summary = ref_run
    files = st["cad_files"]
    for key in ("macro", "preview", "params", "combined"):
        assert Path(files[key]).is_file(), key
    parts = st["cad_parts"]
    for grp in GROUPS:
        assert parts[grp]["mass"] > 0, grp
    assert parts["arm_blades"]["members"] == ["arm_blade"]
    assert st["m_cad"] > summary["m_cad_structure"] > 0
    assert summary["watertight"] is True
    assert st["freecad_ran"] is False                  # run_external=False in this test
    assert len(list((paths.CAD / "stl").glob("*.stl"))) >= 5


def test_preview_json(ref_run):
    data = json.loads((paths.CAD / "kestrel_b_preview.json").read_text())
    names = {p["name"] for p in data["parts"]}
    assert {"arm_blade", "arm_socket", "hub_web", "motor_pod", "leg_fin"} <= names
    assert not any(n.startswith(("canopy", "truss")) for n in names)
    for p in data["parts"]:
        assert len(p["vertices"]) % 3 == 0 and len(p["faces"]) % 3 == 0
        assert max(p["faces"]) < len(p["vertices"]) // 3


def test_three_view_plot(ref_run):
    assert (paths.PLOTS / "m7_cad" / "assembly_three_view.png").exists()


# --- FreeCAD macro ------------------------------------------------------------
def test_macro_renders_without_placeholders(ref, ctx, tmp_path):
    _, p = ref
    txt = render_macro(p, ctx, tmp_path, iteration=3)
    assert "{{" not in txt and "{%" not in txt          # (the JSON data may end in "}}")
    compile(txt, "kestrel_b.FCMacro", "exec")          # valid Python
    assert "Spreadsheet::Sheet" in txt and "setExpression" in txt
    # stack holes in both plates and the KiCad board models (pattern and yaw come from M9 inputs)
    assert p["pcb_yaw"].value == pytest.approx(225.0) and p["stack_pattern"].value == pytest.approx(0.0305)
    assert "PCB_STEPS" in txt and "kestrel_pdb.step" in txt and "kestrel_fc.step" in txt
    # the blade sections go in as generated data (mm), the hub and plates through Params aliases
    assert "BLADE = {" in txt and "canopy" not in txt and "TRUSS" not in txt
    for part in ("arm_blade", "arm_socket", "hub_web", "motor_pod", "leg_fin"):
        assert f'"{part}"' in txt, part
    # the credit comes from the config (requirements.yaml author)
    if ctx.req.author:
        assert f"# by {ctx.req.author}" in txt and f"AUTHOR = {json.dumps(ctx.req.author)}" in txt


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
            # the mesh path sums closed shells; FreeCAD fuses and cuts them (socket = sleeve U tabs - bolt holes,
            # pod = floor U sleeve - blade, blade - bolt holes), so those parts come out lighter in FreeCAD
            tol = 0.30 if name in BOOLEAN_PARTS else 0.02
            assert abs(d["freecad_vs_mesh"]) < tol, name
    arm = st["arm"]
    det = st["cad_parts_detail"]
    assert det["arm_blade"]["mass_each"] == pytest.approx(arm["m_blade"], rel=0.02)
    fc = json.loads((paths.CAD / "kestrel_b_massprops_freecad.json").read_text())
    assert all(v["valid"] for v in fc["parts"].values())
    for name in ("arm_blade", "arm_socket", "motor_pod"):
        assert fc["parts"][name]["n_solids"] == 4, name              # one solid per arm, no boolean slivers
    assert (paths.CAD / "drawing_base_plate.dxf").is_file() and (paths.CAD / "kestrel_b_assembly.step").is_file()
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


def test_gripper_fairing_encloses_the_blower(ref):
    """Fairing wall: the disc radius R_g at the disc, blended over the duct length to M5's fairing radius, then
    straight up to the base plate around the blower, which hangs one nut height under the plate (M1 layout:
    the socket-bolt nuts are between them)."""
    st, p = ref
    res = G.Resolution.preview()
    z, ro, ri = G.gripper_fairing_profile(p, res)
    gd = st["gripper_dims"]
    z0 = _v(p, "z_face") + _v(p, "disc_t")
    duct, nut = gd["duct_l"], 0.0024                        # 10 mm of duct below the blower, M3 nut (ISO 4032)
    assert gd["fairing_h"] == pytest.approx(duct + gd["blower_l"] + nut)      # 10 + 40 + 2.4 = 52.4 mm
    assert z[0] == pytest.approx(z0) and z[-1] == pytest.approx(z0 + gd["fairing_h"])
    assert ro[0] == pytest.approx(_v(p, "R_g"))             # 45 mm at the disc
    assert _v(p, "gfair_r") == pytest.approx(gd["fairing_r"]) == pytest.approx(0.045)
    blower = z >= z0 + duct - 1e-12
    assert np.allclose(ro[blower], gd["fairing_r"])
    assert np.allclose(ro - ri, gd["fairing_wall"])
    # the blower: radius 35 mm inside the 45 - 0.8 = 44.2 mm bore, top face one nut height under the fairing top
    b = G.build_blower(p, res)
    lo, hi = b.vertices.min(axis=0), b.vertices.max(axis=0)
    assert lo[2] == pytest.approx(z0 + duct) and hi[2] == pytest.approx(z0 + gd["fairing_h"] - nut)
    # M1's layout stacks disc, duct, blower and the nut gap under the base plate, so in a pipeline run
    # (z_gripper_face from the layout) the fairing top lies on the plate's underside
    from kestrel.m1_mass.layout import layout
    lay = layout(st, Context.default(verbose=False, plots=False, run_external=False, fast=True))
    lgd = lay["gripper_dims"]
    assert lay["z_gripper_face"] + lgd["disc_t"] + lgd["duct_l"] + lgd["blower_l"] + nut == pytest.approx(
        lay["z_base_plate"] - lay["t_plate"] / 2, abs=1e-12)
    assert gd["blower_d"] / 2 <= ri[blower].min() + 1e-12
    # a blower wider than the disc (the Bernoulli blower of the design): the wall opens over the duct length
    st2 = reference_state()
    gd2 = dict(gd, blower_d=0.097, fairing_r=0.0515)        # 97 mm blower, r_f = 48.5 + 3 mm
    st2.set("gripper_dims", gd2, "m", "test")
    p2 = cad_params(st2, Context.default(verbose=False, plots=False, run_external=False, fast=True))
    z, ro, ri = G.gripper_fairing_profile(p2, res)
    blower = z >= z0 + duct - 1e-12
    assert ro[0] == pytest.approx(0.045) and np.allclose(ro[blower], 0.0515)
    assert np.all(np.diff(ro) >= -1e-12)                    # monotonic blend
    assert ri[blower].min() >= 0.0485                       # bore 50.7 mm radius clears the 48.5 mm blower
    tpl = (Path(G.__file__).parent / "templates" / "kestrel_b.FCMacro.j2").read_text()
    assert "o.gfair_r" in tpl and "o.gduct_l" in tpl
    # battery: on a pad as thick as a socket-bolt head (ISO 4762 M3: 3 mm) above the top plate
    assert lay["z_battery"] - st["battery_dims"][2] / 2 - (lay["z_top_plate"] + lay["t_plate"] / 2) == pytest.approx(0.003)


# --- detailed bought parts (FreeCAD model) ------------------------------------
def test_prop_sections_follow_the_bemt_blade():
    """T-Motor 13x4.4: R = 165.1 mm, pitch 111.76 mm.  M2's blade: chord(0.3 R) = 0.165 R = 27.2415 mm,
    twist beta = atan(pitch / (2 pi r)) = atan(111.76 / (2 pi 49.53)) = atan(0.35912) = 19.754 deg."""
    from kestrel.m7_cad.params import prop_sections

    st = prop_sections(0.3302, 0.11176, 0.033)
    assert len(st) == 11 and [len(s["loop"]) for s in st] == [48] * 11          # same point count: one loft
    s = next(s for s in st if s["r"] == pytest.approx(0.3 * 0.1651))
    assert s["chord"] == pytest.approx(0.0272415, rel=1e-6)
    assert math.degrees(s["beta"]) == pytest.approx(19.754, abs=2e-3)
    # stacked on mid-chord: leading edge at 0.5 c (cos beta, sin beta) = (12.819, 4.604) mm, forward and up;
    # the closed trailing edge opposite, one chord away
    le = s["loop"][np.argmax(s["loop"][:, 0])]
    te = s["loop"][0]
    assert le == pytest.approx([0.012819, 0.004604], abs=3e-5)
    assert te == pytest.approx([-0.012819, -0.004604], abs=1e-6)
    assert np.linalg.norm(le - te) == pytest.approx(0.0272415, rel=2e-3)
    # NACA 4410 section: area 0.6851 t c^2 (4-digit thickness law, closed trailing edge) = 0.06851 c^2
    assert abs(loop_area(s["loop"])) == pytest.approx(0.06851 * 0.0272415**2, rel=0.01)   # 48-point polygon
    # root: BEMT's cut-out radius 0.12 R = 19.812 mm, repeated at a quarter of the hub diameter; tip 0.045 R
    assert st[0]["r"] == pytest.approx(0.00825) and st[1]["r"] == pytest.approx(0.019812)
    assert np.allclose(st[0]["loop"], st[1]["loop"])
    assert st[-1]["r"] == pytest.approx(0.1651) and st[-1]["chord"] == pytest.approx(0.045 * 0.1651)


def test_motor_detail_from_the_catalog_envelope():
    """T-Motor MN3508: body 26.5 mm, bell 41.8 mm, stator 35 x 8 mm, 12N14P (catalog)."""
    from kestrel.m7_cad.params import motor_detail

    m = motor_detail(0.0265, 0.0418, 0.035, 0.008, 12, 14)
    assert m["m_base_h"] == pytest.approx(0.18 * 0.0265)                 # 4.77 mm
    assert m["m_tube_r"] == pytest.approx(0.007875)                      # 0.45 x 17.5
    assert m["m_yoke_r"] == pytest.approx(0.01028125)                    # 7.875 + 0.25 x 9.625
    # slot pitch at the yoke 2 r sin(pi / 12) = 5.3218 mm: tooth 2.6609 mm, coil 0.8 x 1.3305 = 1.0644 mm
    assert m["m_tooth_w"] == pytest.approx(0.0026609, rel=1e-4)
    assert m["m_coil_t"] == pytest.approx(0.0010644, rel=1e-4)
    # two neighbouring coils leave 0.2 x 1.3305 x 2 = 0.532 mm between them at the yoke
    assert 0.0053218 - m["m_tooth_w"] - 2 * m["m_coil_t"] == pytest.approx(0.000532, rel=1e-3)
    assert m["m_can_t"] == pytest.approx(0.00119) and m["m_airgap"] == pytest.approx(0.000408)
    assert m["m_magnet_w"] == pytest.approx(0.8 * 2 * math.pi * 0.017908 / 14)       # 6.430 mm
    # bell cavity from 4.77 + 0.795 = 5.565 mm to 26.5 - 2.12 = 24.38 mm: stator centred, from 10.9725 mm
    assert m["m_stator_z0"] == pytest.approx(0.0109725)
    with pytest.raises(ValueError):
        motor_detail(0.0265, 0.0418, 0.035, 0.018, 12, 14)             # 18 mm stator + coils > 18.8 mm cavity


def test_detail_parts_in_the_macro(ref, ctx, tmp_path):
    _, p = ref
    txt = render_macro(p, ctx, tmp_path)
    for part in ("motor_bell", "motor_winding", "prop", "fasteners"):
        assert f'"{part}": build_' in txt and f'"{part}": [' in txt, part
    assert "PROP = {" in txt and p.prop["spin"] == [1, -1, 1, -1]        # CCW on arms 45 and 225 deg (M6)
    assert _v(p, "prop_root_clear") > 0                                  # blade root clears the motor top
    assert _v(p, "head_h") == pytest.approx(0.003) and _v(p, "nut_h") == pytest.approx(0.0024)
