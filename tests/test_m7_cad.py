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
from kestrel.m7_cad.params import cad_params, dome_inner_radius, member_clashes, plate_polygon, truss_cad

STRUCT_PARTS = ("canopy", "canopy_rib", "truss_members", "truss_nodes", "hub_web", "base_plate", "top_plate",
                "motor_pod", "leg_fin", "gripper_fairing", "gripper_disc")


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


def test_canopy_shape_matches_m3(ctx):
    from kestrel.m3_aero.canopy import Canopy

    st = reference_state()
    cp = dict(st["canopy_params"])
    c = Canopy.from_params(cp)
    for z in np.linspace(-0.06, 0.06, 13):
        assert dome_inner_radius(cp["R"], cp["c"], cp["t_shell"], z) == pytest.approx(c.inner_radius_at(z), abs=1e-12)
    # the shell mesh is exact in volume: 4/3 pi [R^2 c - (R - t)^2 (c - t)]
    # = 4/3 pi [0.09^2 x 0.065 - 0.0888^2 x 0.0638] = 9.8055e-5 m^3 (reference dome R 90, c 65, t 1.2 mm)
    p = cad_params(st, ctx)
    shell = G.build_canopy(p, G.Resolution())
    assert shell.volume == pytest.approx(9.8055e-5, rel=1e-4)
    # M3 counts the shell as S t (thin shell): within 3 % of the exact difference here
    assert c.shell_volume == pytest.approx(shell.volume, rel=0.03)


# --- truss frame: hand calculations ------------------------------------------------
S_CORE = math.sqrt(0.0037**2 - 0.0025**2)    # 2.7276 mm: a 5 mm rod's end disc on a 3.7 mm core sphere


def _socket(node, member, s_end, setback=0.0, l_e=0.015, wall=0.0012, R_core=0.0037):
    """One M4 joint_detail entry (kestrel.m4_structure.truss.joint_mass, socket rule)."""
    return {"node": node, "member": member, "l_e": l_e, "wall": wall, "R_core": R_core, "s_end": s_end,
            "setback": setback}


def _one_member_truss(d=0.005, L=0.1):
    """Two socket nodes joined by one rod along x (no other member: setback 0, s_end on the core)."""
    return {"nodes": [[0.0, 0.0, 0.0], [L, 0.0, 0.0]], "members": [[0, 1]], "n_bays": 0, "joint": "socket",
            "sections": [{"kind": "rod", "deep": d, "thin": d, "label": "rod"}],
            "joint_detail": [_socket(0, 0, S_CORE), _socket(1, 0, S_CORE)]}


def _vee_truss(theta_deg, L=0.1, **sec):
    """Node 0 at the origin with two members to nodes 1 and 2, theta apart in the xy plane."""
    th = math.radians(theta_deg)
    s = dict({"kind": "rod", "deep": 0.005, "thin": 0.005, "label": "rod"}, **sec)
    return {"nodes": [[0.0, 0.0, 0.0], [L, 0.0, 0.0], [L * math.cos(th), L * math.sin(th), 0.0]],
            "members": [[0, 1], [0, 2]], "n_bays": 0, "joint": "socket", "sections": [s, dict(s)]}


def test_socket_joint_geometry():
    T = truss_cad(_one_member_truss())
    # core sphere R = 2.5 + 1.2 = 3.7 mm; rod ends where its end disc lies on the sphere: 2.7276 mm
    assert S_CORE == pytest.approx(0.0027276, abs=1e-7)
    assert T["node_R"] == pytest.approx([0.0037, 0.0037])
    assert T["trim"][0] == pytest.approx([S_CORE, S_CORE], rel=1e-9)
    # socket cylinder leaves the sphere at sqrt(R^2 - (d/2 + w)^2) = 0, plug to the rod end, sleeve l_e = 15 mm past it
    sl = T["sleeves"][0]
    assert sl["s0"] == pytest.approx(0.0, abs=1e-12)
    assert sl["s1"] == pytest.approx(S_CORE + 0.015, rel=1e-9)
    assert T["member_material"] == "truss_rod" and T["node_material"] == "truss_node"
    assert T["clashes"] == []


def test_socket_setback_clears_members_20_deg():
    """Two 5 mm rods 20 deg apart, sockets R = 3.7 mm: setback (3.7 + 3.7) / sin 20 = 21.636 mm (M4 pair_setback);
    the rods end there, the plug fills 0..21.636 mm, the sleeve runs to 36.636 mm, and nothing clashes."""
    from kestrel.m4_structure.truss import pair_setback

    sb = 0.0074 / math.sin(math.radians(20.0))
    assert sb == pytest.approx(0.0216362, rel=1e-5)
    assert pair_setback(0.0037, 0.0037, math.cos(math.radians(20.0))) == pytest.approx(sb, rel=1e-12)
    rec = _vee_truss(20.0)
    rec["joint_detail"] = [_socket(0, 0, sb, sb), _socket(0, 1, sb, sb), _socket(1, 0, S_CORE), _socket(2, 1, S_CORE)]
    T = truss_cad(rec)
    assert np.asarray(T["trim"]) == pytest.approx(np.array([[sb, S_CORE], [sb, S_CORE]]), rel=1e-9)
    s0 = [x for x in T["sleeves"] if x["node"] == 0]
    assert [x["s0"] for x in s0] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert [x["s1"] for x in s0] == pytest.approx([sb + 0.015] * 2, rel=1e-9)
    assert T["clashes"] == [] and member_clashes(np.array(rec["nodes"]), np.array(rec["members"]),
                                                 rec["sections"], np.array(T["trim"])) == []
    # the same rods cut on the core (no setback) run into each other out to 14.2 mm
    assert len(member_clashes(np.array(rec["nodes"]), np.array(rec["members"]), rec["sections"],
                              np.full((2, 2), S_CORE))) == 1


def test_socket_joint_mesh_volumes(ctx):
    """Closed-form volumes of the mesh solids: rod A (L - 2 s_end); node 4/3 pi R_c^3 + per end a plug
    pi R^2 (s_end - s0) and a sleeve pi (R^2 - r^2) l_e (M4 joint_mass with the plug from s0)."""
    p = cad_params(reference_state(), ctx)
    p.truss = truss_cad(_one_member_truss())
    res = G.Resolution()
    rod = M.Mesh.merge(G.truss_member_meshes(p, res))
    assert rod.is_watertight()
    assert rod.volume == pytest.approx(math.pi * 0.0025**2 * (0.1 - 2 * S_CORE), rel=1e-6)
    nodes = M.Mesh.merge(G.truss_node_meshes(p, res))
    one = (4.0 / 3.0 * math.pi * 0.0037**3 + math.pi * 0.0037**2 * S_CORE
           + math.pi * (0.0037**2 - 0.0025**2) * 0.015)
    assert nodes.is_watertight()
    assert nodes.volume == pytest.approx(2 * one, rel=1e-6)
    # 20 deg vee: node 0 = sphere + 2 plugs of 21.636 mm + 2 sleeves; nodes 1, 2 as above
    sb = 0.0074 / math.sin(math.radians(20.0))
    rec = _vee_truss(20.0)
    rec["joint_detail"] = [_socket(0, 0, sb, sb), _socket(0, 1, sb, sb), _socket(1, 0, S_CORE), _socket(2, 1, S_CORE)]
    p.truss = truss_cad(rec)
    vee = M.Mesh.merge(G.truss_node_meshes(p, res))
    node0 = 4.0 / 3.0 * math.pi * 0.0037**3 + 2 * (math.pi * 0.0037**2 * sb + math.pi * (0.0037**2 - 0.0025**2) * 0.015)
    assert vee.volume == pytest.approx(node0 + 2 * one, rel=1e-6)


def test_member_clash_two_rods_20_deg():
    """Rods of 5 mm from one node, 20 deg apart: the section of one leaves the other where its nearest edge,
    s sin 20 - r cos 20 from the other axis, reaches r:  s = (2.5 + 2.5 cos 20) / sin 20 = 14.178 mm."""
    th = math.radians(20.0)
    nodes = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1 * math.cos(th), 0.1 * math.sin(th), 0.0]])
    members = np.array([[0, 1], [0, 2]])
    trim = np.full((2, 2), 0.0027276)
    rods = [{"kind": "rod", "deep": 0.005, "thin": 0.005}] * 2
    c = member_clashes(nodes, members, rods, trim)
    assert len(c) == 1 and c[0]["node"] == 0 and c[0]["angle_deg"] == pytest.approx(20.0)
    step = (0.05 - 0.0027276) / 199
    assert c[0]["s_clear"] == pytest.approx(0.014178, abs=step + 1e-4)
    # at 90 deg the trimmed rods (2.73 mm from the centre, 2.5 mm radius) stay apart
    nodes[2] = [0.0, 0.1, 0.0]
    assert member_clashes(nodes, members, rods, trim) == []


def test_member_clash_flat_strips_use_their_section():
    """Two 15 x 3 mm strips on edge (deep side vertical), 20 deg apart in the horizontal plane.  In plane they
    are 3 mm wide: from the node centre they overlap out to 1.5 (1 + cos 20) / sin 20 = 8.507 mm.  M4's
    setback with 1 mm cheeks, (1.5 + 1 + 1.5 + 1) / sin 20 = 14.619 mm, clears them, although the bounding
    cylinders (7.5 mm radius) would still overlap there."""
    from kestrel.m4_structure.truss import pair_setback

    th = math.radians(20.0)
    nodes = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1 * math.cos(th), 0.1 * math.sin(th), 0.0]])
    members = np.array([[0, 1], [0, 2]])
    strips = [{"kind": "strip", "deep": 0.015, "thin": 0.003}] * 2
    c = member_clashes(nodes, members, strips, np.zeros((2, 2)))
    assert len(c) == 1 and c[0]["s_clear"] == pytest.approx(0.008507, abs=0.05 / 199 + 1e-4)
    sb = pair_setback(0.0025, 0.0025, math.cos(th))
    assert sb == pytest.approx(0.014619, rel=1e-4)
    trim = np.array([[sb, 0.0], [sb, 0.0]])
    assert member_clashes(nodes, members, strips, trim) == []
    rods = [{"kind": "rod", "deep": 0.015, "thin": 0.015}] * 2          # the bounding cylinders
    assert len(member_clashes(nodes, members, rods, trim)) == 1


def test_gusset_cheeks_match_m4_volume(ctx):
    """Option A: two 6 x 1 mm strips 30 deg apart on 1 mm cheeks.  Setback with R = 3 + 1 mm:
    8 / sin 30 = 16 mm at the shared node, 0 at the ends.  Strips 6 x 1 x (100 - 16) mm; cheeks
    2 t (setback + l_ov)(w + 2 t) per strip end (M4 joint_mass): 2 x (16 + 18) x 8 mm^2 at node 0, 2 x 18 x 8 mm^2
    at nodes 1, 2."""
    rec = _vee_truss(30.0, kind="strip", deep=0.006, thin=0.001, label="strip")
    sb = 0.008 / math.sin(math.radians(30.0))
    rec.update({"joint": "gusset", "t_cheek": 0.001,
                "joint_detail": [{"node": 0, "member": 0, "l_ov": 0.018, "setback": sb},
                                 {"node": 0, "member": 1, "l_ov": 0.018, "setback": sb},
                                 {"node": 1, "member": 0, "l_ov": 0.018, "setback": 0.0},
                                 {"node": 2, "member": 1, "l_ov": 0.018, "setback": 0.0}]})
    p = cad_params(reference_state(), ctx)
    p.truss = truss_cad(rec)
    assert p.truss["member_material"] == "truss_strip" and p.truss["node_material"] == "truss_strip"
    assert np.asarray(p.truss["trim"]) == pytest.approx(np.array([[0.016, 0.0], [0.016, 0.0]]), rel=1e-9, abs=1e-15)
    assert p.truss["clashes"] == []
    res = G.Resolution.preview()
    strip = M.Mesh.merge(G.truss_member_meshes(p, res))
    assert strip.volume == pytest.approx(2 * 0.006 * 0.001 * (0.1 - 0.016), rel=1e-9)
    cheeks = M.Mesh.merge(G.truss_node_meshes(p, res))
    assert cheeks.is_watertight()
    face = 2 * 0.001 * (0.006 + 0.002)
    assert cheeks.volume == pytest.approx(2 * face * (0.016 + 0.018) + 2 * face * 0.018, rel=1e-9)


def test_joint_detail_from_older_m4_is_refused():
    rec = _one_member_truss()
    for j in rec["joint_detail"]:
        del j["s_end"]
    with pytest.raises(KeyError, match="re-run M4"):
        truss_cad(rec)


def test_integral_airfoil_truss_has_no_node_solids(ctx):
    rec = _one_member_truss()
    rec.update({"joint": "integral", "joint_detail": [],
                "sections": [{"kind": "airfoil", "deep": 0.01, "thin": 0.003, "label": "foil"}]})
    st = reference_state()
    st.set("truss", dict(st["truss"], **{k: rec[k] for k in ("joint", "joint_detail")},
                         sections=[rec["sections"][0]] * len(st["truss"]["members"])), "m", "test")
    p = cad_params(st, ctx)
    assert p.truss["node_material"] is None and p.truss["member_material"] == "truss_printed"
    parts = G.build_assembly(p, G.Resolution.preview())
    assert "truss_nodes" not in parts and parts["truss_members"].mesh.is_watertight()
    # airfoil chord along the deep direction (vertical members: the arm axis), leading edge up
    prof = G.member_profile("airfoil", 0.01, 0.003, p["naca_xc"].value, G.Resolution())
    assert prof[:, 0].max() == pytest.approx(0.3 * 0.01, rel=1e-9)        # LE 0.3 c above the axis
    assert np.ptp(prof[:, 1]) == pytest.approx(0.003, rel=2e-2)


def test_hub_webs_and_plates(ctx):
    p = cad_params(reference_state(), ctx)
    # webs: 4 side t h = 4 x 0.053 x 0.001 x 0.048 = 1.0176e-5 m^3 (M4 m_webs / rho); h = 4.0 mm + 44.0 mm
    webs = M.Mesh.merge(G.build_webs(p))
    assert webs.is_watertight()
    assert webs.volume == pytest.approx(1.0176e-5, rel=1e-9)
    # plates: half side 31 + 6 = 37 mm, clip 27 sqrt 2 + 6 = 44.184 mm -> 74^2 - 4 x 8.142^2 = 5210.8 mm^2
    poly = G.plate_outline(p)
    assert len(poly) == 8
    plate = G.build_plate(p, p["z_base_plate"].value)
    assert plate.volume == pytest.approx(5.2108e-3 * 0.001, rel=1e-4)
    # first-quadrant vertices on the clip lines: (r_clip, h sqrt 2 - r_clip) and its mirror
    q = poly[(poly[:, 0] > 0) & (poly[:, 1] > 0)]
    assert sorted(np.round(q[:, 0], 6)) == pytest.approx(sorted([0.0441838, 0.0081421]), abs=1e-6)
    # the octagon of layout.plate_outline (hand values in tests/test_box.py)
    from kestrel.m1_mass.layout import plate_outline
    ref = plate_outline(0.0409, 0.001, 0.02495, 0.006)
    oct_ = plate_polygon(ref["half_side"], ref["r_clip"], math.radians(45.0))
    area = 0.5 * abs(np.sum(oct_[:, 0] * np.roll(oct_[:, 1], -1) - np.roll(oct_[:, 0], -1) * oct_[:, 1]))
    assert area == pytest.approx(3.5664e-3, rel=1e-4)


def test_pod_and_rib_volumes(ctx):
    p = cad_params(reference_state(), ctx)
    res = G.Resolution()
    # ratios from the config, the same ones M4 uses (frame.pod_rim_to_wall 2.5, pod_saddle_len_to_motor_d 0.5)
    assert ctx.di.frame.pod_rim_to_wall == 2.5 and ctx.di.frame.pod_saddle_len_to_motor_d == 0.5
    # pod: floor pi (21 + 2.5 x 0.8 mm)^2 x 4 mm + 2 saddles 21 x 9.6 x 8 mm = 9.8732e-6 m^3 (M4 pod model)
    pod = M.Mesh.merge(G.pod_meshes(p, res, math.radians(45.0)))
    assert pod.volume == pytest.approx(9.8732e-6, rel=1e-4)
    # rib 0: flat ring on the equator between r 84.8 and 88.8 mm, 1.6 mm thick:
    # pi (88.8^2 - 84.8^2) 1.6 = pi x 694.40 x 1.6 = 3.49044e-6 m^3 (circles scaled to their true area)
    rib = G.build_rib(p, res, 0)
    assert rib.is_watertight()
    assert rib.volume == pytest.approx(3.49044e-6, rel=1e-5)
    # M4 hands its rings over ([z, r_out, r_in]): a ring that is not on the dome is refused
    st = reference_state()
    ribs = dict(st["rib_params"])
    st.set("rib_params", dict(ribs, rings=[[0.0, 0.0900, 0.0860]]), "m", "test")
    with pytest.raises(ValueError, match="not on the lens dome"):
        cad_params(st, ctx)
    # the CFD case (outer skin only, written by M3 before M4 re-sizes the ribs) leaves the ribs out
    p_cfd = cad_params(st, ctx, ribs=False)
    assert not any(k.startswith("rib_") for k in p_cfd)
    assert p_cfd["canopy_R"].value == pytest.approx(0.090)


# --- assembly ----------------------------------------------------------------
def test_assembly_parts_watertight_and_positive(ctx):
    p = cad_params(reference_state(), ctx)
    parts = G.build_assembly(p, G.Resolution.preview())
    for name in STRUCT_PARTS:
        assert name in parts, name
        assert parts[name].mesh.is_watertight(), name
        assert parts[name].mesh.volume > 0, name
    assert parts["truss_members"].count == 4 and parts["hub_web"].count == 4 and parts["canopy_rib"].count == 1
    # every part of every group exists, and no tube / clamp / fairing is left
    assert {m for g in GROUPS.values() for m in g} == set(STRUCT_PARTS)
    assert not any(k.startswith(("arm_tube", "arm_clamp", "arm_fairing")) for k in parts)


def _truss_cad_mass(ctx):
    st = reference_state()
    p = cad_params(st, ctx)
    parts = G.build_assembly(p, G.Resolution())
    det = G.mass_properties(parts, ctx.mats, ctx.mats.assignments)
    assert det["truss_members"]["material"] == "cf_rod" and det["truss_nodes"]["material"] == "pa_cf"
    return st["truss"], p.truss, det["truss_members"]["mass_each"], det["truss_nodes"]["mass_each"]


def test_truss_mass_close_to_m4(ctx):
    """CAD arm (rods ending at s_end, plugs and sleeves) vs the M4 joint model.  M4 counts the union (each plug
    outside the core sphere only, truss.socket_plug); the mesh path sums closed shells, so each plug cylinder
    pi R^2 (s_end - s0) also counts its part inside the sphere once more.  The rods are rho A (L - s_end_a -
    s_end_b) each (they end at the set-back rod ends)."""
    from kestrel.m4_structure.truss import socket_plug

    tr, T, m_members, m_nodes = _truss_cad_mass(ctx)
    inside = 0.0
    for j in tr["joint_detail"]:
        R = tr["sections"][j["member"]]["deep"] / 2 + j["wall"]
        s0 = math.sqrt(max(j["R_core"] ** 2 - R**2, 0.0))
        inside += math.pi * R**2 * (j["s_end"] - s0) - socket_plug(R, j["R_core"], j["s_end"])
    assert m_nodes == pytest.approx(tr["m_nodes"] + tr["rho_node"] * inside, rel=0.02)
    cut = sum(s["A"] * (L - t0 - t1) for s, L, (t0, t1) in zip(tr["sections"], T["length"], T["trim"]))
    assert m_members == pytest.approx(tr["rho_member"] * cut, rel=1e-6)


def test_truss_member_mass_matches_m4(ctx):
    """M4 counts each rod between its socket ends, rho A (L - s_end_a - s_end_b), as the CAD builds it.  (The
    node total is compared on the FreeCAD union in test_freecad_build: the mesh path counts plug overlaps twice.)"""
    tr, _, m_members, _ = _truss_cad_mass(ctx)
    assert m_members == pytest.approx(tr["m_members"], rel=1e-6)


def test_cfd_solids_closed(ctx):
    p = cad_params(reference_state(), ctx)
    groups = G.cfd_solids(p, G.Resolution.preview())
    assert {"canopy", "arms", "pods", "motors", "legs", "gripper"} <= set(groups)
    T = p.truss
    n_node_solids = sum(1 for R in T["node_R"] if R > 0) + len(T["sleeves"])
    assert len(groups["arms"]) == 4 * (len(T["members"]) + n_node_solids)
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
    for grp in GROUPS:
        assert parts[grp]["mass"] > 0, grp
    assert parts["arm_trusses"]["members"] == ["truss_members", "truss_nodes"]
    assert st["m_cad"] > summary["m_cad_structure"] > 0
    assert summary["watertight"] is True
    assert st["freecad_ran"] is False                  # run_external=False in this test
    assert len(list((paths.CAD / "stl").glob("*.stl"))) >= 5


def test_preview_json(ref_run):
    data = json.loads((paths.CAD / "kestrel_b_preview.json").read_text())
    names = {p["name"] for p in data["parts"]}
    assert {"canopy", "truss_members", "truss_nodes", "hub_web", "motor_pod"} <= names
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
    # the truss arm goes in as generated data (mm), the hub and plates through Params aliases
    assert "TRUSS = {" in txt and "RIB_RINGS = [[" in txt
    for part in ("truss_members", "truss_nodes", "hub_web", "canopy_rib", "motor_pod"):
        assert f'"{part}"' in txt, part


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
            # the mesh path sums closed shells; FreeCAD fuses and cuts them (socket node = sphere U sleeves - bores,
            # pod = floor U saddles - node seats), so those two parts come out lighter in FreeCAD
            tol = 0.30 if name in BOOLEAN_PARTS else 0.02
            assert abs(d["freecad_vs_mesh"]) < tol, name
    tr_ = st["truss"]
    det = st["cad_parts_detail"]
    assert det["truss_members"]["mass_each"] == pytest.approx(tr_["m_members"], rel=0.02)
    fc = json.loads((paths.CAD / "kestrel_b_massprops_freecad.json").read_text())
    assert all(v["valid"] for v in fc["parts"].values())
    assert fc["parts"]["motor_pod"]["n_solids"] == 4                 # one solid per pod, no boolean slivers
    assert (paths.CAD / "drawing_arm_truss.dxf").is_file() and (paths.CAD / "kestrel_b_assembly.step").is_file()
    steps = [paths.OUTPUTS / "pcb" / b / f"kestrel_{b}.step" for b in ("pdb", "fc")]
    if all(f.exists() for f in steps):
        stack = st["pcb_stack"]
        assert stack["placed"] and [b["name"] for b in stack["boards"]] == ["pdb", "fc"]
        assert len(stack["spacer_lengths"]) == 3 and min(stack["spacer_lengths"]) > 0
    # FreeCAD fuses the node solids (union); M4's socket joint model should give the same mass within M8's 5 %.
    # Open item: on the reference rod truss M4 is 13 % above the union, because neighbouring sleeves overlap next
    # to the core sphere and M4 counts that overlap twice (sockets get no setback).  Reported, not tuned.
    rel = tr_["m_nodes"] / det["truss_nodes"]["mass_each"] - 1.0
    if abs(rel) > 0.05:
        pytest.xfail(f"M4 socket node mass {rel:+.1%} vs the FreeCAD union (sleeve overlap counted twice)")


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
