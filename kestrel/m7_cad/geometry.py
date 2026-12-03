"""Pure-numpy CAD of KESTREL-B (truss frame).

Builds the same parts as the FreeCAD macro from the same parameter set
(:func:`kestrel.m7_cad.params.cad_params`), as watertight triangle meshes.  It is
used to

* compute volume, mass and CG of every solid when FreeCAD is not installed
  (closing the M7 -> M1 mass loop),
* export STL for slicing and for CFD meshing,
* feed the web preview and the three-view plot.

A part is a set of closed shells.  Where shells of one part overlap (the socket
plugs of a node and its core sphere or each other, a pod saddle over its node) the
mesh volume counts the overlap twice, as the M4 mass model does; the FreeCAD macro
fuses and cuts them, so its volume is the exact one (``freecad_vs_mesh`` in the
results).

Frame: body frame of docs/INTERFACES.md (x forward, y left, z up, origin on the
top-chord plane of the truss arms).  Arm frame: x along the arm from the root
nodes, z up; body = Rz(psi) (arm + r_root x).  All lengths in metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import mesh as M
from .params import P, arm_angles, canopy_factor, canopy_stations, naca00_loop, plate_polygon


@dataclass
class Resolution:
    """Mesh resolution (counts, not geometry)."""
    circ: int = 64          # points around circles / ellipses
    stations: int = 41      # canopy loft stations
    naca: int = 40          # points per NACA surface
    revolve: int = 24       # profile stations for revolved parts (spheres included)
    rod: int = 24           # points around a truss rod or sleeve

    @classmethod
    def preview(cls) -> "Resolution":
        return cls(circ=28, stations=19, naca=14, revolve=10, rod=12)


@dataclass
class Part:
    name: str
    mesh: M.Mesh
    material: str | None          # materials.yaml assignment key; None for reference bodies
    count: int = 1
    structural: bool = True       # False: reference body (bought part, visual only)
    exterior: bool = True         # included in the combined STL for CFD
    color: str = "#999999"
    unit_mesh: M.Mesh | None = None   # one instance (for slicing STL)
    notes: list[str] = field(default_factory=list)


COLORS = {
    "canopy": "#D9D9D9",
    "canopy_rib": "#BDBDBD",
    "truss_members": "#2B2B2B",
    "truss_nodes": "#0072BD",
    "hub_web": "#5A5A5A",
    "base_plate": "#3A3A3A",
    "top_plate": "#3A3A3A",
    "motor_pod": "#4DBEEE",
    "leg_fin": "#77AC30",
    "gripper_fairing": "#EDB120",
    "gripper_disc": "#D95319",
    "motor": "#A2142F",
    "prop_disk": "#B0B0B0",
    "battery": "#4D4D4D",
    "fc": "#2E8B57",
    "pcb_pdb": "#2E8B57",
    "pcb_fc": "#1F5FA8",
    "stack_spacers": "#C8C8C8",
    "blower": "#8C564B",
    "payload": "#9ACD32",
}

# parts that are not truss parts: materials.yaml assignment key = part name
FIXED_MATERIAL = ["canopy", "canopy_rib", "hub_web", "base_plate", "top_plate", "motor_pod", "leg_fin",
                  "gripper_fairing", "gripper_disc"]


def part_materials(p: dict[str, P]) -> dict[str, str]:
    """materials.yaml assignment key of every structural part."""
    out = {k: k for k in FIXED_MATERIAL}
    out["truss_members"] = p.truss["member_material"]
    if p.truss["node_material"]:
        out["truss_nodes"] = p.truss["node_material"]
    return out


def _v(p: dict[str, P], k: str) -> float:
    return p[k].value


# ---------------------------------------------------------------------------
# primitives with the true volume (polygon radius scaled to the circle's area)
# ---------------------------------------------------------------------------

def _k_circle(n: int) -> float:
    """Radius factor that gives an n-gon the area of its circle."""
    return math.sqrt(2.0 * math.pi / (n * math.sin(2.0 * math.pi / n)))


@lru_cache(maxsize=16)
def _k_sphere(n_circ: int, n_st: int) -> float:
    th = np.linspace(0.0, np.pi, n_st)
    unit = M.revolve(np.sin(th), -np.cos(th), n=n_circ)
    return (4.0 / 3.0 * math.pi / unit.volume) ** (1.0 / 3.0)


def sphere(R: float, centre, res: Resolution) -> M.Mesh:
    n_st = max(res.revolve, 6)
    th = np.linspace(0.0, np.pi, n_st)
    Rk = R * _k_sphere(res.circ, n_st)
    return M.revolve(Rk * np.sin(th), -Rk * np.cos(th), n=res.circ, centre=centre)


def rod(r: float, s0: float, s1: float, n: int, origin, axis) -> M.Mesh:
    return M.cylinder(r * _k_circle(n), s0, s1, n=n, centre=origin, axis=axis)


def sleeve(r_out: float, r_in: float, s0: float, s1: float, n: int, origin, axis) -> M.Mesh:
    k = _k_circle(n)
    return M.tube(r_out * k, r_in * k, s0, s1, n=n, origin=origin, axis=axis)


def _to_body(m: M.Mesh, psi: float, r_root: float) -> M.Mesh:
    """Arm frame -> body frame: shift by r_root along x, turn by psi about z."""
    R = M.rot_z(psi)
    return m.transformed(R, R @ np.array([r_root, 0.0, 0.0]))


# ---------------------------------------------------------------------------
# canopy and ribs
# ---------------------------------------------------------------------------

def canopy_sections(p: dict[str, P], res: Resolution):
    """Stations (x positions) and semi-axes of the outer and inner (shell) surfaces."""
    L, W, H, t = _v(p, "canopy_L"), _v(p, "canopy_W"), _v(p, "canopy_H"), _v(p, "canopy_t")
    xm = _v(p, "canopy_xmax")
    xi = canopy_stations(res.stations, xm, _v(p, "canopy_tip_xi"))
    f = canopy_factor(xi, xm, _v(p, "canopy_nnose"), _v(p, "canopy_ntail"))
    x = _v(p, "canopy_xc") + (xm - xi) * L  # nose at +x, max-thickness station at x = x_center
    a, b = f * W / 2.0, f * H / 2.0
    ai, bi = a - t, b - t
    inner = (ai > t) & (bi > t)
    return x, a, b, ai, bi, inner


def _ellipse_loop(x: float, a: float, b: float, zc: float, n: int) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([np.full(n, x), a * np.cos(th), zc + b * np.sin(th)])


def _canopy_frame(p: dict[str, P], m: M.Mesh) -> M.Mesh:
    """Nose-up incidence = rotation about +y by -inc around the canopy axis (x-forward, z-up frame)."""
    zc = _v(p, "canopy_zc")
    R = M.rot_y(-math.radians(_v(p, "canopy_inc")))
    c = np.array([0.0, 0.0, zc])
    return M.Mesh((m.vertices - c) @ R.T + c, m.faces)


def build_canopy(p: dict[str, P], res: Resolution) -> M.Mesh:
    x, a, b, ai, bi, inner = canopy_sections(p, res)
    zc = _v(p, "canopy_zc")
    outer = M.loft([_ellipse_loop(xx, aa, bb, zc, res.circ) for xx, aa, bb in zip(x, a, b)])
    idx = np.where(inner)[0]
    parts = [outer]
    if len(idx) >= 2:
        inn = M.loft([_ellipse_loop(x[i], ai[i], bi[i], zc, res.circ) for i in idx])
        parts.append(inn.flipped())
    return _canopy_frame(p, M.Mesh.merge(parts))


def rib_count(p: dict[str, P]) -> int:
    return int(round(_v(p, "rib_n"))) if "rib_n" in p else 0


def build_rib(p: dict[str, P], res: Resolution, k: int) -> M.Mesh | None:
    """Ring rib k: inside the skin (outer edge on the inner skin surface), rib_depth deep, rib_t thick."""
    L, W, H, t = _v(p, "canopy_L"), _v(p, "canopy_W"), _v(p, "canopy_H"), _v(p, "canopy_t")
    xi, f = _v(p, f"rib_xi_{k:02d}"), _v(p, f"rib_f_{k:02d}")
    d, tr = _v(p, "rib_depth"), _v(p, "rib_t")
    ao, bo = f * W / 2.0 - t, f * H / 2.0 - t
    ai, bi = ao - d, bo - d
    if ai <= 0.0 or bi <= 0.0:
        return None
    x = _v(p, "canopy_xc") + (_v(p, "canopy_xmax") - xi) * L
    th = np.linspace(0.0, 2.0 * np.pi, res.circ, endpoint=False)
    outer = np.column_stack([ao * np.cos(th), bo * np.sin(th)])
    inner = np.column_stack([ai * np.cos(th), bi * np.sin(th)])
    ring = M.extrude_ring(outer, inner, x - tr / 2.0, x + tr / 2.0, origin=(0.0, 0.0, _v(p, "canopy_zc")),
                          e_u=(0, 1, 0), e_v=(0, 0, 1), axis=(1, 0, 0))
    return _canopy_frame(p, ring)


# ---------------------------------------------------------------------------
# truss arm (arm frame)
# ---------------------------------------------------------------------------

def member_profile(kind: str, deep: float, thin: float, xc: float, res: Resolution) -> np.ndarray:
    """Section outline in (deep direction, thin direction); airfoil leading edge at +deep."""
    if kind == "rod":
        return M.circle(deep / 2.0 * _k_circle(res.rod), res.rod)
    if kind == "strip":
        return np.array([[-deep / 2, -thin / 2], [deep / 2, -thin / 2], [deep / 2, thin / 2], [-deep / 2, thin / 2]])
    if kind == "airfoil":
        loop = naca00_loop(deep, thin / deep, res.naca)
        return np.column_stack([xc * deep - loop[:, 0], loop[:, 1]])
    raise ValueError(kind)


def _member_basis(T: dict, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = np.asarray(T["axis"][i])
    dd = np.asarray(T["deep_dir"][i])
    return ax, dd, np.cross(ax, dd)


def truss_member_meshes(p: dict[str, P], res: Resolution) -> list[M.Mesh]:
    """One closed prism per member, between the trimmed ends (arm frame)."""
    T, xc = p.truss, _v(p, "naca_xc")
    out = []
    for i, (a, _) in enumerate(T["members"]):
        ax, dd, tv = _member_basis(T, i)
        s0, s1 = T["trim"][i]
        prof = member_profile(T["kind"][i], T["deep"][i], T["thin"][i], xc, res)
        out.append(M.extrude(prof, s0, T["length"][i] - s1, origin=T["nodes"][a], e_u=dd, e_v=tv, axis=ax))
    return out


def _end_dir(T: dict, i: int, end: int) -> np.ndarray:
    """Unit vector along member i pointing away from its node at `end` (0: first node, 1: second)."""
    ax = np.asarray(T["axis"][i])
    return ax if end == 0 else -ax


def truss_node_meshes(p: dict[str, P], res: Resolution, solid_sleeves: bool = False) -> list[M.Mesh]:
    """Joint solids of one arm (arm frame): socket core spheres, plugs and sleeves, or gusset cheeks.

    Socket end: solid plug of the socket radius from where it leaves the core (s0) to the rod end (trim,
    M4 s_end), then the sleeve to s1 = s_end + l_e.  Gusset: two cheeks from the node centre to the strip
    end (trim, M4 setback) plus l_ov.
    solid_sleeves: plug + sleeve as one full cylinder (outer surface only, for CFD)."""
    T = p.truss
    out = []
    if T["joint"] == "socket":
        for n, R in enumerate(T["node_R"]):
            if R > 0.0:
                out.append(sphere(R, T["nodes"][n], res))
        for s in T["sleeves"]:
            d = _end_dir(T, s["member"], s["end"])
            c = T["nodes"][s["node"]]
            s_end = T["trim"][s["member"]][s["end"]]
            if solid_sleeves:
                out.append(rod(s["r_out"], s["s0"], s["s1"], res.rod, c, d))
                continue
            if s_end > s["s0"]:
                out.append(rod(s["r_out"], s["s0"], s_end, res.rod, c, d))
            out.append(sleeve(s["r_out"], s["r_in"], s_end, s["s1"], res.rod, c, d))
    elif T["joint"] == "gusset":
        for c in T["cheeks"]:
            i = c["member"]
            _, dd, tv = _member_basis(T, i)
            d = _end_dir(T, i, c["end"])
            h, t = c["w"] / 2.0 + c["t"], c["t"]
            for sgn in (+1.0, -1.0):
                v0, v1 = sgn * c["thin"] / 2.0, sgn * (c["thin"] / 2.0 + t)
                rect = np.array([[-h, v0], [h, v0], [h, v1], [-h, v1]])
                out.append(M.extrude(rect, 0.0, T["trim"][i][c["end"]] + c["l_ov"], origin=T["nodes"][c["node"]],
                                     e_u=dd, e_v=tv, axis=d))
    return out


# ---------------------------------------------------------------------------
# hub box girder and plates
# ---------------------------------------------------------------------------

def build_webs(p: dict[str, P]) -> list[M.Mesh]:
    """Four webs, web k facing arm k, between the plates.  Webs 0 and 2 run past the corners (side + t),
    webs 1 and 3 stop inside them (side - t): a closed box with 4 side t h of material (M4 m_webs)."""
    a, t = _v(p, "hub_side"), _v(p, "t_web")
    z0, z1 = _v(p, "z_web_lo"), _v(p, "z_web_hi")
    out = []
    for k, psi in enumerate(arm_angles(4)):
        n = np.array([math.cos(psi), math.sin(psi)])
        tv = np.array([-math.sin(psi), math.cos(psi)])
        half = (a + (t if k % 2 == 0 else -t)) / 2.0
        c = n * a / 2.0
        rect = np.array([c - n * t / 2 - tv * half, c + n * t / 2 - tv * half, c + n * t / 2 + tv * half,
                         c - n * t / 2 + tv * half])
        out.append(M.extrude(rect, z0, z1))
    return out


def plate_outline(p: dict[str, P]) -> np.ndarray:
    return plate_polygon(_v(p, "plate_half_side"), _v(p, "plate_r_clip"), math.radians(_v(p, "arm_psi0")),
                         int(round(_v(p, "n_rotors"))))


def build_plate(p: dict[str, P], z_mid: float) -> M.Mesh:
    t = _v(p, "plate_t")
    return M.extrude(plate_outline(p), z_mid - t / 2.0, z_mid + t / 2.0)


# ---------------------------------------------------------------------------
# motor pods, motors, props
# ---------------------------------------------------------------------------

def pod_meshes(p: dict[str, P], res: Resolution, psi: float) -> list[M.Mesh]:
    """Floor disc under the motor plus a saddle over each tip top node (M4 pod model)."""
    d = np.array([math.cos(psi), math.sin(psi), 0.0])
    z0, t = _v(p, "pod_z0"), _v(p, "pod_t")
    floor = rod(_v(p, "pod_r"), z0, z0 + t, res.circ, d * _v(p, "r_motor"), (0, 0, 1))
    out = [floor]
    xl, hl, hw = _v(p, "truss_L"), _v(p, "saddle_len") / 2.0, _v(p, "saddle_w") / 2.0
    for sgn in (+1.0, -1.0):
        y = sgn * _v(p, "b_tip") / 2.0
        box = M.box((xl - hl, y - hw, -z0), (xl + hl, y + hw, z0))
        out.append(_to_body(box, psi, _v(p, "r_root")))
    return out


def build_motor(p, res, psi) -> M.Mesh:
    d = np.array([math.cos(psi), math.sin(psi), 0.0])
    z0 = _v(p, "pod_z0") + _v(p, "pod_t")
    return M.cylinder(_v(p, "motor_d") / 2.0, z0, z0 + _v(p, "motor_h"), n=res.circ, centre=d * _v(p, "r_motor"))


def build_prop(p, res, psi) -> M.Mesh:
    d = np.array([math.cos(psi), math.sin(psi), 0.0])
    zr = _v(p, "z_rotor")
    t = _v(p, "prop_t")
    return M.cylinder(_v(p, "prop_D") / 2.0, zr - t / 2.0, zr + t / 2.0, n=res.circ, centre=d * _v(p, "r_motor"))


# ---------------------------------------------------------------------------
# legs
# ---------------------------------------------------------------------------

def leg_loops(p: dict[str, P], res: Resolution, x0: float, y0: float):
    c, tc = _v(p, "leg_chord"), _v(p, "leg_tc")
    loop = naca00_loop(c, tc, res.naca)
    u = _v(p, "naca_xc") * c - loop[:, 0] + x0       # LE forward (+x)
    v = loop[:, 1]
    zb = _v(p, "leg_z_bottom")
    zt = zb + _v(p, "leg_h")
    half_t = tc * c / 2.0
    s_notch = max((half_t - _v(p, "notch_depth")) / half_t, _v(p, "notch_min"))
    zn1 = zt - _v(p, "notch_z_frac") * _v(p, "leg_h")
    zn0 = zn1 - _v(p, "notch_h")
    levels = [(zb, 1.0), (zn0, 1.0), (zn0, s_notch), (zn1, s_notch), (zn1, 1.0), (zt, 1.0)]
    return [np.column_stack([u, y0 + s * v, np.full(len(u), z)]) for z, s in levels]


def build_leg(p, res, i) -> M.Mesh:
    return M.loft(leg_loops(p, res, _v(p, f"leg{i}_x"), _v(p, f"leg{i}_y")))


# ---------------------------------------------------------------------------
# gripper and reference bodies
# ---------------------------------------------------------------------------

def build_gripper_disc(p, res) -> M.Mesh:
    zf, t = _v(p, "z_face"), _v(p, "disc_t")
    r0 = _v(p, "r_0")
    # Bernoulli disc has a central inlet; the vortex cup (r_0 = 0) is closed
    disc = M.tube(_v(p, "R_g"), r0, zf, zf + t, n=res.circ) if r0 > 0 else M.cylinder(_v(p, "R_g"), zf, zf + t, n=res.circ)
    pads = []
    s = _v(p, "pad_size")
    rc = _v(p, "R_g") - s / 2.0
    for k in range(int(round(_v(p, "pad_count")))):
        th = 2.0 * math.pi * k / _v(p, "pad_count")
        cx, cy = rc * math.cos(th), rc * math.sin(th)
        sq = np.array([[-s / 2, -s / 2], [s / 2, -s / 2], [s / 2, s / 2], [-s / 2, s / 2]])
        sq = sq @ M.rot_z(th)[:2, :2].T + [cx, cy]
        pads.append(M.extrude(sq, zf - _v(p, "h_star"), zf))
    return M.Mesh.merge([disc] + pads)


def gripper_fairing_profile(p: dict[str, P], res: Resolution):
    z0 = _v(p, "z_face") + _v(p, "disc_t")
    zeta = np.linspace(0.0, 1.0, res.revolve)
    r_top = _v(p, "blower_d") / 2.0 + _v(p, "canopy_t")
    r_bot = _v(p, "R_g")
    r_out = r_top + (r_bot - r_top) * 0.5 * (1.0 + np.cos(np.pi * zeta))
    return z0 + zeta * _v(p, "gfair_h"), r_out, r_out - _v(p, "canopy_t")


def build_gripper_fairing(p, res) -> M.Mesh:
    z, ro, ri = gripper_fairing_profile(p, res)
    return M.revolve_ring(ro, ri, z, n=res.circ)


def build_blower(p, res) -> M.Mesh:
    z0 = _v(p, "z_face") + _v(p, "disc_t") + (_v(p, "gfair_h") - _v(p, "blower_l")) / 2.0
    return M.cylinder(_v(p, "blower_d") / 2.0, z0, z0 + _v(p, "blower_l"), n=res.circ)


def build_battery(p, res) -> M.Mesh:
    c = np.array([_v(p, "bat_x"), _v(p, "bat_y"), _v(p, "bat_z")])
    h = np.array([_v(p, "bat_L"), _v(p, "bat_W"), _v(p, "bat_H")]) / 2.0
    return M.box(c - h, c + h)


def build_fc(p, res) -> M.Mesh | None:
    if "fc_L" not in p:
        return None
    h = np.array([_v(p, "fc_L"), _v(p, "fc_W"), _v(p, "fc_H")]) / 2.0
    z = _v(p, "bat_z") + _v(p, "bat_H") / 2.0 + h[2]
    c = np.array([0.0, 0.0, z])
    return M.box(c - h, c + h)


def build_payload(p, res) -> M.Mesh:
    z1 = _v(p, "z_face") - _v(p, "h_star")
    return M.cylinder(_v(p, "payload_d") / 2.0, z1 - _v(p, "payload_t"), z1, n=res.circ)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def _psis(p: dict[str, P]) -> list[float]:
    return arm_angles(int(round(_v(p, "n_rotors"))))


def build_assembly(p: dict[str, P], res: Resolution | None = None) -> dict[str, Part]:
    res = res or Resolution()
    psis = _psis(p)
    r_root = _v(p, "r_root")
    mat = part_materials(p)
    parts: dict[str, Part] = {}

    def add(name, meshes, material, structural=True, exterior=True, notes=None):
        meshes = [m for m in meshes if m is not None]
        if not meshes:
            return
        parts[name] = Part(name, M.Mesh.merge(meshes), material, count=len(meshes), structural=structural,
                           exterior=exterior, color=COLORS.get(name, "#999999"), unit_mesh=meshes[0],
                           notes=list(notes or []))

    add("canopy", [build_canopy(p, res)], mat["canopy"])
    add("canopy_rib", [build_rib(p, res, k) for k in range(rib_count(p))], mat["canopy_rib"], exterior=False)
    members = M.Mesh.merge(truss_member_meshes(p, res))
    add("truss_members", [_to_body(members, s, r_root) for s in psis], mat["truss_members"],
        notes=[f"{p.truss['joint']} joints, sections {sorted(set(p.truss['label']))}"] + p.truss["notes"])
    if "truss_nodes" in mat:
        nodes = M.Mesh.merge(truss_node_meshes(p, res))
        add("truss_nodes", [_to_body(nodes, s, r_root) for s in psis], mat["truss_nodes"])
    add("hub_web", build_webs(p), mat["hub_web"], exterior=False)
    add("base_plate", [build_plate(p, _v(p, "z_base_plate"))], mat["base_plate"], exterior=False)
    add("top_plate", [build_plate(p, _v(p, "z_top_plate"))], mat["top_plate"], exterior=False)
    add("motor_pod", [M.Mesh.merge(pod_meshes(p, res, s)) for s in psis], mat["motor_pod"])
    leg_notes = []
    if _v(p, "notch_depth") >= _v(p, "leg_tc") * _v(p, "leg_chord") / 2.0:
        leg_notes.append("notch depth >= fin half-thickness; notch clamped to notch_min_fraction")
    add("leg_fin", [build_leg(p, res, i) for i in range(4) if f"leg{i}_x" in p], mat["leg_fin"], notes=leg_notes)
    add("gripper_fairing", [build_gripper_fairing(p, res)], mat["gripper_fairing"])
    add("gripper_disc", [build_gripper_disc(p, res)], mat["gripper_disc"])
    # reference bodies (bought parts / payload): visual and CFD only
    add("motor", [build_motor(p, res, s) for s in psis], None, structural=False)
    add("prop_disk", [build_prop(p, res, s) for s in psis], None, structural=False, exterior=False)
    add("battery", [build_battery(p, res)], None, structural=False, exterior=False)
    add("fc", [build_fc(p, res)], None, structural=False, exterior=False)
    add("blower", [build_blower(p, res)], None, structural=False, exterior=False)
    add("payload", [build_payload(p, res)], None, structural=False, exterior=False)
    return parts


# ---------------------------------------------------------------------------
# wetted solids for CFD (outer surfaces only, closed, may overlap each other)
# ---------------------------------------------------------------------------

def build_canopy_outer_solid(p: dict[str, P], res: Resolution) -> M.Mesh:
    x, a, b, _, _, _ = canopy_sections(p, res)
    zc = _v(p, "canopy_zc")
    return _canopy_frame(p, M.loft([_ellipse_loop(xx, aa, bb, zc, res.circ) for xx, aa, bb in zip(x, a, b)]))


def build_gripper_solid(p: dict[str, P], res: Resolution) -> list[M.Mesh]:
    z, ro, _ = gripper_fairing_profile(p, res)
    zf = _v(p, "z_face")
    return [M.revolve(ro, z, n=res.circ), M.cylinder(_v(p, "R_g"), zf, zf + _v(p, "disc_t"), n=res.circ)]


def cfd_solids(p: dict[str, P], res: Resolution | None = None) -> dict[str, list[M.Mesh]]:
    """Closed outer surfaces of every wetted body, grouped by CFD patch name.

    "arms" holds every truss member and joint solid (socket plug + sleeve as one full cylinder) of the four arms.
    Shell cavities, bores and internal parts are left out; the bodies overlap where they join
    (snappyHexMesh keeps the fluid region around all of them).  Rotors are not bodies here (Case 3
    models them as momentum sources).
    """
    res = res or Resolution()
    psis = _psis(p)
    r_root = _v(p, "r_root")
    arm = truss_member_meshes(p, res) + truss_node_meshes(p, res, solid_sleeves=True)
    groups: dict[str, list[M.Mesh]] = {"canopy": [build_canopy_outer_solid(p, res)], "arms": [], "pods": [],
                                       "motors": [], "legs": [], "gripper": build_gripper_solid(p, res)}
    for s in psis:
        groups["arms"] += [_to_body(m, s, r_root) for m in arm]
        groups["pods"] += pod_meshes(p, res, s)
        groups["motors"].append(build_motor(p, res, s))
    groups["legs"] = [build_leg(p, res, i) for i in range(4) if f"leg{i}_x" in p]
    return {k: v for k, v in groups.items() if v}


def mass_properties(parts: dict[str, Part], mats, assignments: dict[str, str]) -> dict[str, dict]:
    """Volume, mass and CG of every structural part (all instances together)."""
    out = {}
    for name, part in parts.items():
        if not part.structural:
            continue
        key = assignments[part.material or name]
        mat = mats.materials[key]
        vol = part.mesh.volume
        mass = mat.rho * vol * mat.infill_factor
        out[name] = {
            "volume": vol,
            "mass": mass,
            "mass_each": mass / part.count,
            "cg": part.mesh.centroid().tolist(),
            "material": key,
            "assignment": part.material or name,
            "count": part.count,
            "watertight": part.mesh.is_watertight(),
            "source": "mesh",
        }
    return out
