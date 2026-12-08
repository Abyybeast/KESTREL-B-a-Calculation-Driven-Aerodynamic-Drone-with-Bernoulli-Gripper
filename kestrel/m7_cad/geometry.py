"""Pure-numpy CAD of KESTREL-B (blade-arm frame).

Builds the same parts as the FreeCAD macro from the same parameter set
(:func:`kestrel.m7_cad.params.cad_params`), as watertight triangle meshes.  It is
used to

* compute volume, mass and CG of every solid when FreeCAD is not installed
  (closing the M7 -> M1 mass loop),
* export STL for slicing and for CFD meshing,
* feed the web preview and the three-view plot.

A part is a set of closed shells.  Where shells of one part overlap (a socket tab over
its sleeve) the mesh volume counts the overlap twice, as the M4 mass model does; the
FreeCAD macro fuses them and drills the socket bolts, so its volume is the exact one
(``freecad_vs_mesh`` in the results).

Frame: body frame of docs/INTERFACES.md (x forward, y left, z up, origin on the
leading edge of the blade arms).  Arm frame: x along the arm from the root clamp,
z up; body = Rz(psi) (arm + r_root x).  All lengths in metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import mesh as M
from .params import P, arm_angles, naca00_loop, plate_polygon, section_points


@dataclass
class Resolution:
    """Mesh resolution (counts, not geometry)."""
    circ: int = 64          # points around circles
    naca: int = 40          # points per NACA surface of the legs
    revolve: int = 24       # profile stations for revolved parts

    @classmethod
    def preview(cls) -> "Resolution":
        return cls(circ=28, naca=14, revolve=10)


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
    "arm_blade": "#2B2B2B",
    "arm_socket": "#0072BD",
    "hub_web": "#5A5A5A",
    "base_plate": "#3A3A3A",
    "top_plate": "#3A3A3A",
    "motor_pod": "#4DBEEE",
    "leg_fin": "#77AC30",
    "gripper_fairing": "#EDB120",
    "gripper_disc": "#D95319",
    "motor": "#A2142F",
    "motor_bell": "#C0392B",
    "motor_winding": "#B87333",
    "prop": "#1E1E1E",
    "fasteners": "#C8C8C8",
    "prop_disk": "#B0B0B0",
    "battery": "#4D4D4D",
    "fc": "#2E8B57",
    "pcb_pdb": "#2E8B57",
    "pcb_fc": "#1F5FA8",
    "stack_spacers": "#C8C8C8",
    "blower": "#8C564B",
    "payload": "#9ACD32",
}

# parts whose materials.yaml assignment key is the part name (the blade's depends on the M4 option)
FIXED_MATERIAL = ["arm_socket", "hub_web", "base_plate", "top_plate", "motor_pod", "leg_fin",
                  "gripper_fairing", "gripper_disc"]


def part_materials(p: dict[str, P]) -> dict[str, str]:
    """materials.yaml assignment key of every structural part."""
    out = {k: k for k in FIXED_MATERIAL}
    out["arm_blade"] = p.blade["material"]
    return out


def _v(p: dict[str, P], k: str) -> float:
    return p[k].value


def _k_circle(n: int) -> float:
    """Radius factor that gives an n-gon the area of its circle."""
    return math.sqrt(2.0 * math.pi / (n * math.sin(2.0 * math.pi / n)))


def rod(r: float, s0: float, s1: float, n: int, origin, axis) -> M.Mesh:
    return M.cylinder(r * _k_circle(n), s0, s1, n=n, centre=origin, axis=axis)


def _to_body(m: M.Mesh, psi: float, r_root: float) -> M.Mesh:
    """Arm frame -> body frame: shift by r_root along x, turn by psi about z."""
    R = M.rot_z(psi)
    return m.transformed(R, R @ np.array([r_root, 0.0, 0.0]))


# ---------------------------------------------------------------------------
# blade arm, root socket, motor pod, leg clamp (arm frame)
# ---------------------------------------------------------------------------

def blade_stations(p: dict[str, P]) -> list[tuple[float, str]]:
    """(x, section) of the blade loft: socket start and root clamp at the root chord, motor axis and stub end at
    the tip chord (linear taper between root clamp and motor axis: the ruled loft is exact)."""
    L = _v(p, "blade_L")
    return [(-_v(p, "L_socket"), "root"), (0.0, "root"), (L, "tip"), (L + _v(p, "x_stub"), "tip")]


def blade_mesh(p: dict[str, P]) -> M.Mesh:
    """Hollow tapered NACA shell, open at both ends (the ends sit in the socket and in the pod sleeve)."""
    B = p.blade
    st = blade_stations(p)
    return M.loft_ring([section_points(B[s]["outer"], x) for x, s in st],
                       [section_points(B[s]["inner"], x) for x, s in st])


def _sleeve(sec0: dict, sec1: dict, x0: float, x1: float) -> M.Mesh:
    """Printed sleeve of wall w_s around the blade from x0 (section sec0) to x1 (section sec1): the ruled loft
    between the two sections follows the blade's linear taper exactly, so the bore is the blade's own surface."""
    return M.loft_ring([section_points(sec0["sleeve"], x0), section_points(sec1["sleeve"], x1)],
                       [section_points(sec0["outer"], x0), section_points(sec1["outer"], x1)])


def socket_meshes(p: dict[str, P]) -> list[M.Mesh]:
    """Root socket: sleeve around the blade root over L_socket, plus a tab between the blade and each plate
    (b_socket wide, w_tab thick); the tabs overlap the sleeve at the leading and trailing edge (M4 counts both)."""
    x0, b2, w = -_v(p, "L_socket"), _v(p, "b_socket") / 2.0, _v(p, "w_tab")
    c = _v(p, "blade_c_root")
    return [_sleeve(p.blade["root"], p.blade["root"], x0, 0.0), M.box((x0, -b2, 0.0), (0.0, b2, w)),
            M.box((x0, -b2, -c - w), (0.0, b2, -c))]


def pod_meshes(p: dict[str, P], res: Resolution) -> list[M.Mesh]:
    """Motor pod: floor disc under the motor on a sleeve around the blade tip, pod_sleeve_len long (M4 pod):
    its inboard half on the tapering blade, its outboard half on the stub (tip chord)."""
    L, h = _v(p, "blade_L"), _v(p, "pod_sleeve_len") / 2.0
    z0 = _v(p, "pod_z0")
    B = p.blade
    floor = rod(_v(p, "pod_r"), z0, z0 + _v(p, "pod_t"), res.circ, (L, 0.0, 0.0), (0, 0, 1))
    return [floor, _sleeve(B["pod_in"], B["tip"], L - h, L), _sleeve(B["tip"], B["tip"], L, L + h)]


def clamp_mesh(p: dict[str, P]) -> M.Mesh:
    """Leg saddle clamp: a sleeve around the tapering blade, leg_clamp_len long, centred on the leg station."""
    x, h = _v(p, "x_leg"), _v(p, "leg_clamp_len") / 2.0
    return _sleeve(p.blade["leg_in"], p.blade["leg_out"], x - h, x + h)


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
# hub box girder and plates
# ---------------------------------------------------------------------------

def build_webs(p: dict[str, P]) -> list[M.Mesh]:
    """Four webs, web k facing arm k, between the plates.  Webs 0 and 2 run past the corners (side + t),
    webs 1 and 3 stop inside them (side - t): a closed box with 4 side t h of material (M4 m_webs)."""
    a, t = _v(p, "hub_side"), _v(p, "t_web")
    z0, z1 = _v(p, "z_web_lo"), _v(p, "z_web_hi")
    out = []
    for k, psi in enumerate(arm_angles(int(round(_v(p, "n_rotors"))))):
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


def socket_bolt_xy(p: dict[str, P]) -> list[tuple[float, float]]:
    """Body-frame xy of every socket bolt (two per arm, on the arm axis)."""
    r0 = _v(p, "r_root")
    out = []
    for psi in arm_angles(int(round(_v(p, "n_rotors")))):
        for xb in (_v(p, "bolt_x1"), _v(p, "bolt_x2")):
            out.append(((r0 + xb) * math.cos(psi), (r0 + xb) * math.sin(psi)))
    return out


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


def build_leg(p, res, i, psi) -> M.Mesh:
    """Leg fin (NACA, chord along the flight direction) under its saddle clamp on arm i."""
    fin = M.loft(leg_loops(p, res, _v(p, f"leg{i}_x"), _v(p, f"leg{i}_y")))
    return M.Mesh.merge([fin, _to_body(clamp_mesh(p), psi, _v(p, "r_root"))])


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
    """(z, r_outer, r_inner) of the revolved fairing wall: the disc radius R_g at the disc, a cosine blend over
    the duct length gduct_l to M5's fairing radius gfair_r, then straight up around the blower."""
    z0 = _v(p, "z_face") + _v(p, "disc_t")
    duct = _v(p, "gduct_l")
    zeta = np.linspace(0.0, 1.0, res.revolve)
    r_bot, r_f = _v(p, "R_g"), _v(p, "gfair_r")
    r_out = np.append(r_f + (r_bot - r_f) * 0.5 * (1.0 + np.cos(np.pi * zeta)), r_f)
    z = np.append(z0 + zeta * duct, z0 + _v(p, "gfair_h"))
    return z, r_out, r_out - _v(p, "gfair_t")


def build_gripper_fairing(p, res) -> M.Mesh:
    z, ro, ri = gripper_fairing_profile(p, res)
    return M.revolve_ring(ro, ri, z, n=res.circ)


def build_blower(p, res) -> M.Mesh:
    # on top of the duct; the nut gap of the socket bolts is between it and the base plate (M1 layout)
    z0 = _v(p, "z_face") + _v(p, "disc_t") + _v(p, "gduct_l")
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

    blade = blade_mesh(p)
    add("arm_blade", [_to_body(blade, s, r_root) for s in psis], mat["arm_blade"],
        notes=[f"option {p.blade['option']}, wall {_v(p, 'blade_t') * 1e3:.2f} mm; socket bolt holes in FreeCAD only"])
    sock = M.Mesh.merge(socket_meshes(p))
    add("arm_socket", [_to_body(sock, s, r_root) for s in psis], mat["arm_socket"],
        notes=["tabs over the sleeve counted twice in the mesh (as in M4); FreeCAD fuses them"])
    add("hub_web", build_webs(p), mat["hub_web"], exterior=False)
    add("base_plate", [build_plate(p, _v(p, "z_base_plate"))], mat["base_plate"], exterior=False)
    add("top_plate", [build_plate(p, _v(p, "z_top_plate"))], mat["top_plate"], exterior=False)
    pod = M.Mesh.merge(pod_meshes(p, res))
    add("motor_pod", [_to_body(pod, s, r_root) for s in psis], mat["motor_pod"])
    leg_notes = []
    if _v(p, "notch_depth") >= _v(p, "leg_tc") * _v(p, "leg_chord") / 2.0:
        leg_notes.append("notch depth >= fin half-thickness; notch clamped to notch_min_fraction")
    add("leg_fin", [build_leg(p, res, i, s) for i, s in enumerate(psis) if f"leg{i}_x" in p], mat["leg_fin"],
        notes=leg_notes)
    add("gripper_fairing", [build_gripper_fairing(p, res)], mat["gripper_fairing"])
    add("gripper_disc", [build_gripper_disc(p, res)], mat["gripper_disc"])
    # reference bodies (bought parts / payload): visual and CFD only
    add("motor", [build_motor(p, res, s) for s in psis], None, structural=False)
    add("prop_disk", [build_prop(p, res, s) for s in psis], None, structural=False, exterior=False)
    add("battery", [build_battery(p, res)], None, structural=False)
    add("fc", [build_fc(p, res)], None, structural=False, exterior=False)
    add("blower", [build_blower(p, res)], None, structural=False, exterior=False)
    add("payload", [build_payload(p, res)], None, structural=False, exterior=False)
    return parts


# ---------------------------------------------------------------------------
# wetted solids for CFD (outer surfaces only, closed, may overlap each other)
# ---------------------------------------------------------------------------

def blade_outer_solid(p: dict[str, P]) -> M.Mesh:
    """The blade's outer skin as a closed solid (socket start to stub end)."""
    B = p.blade
    return M.loft([section_points(B[s]["outer"], x) for x, s in blade_stations(p)])


def build_hub_solid(p: dict[str, P]) -> list[M.Mesh]:
    """The hub body that meets the flow: both plates and the box between them, closed (no board bay)."""
    t = _v(p, "plate_t")
    out = M.extrude(plate_outline(p), _v(p, "z_base_plate") - t / 2.0, _v(p, "z_top_plate") + t / 2.0)
    return [out]


def build_gripper_solid(p: dict[str, P], res: Resolution) -> list[M.Mesh]:
    z, ro, _ = gripper_fairing_profile(p, res)
    zf = _v(p, "z_face")
    return [M.revolve(ro, z, n=res.circ), M.cylinder(_v(p, "R_g"), zf, zf + _v(p, "disc_t"), n=res.circ)]


def cfd_solids(p: dict[str, P], res: Resolution | None = None) -> dict[str, list[M.Mesh]]:
    """Closed outer surfaces of every wetted body, grouped by CFD patch name.

    "hub" is the plate stack closed between the plates plus the battery on top; "arms" the blade outer skins (the
    sockets sit between the plates, inside "hub").  Shell cavities, bores and internal parts are left out; the bodies overlap where they
    join (snappyHexMesh keeps the fluid region around all of them).  Rotors are not bodies here (Case 3 models
    them as momentum sources).
    """
    res = res or Resolution()
    psis = _psis(p)
    r_root = _v(p, "r_root")
    groups: dict[str, list[M.Mesh]] = {"hub": build_hub_solid(p) + [build_battery(p, res)], "arms": [], "pods": [],
                                       "motors": [], "legs": [], "gripper": build_gripper_solid(p, res)}
    blade = blade_outer_solid(p)
    pod = pod_meshes(p, res)
    sleeve = M.loft([section_points(p.blade["tip"]["sleeve"], x) for x in
                     (_v(p, "blade_L") - _v(p, "pod_sleeve_len") / 2.0, _v(p, "blade_L") + _v(p, "pod_sleeve_len") / 2.0)])
    for s in psis:
        groups["arms"].append(_to_body(blade, s, r_root))
        groups["pods"] += [_to_body(pod[0], s, r_root), _to_body(sleeve, s, r_root)]
        groups["motors"].append(build_motor(p, res, s))
    groups["legs"] = [build_leg(p, res, i, s) for i, s in enumerate(psis) if f"leg{i}_x" in p]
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
