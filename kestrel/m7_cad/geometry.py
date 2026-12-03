"""Pure-numpy CAD of KESTREL-B.

Builds the same parts as the FreeCAD macro from the same parameter set
(:func:`kestrel.m7_cad.params.cad_params`), as watertight triangle meshes.  It is
used to

* compute volume, mass and CG of every solid when FreeCAD is not installed
  (closing the M7 -> M1 mass loop),
* export STL for slicing and for CFD meshing,
* feed the web preview and the three-view plot.

Frame: body frame of docs/INTERFACES.md (x forward, y left, z up, origin on the
arm-axis plane).  All lengths in metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull

from . import mesh as M
from .params import (P, arm_angles, canopy_factor, canopy_stations, naca00_half_thickness, naca00_loop)


@dataclass
class Resolution:
    """Mesh resolution (counts, not geometry)."""
    circ: int = 64          # points around circles / ellipses
    stations: int = 41      # canopy loft stations
    naca: int = 40          # points per NACA surface
    revolve: int = 24       # profile stations for revolved parts

    @classmethod
    def preview(cls) -> "Resolution":
        return cls(circ=28, stations=19, naca=14, revolve=10)


@dataclass
class Part:
    name: str
    mesh: M.Mesh
    material: str | None          # materials.yaml key; None for reference bodies
    count: int = 1
    structural: bool = True       # False: reference body (bought part, visual only)
    exterior: bool = True         # included in the combined STL for CFD
    color: str = "#999999"
    unit_mesh: M.Mesh | None = None   # one printable instance (for slicing STL)
    notes: list[str] = field(default_factory=list)


COLORS = {
    "canopy": "#D9D9D9",
    "arm_tube": "#2B2B2B",
    "arm_fairing": "#0072BD",
    "motor_pod": "#4DBEEE",
    "arm_clamp": "#7E2F8E",
    "leg_fin": "#77AC30",
    "base_plate": "#3A3A3A",
    "top_plate": "#3A3A3A",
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


def _v(p: dict[str, P], k: str) -> float:
    return p[k].value


# ---------------------------------------------------------------------------
# canopy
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


def build_canopy(p: dict[str, P], res: Resolution) -> M.Mesh:
    x, a, b, ai, bi, inner = canopy_sections(p, res)
    zc = _v(p, "canopy_zc")
    outer = M.loft([_ellipse_loop(xx, aa, bb, zc, res.circ) for xx, aa, bb in zip(x, a, b)])
    idx = np.where(inner)[0]
    parts = [outer]
    if len(idx) >= 2:
        inn = M.loft([_ellipse_loop(x[i], ai[i], bi[i], zc, res.circ) for i in idx])
        parts.append(inn.flipped())
    shell = M.Mesh.merge(parts)
    inc = math.radians(_v(p, "canopy_inc"))
    # nose-up incidence = rotation about +y by -inc (x-forward, z-up frame)
    R = M.rot_y(-inc)
    c = np.array([0.0, 0.0, zc])
    return M.Mesh((shell.vertices - c) @ R.T + c, shell.faces)


def build_canopy_inner_solid(p: dict[str, P], res: Resolution) -> M.Mesh:
    x, a, b, ai, bi, inner = canopy_sections(p, res)
    zc = _v(p, "canopy_zc")
    idx = np.where(inner)[0]
    m = M.loft([_ellipse_loop(x[i], ai[i], bi[i], zc, res.circ) for i in idx])
    R = M.rot_y(-math.radians(_v(p, "canopy_inc")))
    c = np.array([0.0, 0.0, zc])
    return M.Mesh((m.vertices - c) @ R.T + c, m.faces)


# ---------------------------------------------------------------------------
# frame
# ---------------------------------------------------------------------------

def _arm_frame(psi: float):
    d = np.array([math.cos(psi), math.sin(psi), 0.0])
    n = np.array([-math.sin(psi), math.cos(psi), 0.0])
    return d, n, np.array([0.0, 0.0, 1.0])


def build_tube(p, res, psi) -> M.Mesh:
    d, _, _ = _arm_frame(psi)
    return M.tube(_v(p, "tube_do") / 2.0, _v(p, "tube_di") / 2.0, _v(p, "tube_r_in"), _v(p, "tube_r_out"),
                  n=res.circ, axis=d)


def fairing_profile(p: dict[str, P], res: Resolution):
    """Outer NACA loop and matched inner loop in (z, v) coordinates, tube centre at (0, 0).

    Printed fairing = hollow NACA sleeve slid over the tube: the cavity is the outer
    profile scaled about the tube centre so the wall at the tube station equals the
    canopy shell thickness (PLAN 3a: t >= d_tube + 2 x wall).  If the profile is too
    thin for a sleeve, the fairing is solid with a bore for the tube.
    Returns (outer, inner, fits, half_t, mode).
    """
    c, tc, xc = _v(p, "arm_chord"), _v(p, "arm_tc"), _v(p, "fair_xc")
    loop = naca00_loop(c, tc, res.naca)            # (u, v), u from LE
    z = xc * c - loop[:, 0]                        # LE up (faces the downwash)
    v = loop[:, 1]
    outer = np.column_stack([z, v])
    r = _v(p, "tube_do") / 2.0
    wall = _v(p, "canopy_t")
    half_t = float(naca00_half_thickness(xc, tc) * c)
    if half_t - wall >= r:
        inner = outer * ((half_t - wall) / half_t)
        return outer, inner, True, half_t, "sleeve"
    ang = np.arctan2(v, z)
    inner = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    return outer, inner, half_t > r, half_t, "solid_bore"


def build_fairing(p, res, psi) -> M.Mesh | None:
    if _v(p, "arm_fairing") < 0.5 or _v(p, "arm_chord") <= 0:
        return None
    outer, inner, fits, _, _ = fairing_profile(p, res)
    if not fits:
        return None
    d, n, ez = _arm_frame(psi)
    # (u, v) in the profile -> (z, lateral n); extrude along the arm direction d
    return M.extrude_ring(outer, inner, _v(p, "fair_r_in"), _v(p, "fair_r_out"), origin=(0, 0, 0),
                          e_u=ez, e_v=n, axis=d)


def pod_profile(p: dict[str, P], res: Resolution):
    """Outer and inner radius vs z of the revolved motor pod (shell with a solid seat)."""
    do, rp, seat, tail = _v(p, "tube_do"), _v(p, "pod_r"), _v(p, "pod_seat"), _v(p, "pod_tail")
    wall = _v(p, "pod_wall")
    n_tail = _v(p, "canopy_ntail")
    z_top = do / 2.0 + seat
    Lt = do / 2.0 + tail
    zeta = np.linspace(0.0, 1.0, res.revolve)
    z_tail = -zeta * Lt
    r_tail = rp * np.clip(1.0 - zeta ** n_tail, 0.0, None)
    z = np.concatenate([[z_top], z_tail])
    r = np.concatenate([[rp], r_tail])
    # inner cavity: offset by the wall, closed under the seat
    zi_top = do / 2.0
    keep = r_tail - wall > wall
    zi = np.concatenate([[zi_top], z_tail[keep]])
    ri = np.concatenate([[rp - wall], r_tail[keep] - wall])
    return z, r, zi, ri, z_top


def build_pod(p, res, psi) -> M.Mesh:
    d, _, _ = _arm_frame(psi)
    centre = d * _v(p, "r_motor")
    z, r, zi, ri, _ = pod_profile(p, res)
    # revolve() expects increasing z
    outer = M.revolve(r[::-1], z[::-1], n=res.circ, centre=centre)
    inner = M.revolve(ri[::-1], zi[::-1], n=res.circ, centre=centre)
    return M.Mesh.merge([outer, inner.flipped()])


def build_clamp(p, res, psi) -> M.Mesh:
    d, n, ez = _arm_frame(psi)
    r_out = _v(p, "tube_do") / 2.0 + _v(p, "clamp_wall")
    s0, s1 = _v(p, "r_clamp") - _v(p, "clamp_len"), _v(p, "r_clamp")
    ring = M.tube(r_out, _v(p, "tube_do") / 2.0, s0, s1, n=res.circ, axis=d)
    bw = _v(p, "boss_w")
    bosses = []
    for side in (+1.0, -1.0):
        rect = np.array([[-r_out, side * r_out], [r_out, side * r_out], [r_out, side * (r_out + bw)],
                         [-r_out, side * (r_out + bw)]])
        bosses.append(M.extrude(rect, s0, s1, origin=(0, 0, 0), e_u=ez, e_v=n, axis=d))
    return M.Mesh.merge([ring] + bosses)


def build_motor(p, res, psi) -> M.Mesh:
    d, _, _ = _arm_frame(psi)
    z0 = _v(p, "tube_do") / 2.0 + _v(p, "pod_seat")
    return M.cylinder(_v(p, "motor_d") / 2.0, z0, z0 + _v(p, "motor_h"), n=res.circ, centre=d * _v(p, "r_motor"))


def build_prop(p, res, psi) -> M.Mesh:
    d, _, _ = _arm_frame(psi)
    zr = _v(p, "z_rotor")
    t = _v(p, "prop_t")
    return M.cylinder(_v(p, "prop_D") / 2.0, zr - t / 2.0, zr + t / 2.0, n=res.circ, centre=d * _v(p, "r_motor"))


def plate_outline(p: dict[str, P], res: Resolution) -> tuple[np.ndarray, list[str]]:
    """Base-plate outline: canopy inner-wall footprint at the plate top, inset by the clearance."""
    notes = []
    inner = build_canopy_inner_solid(p, res)
    z_top = _v(p, "plate_z_top")
    pts = M.slice_z(inner, z_top)
    if len(pts) < 3:
        r = _v(p, "r_clamp")
        notes.append("plate plane below the canopy; outline falls back to a square of half-size r_clamp")
        return np.array([[r, r], [-r, r], [-r, -r], [r, -r]]), notes
    hull = pts[ConvexHull(pts).vertices]                # counter-clockwise
    return offset_convex(hull, _v(p, "plate_clear")), notes


def offset_convex(poly: np.ndarray, d: float) -> np.ndarray:
    """Inward offset of a counter-clockwise convex polygon by d (mitred corners, like a 2-D CAD offset)."""
    e = np.roll(poly, -1, axis=0) - poly
    e /= np.maximum(np.linalg.norm(e, axis=1), 1e-15)[:, None]
    n = np.column_stack([-e[:, 1], e[:, 0]])            # left normal = inward for CCW
    n_prev = np.roll(n, 1, axis=0)
    miter = (n_prev + n) / (1.0 + np.sum(n_prev * n, axis=1))[:, None]
    return poly + d * miter


def build_plate(p, res) -> tuple[M.Mesh, list[str]]:
    outline, notes = plate_outline(p, res)
    z_top = _v(p, "plate_z_top")
    return M.extrude(outline, z_top - _v(p, "plate_t"), z_top), notes


def build_top_plate(p, res) -> M.Mesh:
    """Top plate of the tube sandwich: same outline as the base plate, above the tubes."""
    outline, _ = plate_outline(p, res)
    z0 = _v(p, "top_plate_z_bot")
    return M.extrude(outline, z0, z0 + _v(p, "plate_t"))


def leg_loops(p: dict[str, P], res: Resolution, x0: float, y0: float):
    c, tc = _v(p, "leg_chord"), _v(p, "leg_tc")
    loop = naca00_loop(c, tc, res.naca)
    xc = _v(p, "fair_xc")
    u = xc * c - loop[:, 0] + x0       # LE forward (+x)
    v = loop[:, 1]
    zb = _v(p, "leg_z_bottom")
    zt = zb + _v(p, "leg_h")
    half_t = tc * c / 2.0
    s_notch = max((half_t - _v(p, "notch_depth")) / half_t, _v(p, "notch_min"))
    zn1 = zt - _v(p, "notch_z_frac") * _v(p, "leg_h")
    zn0 = zn1 - _v(p, "notch_h")
    levels = [(zb, 1.0), (zn0, 1.0), (zn0, s_notch), (zn1, s_notch), (zn1, 1.0), (zt, 1.0)]
    loops = [np.column_stack([u, y0 + s * v, np.full(len(u), z)]) for z, s in levels]
    return loops


def build_leg(p, res, i) -> M.Mesh:
    return M.loft(leg_loops(p, res, _v(p, f"leg{i}_x"), _v(p, f"leg{i}_y")))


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

def build_assembly(p: dict[str, P], res: Resolution | None = None, n_rotors: int = 4) -> dict[str, Part]:
    res = res or Resolution()
    psis = arm_angles(int(round(_v(p, "n_rotors"))) if "n_rotors" in p else n_rotors)
    parts: dict[str, Part] = {}

    def add(name, meshes, material, structural=True, exterior=True, notes=None):
        meshes = [m for m in meshes if m is not None]
        if not meshes:
            return
        parts[name] = Part(name, M.Mesh.merge(meshes), material, count=len(meshes), structural=structural,
                           exterior=exterior, color=COLORS.get(name, "#999999"), unit_mesh=meshes[0],
                           notes=list(notes or []))

    add("canopy", [build_canopy(p, res)], "canopy")
    add("arm_tube", [build_tube(p, res, s) for s in psis], "arm_tube")
    fair_notes = []
    if _v(p, "arm_fairing") >= 0.5:
        _, _, fits, half_t, mode = fairing_profile(p, res)
        fair_notes.append(f"fairing mode: {mode}")
        if not fits:
            fair_notes.append(f"fairing half-thickness {half_t*1e3:.2f} mm does not cover the tube; fairing omitted")
    add("arm_fairing", [build_fairing(p, res, s) for s in psis], "arm_fairing", notes=fair_notes)
    add("motor_pod", [build_pod(p, res, s) for s in psis], "motor_pod")
    add("arm_clamp", [build_clamp(p, res, s) for s in psis], "arm_clamp", exterior=False)
    plate, pnotes = build_plate(p, res)
    add("base_plate", [plate], "base_plate", exterior=False, notes=pnotes)
    add("top_plate", [build_top_plate(p, res)], "top_plate", exterior=False)
    leg_notes = []
    if _v(p, "notch_depth") >= _v(p, "leg_tc") * _v(p, "leg_chord") / 2.0:
        leg_notes.append("notch depth >= fin half-thickness; notch clamped to notch_min_fraction")
    add("leg_fin", [build_leg(p, res, i) for i in range(4) if f"leg{i}_x" in p], "leg_fin", notes=leg_notes)
    add("gripper_fairing", [build_gripper_fairing(p, res)], "gripper_fairing")
    add("gripper_disc", [build_gripper_disc(p, res)], "gripper_disc")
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

def _canopy_frame(p: dict[str, P], m: M.Mesh) -> M.Mesh:
    zc = _v(p, "canopy_zc")
    R = M.rot_y(-math.radians(_v(p, "canopy_inc")))
    c = np.array([0.0, 0.0, zc])
    return M.Mesh((m.vertices - c) @ R.T + c, m.faces)


def build_canopy_outer_solid(p: dict[str, P], res: Resolution) -> M.Mesh:
    x, a, b, _, _, _ = canopy_sections(p, res)
    zc = _v(p, "canopy_zc")
    return _canopy_frame(p, M.loft([_ellipse_loop(xx, aa, bb, zc, res.circ) for xx, aa, bb in zip(x, a, b)]))


def build_arm_solid(p: dict[str, P], res: Resolution, psi: float) -> list[M.Mesh]:
    """Bare tube (solid) plus the NACA fairing outer prism when the fairing is fitted."""
    d, n, ez = _arm_frame(psi)
    out = [M.cylinder(_v(p, "tube_do") / 2.0, _v(p, "tube_r_in"), _v(p, "tube_r_out"), n=res.circ, axis=d)]
    if _v(p, "arm_fairing") >= 0.5 and _v(p, "arm_chord") > 0:
        outer, _, fits, _, _ = fairing_profile(p, res)
        if fits:
            out.append(M.extrude(outer, _v(p, "fair_r_in"), _v(p, "fair_r_out"), e_u=ez, e_v=n, axis=d))
    return out


def build_pod_solid(p: dict[str, P], res: Resolution, psi: float) -> M.Mesh:
    d, _, _ = _arm_frame(psi)
    z, r, _, _, _ = pod_profile(p, res)
    return M.revolve(r[::-1], z[::-1], n=res.circ, centre=d * _v(p, "r_motor"))


def build_gripper_solid(p: dict[str, P], res: Resolution) -> list[M.Mesh]:
    z, ro, _ = gripper_fairing_profile(p, res)
    zf = _v(p, "z_face")
    return [M.revolve(ro, z, n=res.circ), M.cylinder(_v(p, "R_g"), zf, zf + _v(p, "disc_t"), n=res.circ)]


def cfd_solids(p: dict[str, P], res: Resolution | None = None) -> dict[str, list[M.Mesh]]:
    """Closed outer surfaces of every wetted body, grouped by CFD patch name.

    Shell cavities, bores and internal parts are left out; the bodies overlap
    where they join (snappyHexMesh keeps the fluid region around all of them).
    Rotors are not bodies here (Case 3 models them as momentum sources).
    """
    res = res or Resolution()
    psis = arm_angles(int(round(_v(p, "n_rotors"))))
    groups: dict[str, list[M.Mesh]] = {"canopy": [build_canopy_outer_solid(p, res)], "arms": [], "pods": [],
                                       "motors": [], "legs": [], "gripper": build_gripper_solid(p, res)}
    for s in psis:
        groups["arms"] += build_arm_solid(p, res, s)
        groups["pods"].append(build_pod_solid(p, res, s))
        groups["motors"].append(build_motor(p, res, s))
    groups["legs"] = [build_leg(p, res, i) for i in range(4) if f"leg{i}_x" in p]
    return {k: v for k, v in groups.items() if v}


def arm_section(p: dict[str, P], res: Resolution) -> tuple[np.ndarray, str]:
    """2-D outer section of the arm in (vertical, lateral) coordinates, LE up."""
    if _v(p, "arm_fairing") >= 0.5 and _v(p, "arm_chord") > 0:
        outer, _, fits, _, _ = fairing_profile(p, res)
        if fits:
            return outer, "faired"
    return M.circle(_v(p, "tube_do") / 2.0, res.circ), "bare_tube"


def mass_properties(parts: dict[str, Part], mats, assignments: dict[str, str]) -> dict[str, dict]:
    """Volume, mass and CG of every structural part (all instances together)."""
    out = {}
    for name, part in parts.items():
        if not part.structural:
            continue
        key = assignments.get(part.material or name)
        mat = mats.materials[key]
        vol = part.mesh.volume
        mass = mat.rho * vol * mat.infill_factor
        out[name] = {
            "volume": vol,
            "mass": mass,
            "mass_each": mass / part.count,
            "cg": part.mesh.centroid().tolist(),
            "material": key,
            "count": part.count,
            "watertight": part.mesh.is_watertight(),
            "source": "mesh",
        }
    return out
