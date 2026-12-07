"""CAD parameter set: every dimension the CAD uses, derived from design_state.

This is the only place where geometry numbers are assembled.  Values come from
``design_state.json`` (the blade arm record of M4, the leg and hub parameters, the
gripper of M5) and from :func:`kestrel.m1_mass.layout.layout` (the vertical stack and
the hub box, the same function M1, M3, M4 and M5 use); the few CAD-only choices (size
of a gripper pad, notch shape, ...) are the named ratios in :data:`DERIVED_RATIOS`,
each expressed relative to a computed dimension, so they scale with the design.

Two parts:

* scalar parameters ``p[alias] = P(value, unit, desc)`` (the FreeCAD Params sheet),
* ``p.blade``: the NACA section loops of the blade arm, its root socket, motor-pod and
  leg-clamp sleeves (section plane (u, v): u along the chord from the leading edge,
  v across the arm), in SI units.

Arm frame (M4): x along the arm from the root clamp (the outer end of the root socket
and of the plates), y across the arm, z up; the blade stands with its chord vertical,
leading edge at z = 0 and the chord running down: a section point (u, v) lies at
(y, z) = (v, -u).  Body frame = Rz(psi) (arm frame + r_root x).

Both the numpy mesh builder (``geometry.py``) and the FreeCAD macro template use this
parameter set, so the two CAD paths cannot drift apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Named CAD-only ratios (dimensionless).  Change here, never inline.
# ---------------------------------------------------------------------------
DERIVED_RATIOS: dict[str, tuple[float, str]] = {
    "naca_axis_x_frac": (0.30, "leg axis at this chord fraction of its NACA 00xx section (max-thickness station)"),
    "notch_height_to_depth": (1.5, "breakaway-notch height / notch depth"),
    "notch_min_fraction": (0.1, "minimum remaining thickness fraction at the notch (if notch_depth >= half thickness)"),
    "notch_z_frac": (0.15, "notch position below the leg root, fraction of leg height"),
    "pad_size_to_rg": (0.12, "gripper rim-pad size / gripper disc radius"),
    "gripper_pad_count": (6, "number of rim friction pads"),
    "prop_disk_t_to_d": (0.005, "visual thickness of the prop reference disk / prop diameter"),
    # bought parts drawn in detail (FreeCAD only; their mass is the catalog mass, never the solid's volume).
    # What the datasheet gives is used as given; the inside of a motor is not published, so these ratios split it.
    "prop_stack_axis_frac": (0.5, "prop blade sections stacked on this chord fraction (the twist axis)"),
    "motor_base_h_frac": (0.18, "motor base (stator carrier) height / motor body height"),
    "motor_cap_t_frac": (0.08, "bell top cap thickness / motor body height"),
    "motor_axial_gap_frac": (0.03, "axial gap between the base and the bell / motor body height"),
    "motor_can_frac": (0.35, "bell can wall / (bell radius - stator radius)"),
    "motor_airgap_frac": (0.12, "magnetic air gap / (bell radius - stator radius)"),
    "motor_tube_frac": (0.45, "bearing tube radius / stator radius"),
    "motor_yoke_frac": (0.25, "stator yoke depth / (stator radius - bearing tube radius)"),
    "motor_tooth_frac": (0.5, "stator tooth width / slot pitch at the yoke"),
    "motor_coil_frac": (0.8, "coil build per tooth side / half the free slot width at the yoke"),
    "motor_magnet_frac": (0.8, "magnet width / pole pitch at the air gap"),
    "motor_mount_holes": (4, "motor mounting screws on the bolt circle (T-Motor MN: 4 x M3)"),
    "motor_screw_engage_to_d": (1.0, "motor screw thread engagement in the base / screw diameter"),
    "cap_head_d_to_d": (5.5 / 3.0, "socket cap screw head diameter / thread diameter (ISO 4762, M3: 5.5 mm)"),
    "nut_af_to_d": (5.5 / 3.0, "hex nut width across flats / thread diameter (ISO 4032, M3: 5.5 mm)"),
    "battery_edge_r_to_h": (0.1, "battery pack edge radius / pack height (shrink-wrapped pack)"),
}

# prop blade stations between the BEMT root and the tip, and points per airfoil surface (resolution)
PROP_STATIONS = 9
PROP_POINTS = 24

# points per NACA surface of the blade, sleeve and leg loops (resolution, not geometry)
NACA_POINTS = 40

# materials.yaml assignment key of the blade by M4 option key (build_options)
BLADE_MATERIAL = {"D": "arm_shell", "P": "arm_printed"}


def ratio(name: str) -> float:
    return DERIVED_RATIOS[name][0]


# ---------------------------------------------------------------------------
# parameter set
# ---------------------------------------------------------------------------

@dataclass
class P:
    value: float
    unit: str
    desc: str


class CadParams(dict):
    """dict[alias -> P] of scalar CAD parameters, plus ``.blade`` (SI section loops; see :func:`blade_sections`)."""

    blade: dict
    prop: dict


def _f(state, key, default=None):
    v = state.get(key, default)
    if v is None:
        raise KeyError(f"M7 needs design_state key {key!r}")
    return v


# ---------------------------------------------------------------------------
# NACA sections of the blade and its sleeves
# ---------------------------------------------------------------------------

def naca00_half_thickness(x, tc: float):
    """NACA 4-digit symmetric half-thickness (closed trailing edge), x = chord fraction."""
    x = np.asarray(x, float)
    return 5.0 * tc * (0.2969 * np.sqrt(np.clip(x, 0, None)) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)


def naca00_loop(chord: float, tc: float, n: int = NACA_POINTS) -> np.ndarray:
    """Closed CCW NACA 00xx loop in (u, v): u along chord from LE (0) to TE (chord); 2 n points, the TE first."""
    beta = np.linspace(0.0, np.pi, n + 1)
    x = 0.5 * (1.0 - np.cos(beta))  # 0 .. 1 cosine spacing
    yt = naca00_half_thickness(x, tc)
    upper = np.column_stack([x[::-1], yt[::-1]])          # TE -> LE (includes both)
    lower = np.column_stack([x[1:-1], -yt[1:-1]])         # LE -> TE (exclusive)
    loop = np.vstack([upper, lower]) * chord
    return loop


def offset_loop(loop: np.ndarray, d: float) -> np.ndarray:
    """A CCW loop moved inward by d (outward for d < 0), edges kept parallel at distance |d| (mitred corners);
    the same offset as the M4 shell FEA mid-surface (kestrel.m4_structure.fea.offset_inward)."""
    from kestrel.m4_structure.fea import offset_inward  # noqa: PLC0415 - M4 owns the blade model

    return offset_inward(np.asarray(loop, float), d)


def blade_inner_loop(chord: float, tc: float, t: float, n: int = NACA_POINTS) -> np.ndarray:
    """Inner skin of a hollow NACA 00xx blade with wall t: the outer loop moved inward by t.  Toward the closed
    trailing edge the two offset surfaces meet (half-thickness < t): the inner loop ends there, so the last part
    of the chord is solid.  Resampled on the outer loop's pattern (2 n points: inner TE first, upper surface to
    the LE, lower surface back), so every station has the same point count and the loft is ruled."""
    dense = offset_loop(naca00_loop(chord, tc, 4 * n), t)
    up = dense[: 4 * n + 1][::-1]                           # LE -> TE along the upper surface (offset)
    v = up[:, 1]
    if v[1] <= 0.0:
        raise ValueError(f"blade wall {t} m closes the section (chord {chord} m, t/c {tc})")
    k = int(np.argmax(v[1:] <= 0.0)) + 1 if np.any(v[1:] <= 0.0) else len(v) - 1
    # crossing of the chord line between k-1 and k (linear)
    u_te = up[k - 1, 0] + (up[k, 0] - up[k - 1, 0]) * v[k - 1] / (v[k - 1] - v[k]) if v[k] < v[k - 1] else up[k, 0]
    u_le = up[0, 0]
    us = u_le + (u_te - u_le) * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n + 1)))
    vs = np.interp(us, np.r_[up[:k, 0], u_te], np.r_[np.maximum(v[:k], 0.0), 0.0])
    vs[0] = vs[-1] = 0.0
    upper = np.column_stack([us[::-1], vs[::-1]])
    lower = np.column_stack([us[1:-1], -vs[1:-1]])
    return np.vstack([upper, lower])


def sleeve_outer_loop(chord: float, tc: float, w: float, n: int = NACA_POINTS) -> np.ndarray:
    """Outer face of a printed sleeve of wall w around the blade section: the blade's outer loop moved out by w
    (mitred).  At the sharp trailing edge the mitre would reach past the wall, so that vertex is cut back to
    chord + w: the sleeve is w thick under the trailing edge too, where the socket tab and the leg fin start."""
    loop = offset_loop(naca00_loop(chord, tc, n), -w)
    loop[:, 0] = np.minimum(loop[:, 0], chord + w)
    return loop


def loop_area(uv: np.ndarray) -> float:
    x, y = uv[:, 0], uv[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def blade_sections(c_root: float, c_tip: float, c_leg: float, tc: float, t: float, w_s: float,
                   n: int = NACA_POINTS, extra: dict[str, float] | None = None) -> dict:
    """Section loops (u, v) [m]: the blade outer / inner skin at the root and the tip chord, and the sleeve outer
    faces (socket at the root chord, pod at the tip chord, leg clamp at the chord of the leg station).  `extra`
    adds named stations by chord: the ends of the sleeves that sit on the tapering part of the blade (every
    loop has the same point count, so a ruled loft between two stations follows the linear taper exactly)."""
    out = {}
    for name, c in (("root", c_root), ("tip", c_tip), ("leg", c_leg), *(extra or {}).items()):
        out[name] = {"chord": c, "outer": naca00_loop(c, tc, n), "inner": blade_inner_loop(c, tc, t, n),
                     "sleeve": sleeve_outer_loop(c, tc, w_s, n)}
    return out


def prop_sections(D: float, pitch: float, hub_d: float, n_st: int = PROP_STATIONS, n_pt: int = PROP_POINTS) -> list[dict]:
    """Blade sections of the prop as M2's BEMT models it (kestrel.m2_propulsion.bemt.Prop: planform chord(r/R),
    twist beta = atan(pitch / (2 pi r)), NACA section of the polar), for a blade along +x turning
    counter-clockwise seen from above.  A station is {r, chord, beta, loop}: loop points (y, z) [m], y along
    the direction of motion, z up; the section is stacked on the chord fraction prop_stack_axis_frac, leading
    edge forward and up:  y = (x_a - x) cos(beta) - h sin(beta),  z = (x_a - x) sin(beta) + h cos(beta)
    for a section point x from the leading edge, h above the chord.  BEMT has no blade inside its root cut-out
    r_hub = HUB_RATIO R; the first station repeats the root section at half the hub radius, so the blade
    runs into the hub."""
    from scipy.interpolate import PchipInterpolator  # noqa: PLC0415

    from kestrel.m2_propulsion import bemt  # noqa: PLC0415
    from kestrel.m2_propulsion.airfoil import naca4  # noqa: PLC0415

    R = D / 2.0
    xa = ratio("prop_stack_axis_frac")
    code = bemt.Prop.__dataclass_fields__["airfoil"].default
    af = naca4(code, n_pt + 1)[:-1]                       # closed trailing edge: drop the repeated point
    xr = np.concatenate([[bemt.HUB_RATIO], np.linspace(bemt._CHORD_X[1], 1.0, n_st)])
    chord = PchipInterpolator(bemt._CHORD_X, bemt._CHORD_C)(xr) * R
    out = []
    for i, (x, c) in enumerate(zip(xr, chord)):
        r = x * R
        beta = math.atan(pitch / (2.0 * math.pi * r))
        dx, h = (xa - af[:, 0]) * c, af[:, 1] * c
        loop = np.column_stack([dx * math.cos(beta) - h * math.sin(beta), dx * math.sin(beta) + h * math.cos(beta)])
        st = {"r": float(r), "chord": float(c), "beta": float(beta), "loop": loop}
        if i == 0:
            out.append({**st, "r": 0.25 * hub_d})
        out.append(st)
    return out


def motor_detail(H: float, d_out: float, d_stator: float, h_stator: float, slots: int, poles: int) -> dict:
    """Inside of an outrunner from its catalog envelope (body height H, bell and stator diameter, stator
    height, slots, poles) and the motor_* ratios [m].  z is measured from the motor's mounting face."""
    Ro, Rs = d_out / 2.0, d_stator / 2.0
    hb, cap, gap = (ratio(k) * H for k in ("motor_base_h_frac", "motor_cap_t_frac", "motor_axial_gap_frac"))
    r_tube = ratio("motor_tube_frac") * Rs
    r_yoke = r_tube + ratio("motor_yoke_frac") * (Rs - r_tube)
    pitch_y = 2.0 * r_yoke * math.sin(math.pi / slots)            # chord between two teeth at the yoke
    w_tooth = ratio("motor_tooth_frac") * pitch_y
    coil = ratio("motor_coil_frac") * (pitch_y - w_tooth) / 2.0
    can = ratio("motor_can_frac") * (Ro - Rs)
    airgap = ratio("motor_airgap_frac") * (Ro - Rs)
    z_s0 = (hb + gap + H - cap) / 2.0 - h_stator / 2.0            # stator centred in the bell cavity
    if z_s0 - coil < hb + gap or z_s0 + h_stator + coil > H - cap:
        raise ValueError("motor detail: the stator and its coil overhang do not fit the bell cavity")
    return {"m_base_h": hb, "m_cap_t": cap, "m_gap": gap, "m_tube_r": r_tube, "m_yoke_r": r_yoke,
            "m_tooth_w": w_tooth, "m_coil_t": coil, "m_can_t": can, "m_airgap": airgap, "m_stator_z0": z_s0,
            "m_magnet_w": ratio("motor_magnet_frac") * 2.0 * math.pi * (Rs + airgap) / poles}


def section_points(uv: np.ndarray, x: float) -> np.ndarray:
    """Section loop (u, v) at arm station x -> arm-frame points (x, v, -u)."""
    uv = np.asarray(uv, float)
    return np.column_stack([np.full(len(uv), x), uv[:, 1], -uv[:, 0]])


# ---------------------------------------------------------------------------
# the parameter set
# ---------------------------------------------------------------------------

def cad_params(state, ctx) -> CadParams:
    """All CAD dimensions in SI (metres, degrees for angles, - for ratios)."""
    from kestrel.m1_mass.layout import layout
    from kestrel.m4_structure.blade import chord as blade_chord

    lay = layout(state, ctx)
    arm = _f(state, "arm")
    leg = _f(state, "leg_params")
    hp = state.get("hub_params") or {}
    gd = _f(state, "gripper_dims")
    bat = list(_f(state, "battery_dims"))
    pay = ctx.di.payload
    di = ctx.di
    fr = di.frame

    p = CadParams()

    def put(k, v, u, d):
        p[k] = P(float(v), u, d)

    def put_r(k, base, name):
        put(k, ratio(name) * base, "m", DERIVED_RATIOS[name][1])

    def same(a, b, what):
        if abs(float(a) - float(b)) > 1e-9:
            raise ValueError(f"{what}: {a} != {b} (design_state is not from one converged run)")

    # arms: the blade of M4 and its root socket
    n_rot = int(getattr(di, "n_rotors", 4))
    put("n_rotors", n_rot, "-", "number of arms")
    put("arm_psi0", 180.0 / n_rot, "deg", "first arm direction from +x (X configuration)")
    put("wheelbase", _f(state, "L_wheelbase"), "m", "motor-to-motor diagonal")
    put("r_motor", lay["r_motor"], "m", "motor axis radius from O")
    same(arm["r_root"], lay["r_root"], "arm r_root vs layout r_root")
    put("r_root", arm["r_root"], "m", "root clamp from O: outer end of the root sockets and of the plates")
    put("blade_L", arm["L"], "m", "blade span, root clamp to the motor axis")
    put("blade_c_root", arm["c_root"], "m", "blade chord at the root clamp (vertical, leading edge up)")
    put("blade_c_tip", arm["c_tip"], "m", "blade chord at the motor axis (linear taper)")
    put("blade_tc", arm["tc"], "-", "blade thickness / chord, NACA 00xx with a closed trailing edge")
    put("blade_t", arm["t_wall"], "m", f"blade shell wall (option {arm['key']}: {arm['material']})")
    put("L_socket", arm["L_socket"], "m", f"root socket length (governed by the {arm['socket_governs']})")
    put("w_s", arm["w_socket"], "m", "printed sleeve wall of the socket, pod and leg clamp (frame.socket_wall_min)")
    put("w_tab", arm["w_tab"], "m", "socket tab thickness between the blade and a plate (bolt bearing)")
    put("b_socket", arm["b_socket"], "m", "socket width across the arm: blade thickness + 2 sleeve walls")
    put("x_stub", arm["r_floor"], "m", "blade stub beyond the motor axis, inside the pod sleeve (= pod floor radius)")
    # socket bolts: a row of two on the arm axis, bolt_edge diameters from the root clamp, bolt_pitch apart;
    # each passes through a plate, a tab, the sleeve and the blade
    d_b = fr.bolt_d
    put("bolt_hole_d", fr.bolt_hole_d, "m", "socket bolt clearance hole (frame.bolt_hole_d, ISO 273 fine)")
    put("bolt_x1", -fr.bolt_edge * d_b, "m", "first socket bolt, arm frame x (bolt_edge x bolt_d inside the clamp)")
    put("bolt_x2", -(fr.bolt_edge + fr.bolt_pitch) * d_b, "m", "second socket bolt, arm frame x (bolt_pitch further in)")
    if fr.bolt_edge * d_b * 2 + fr.bolt_pitch * d_b > arm["L_socket"] + 1e-12:
        raise ValueError("socket bolt row does not fit in the socket (M4 socket_length)")

    # hub box girder and plates
    put("hub_side", lay["hub_side"], "m", "hub box side, web centreline to centreline (each side faces one arm)")
    put("t_web", lay["t_web"], "m", "hub web thickness")
    t_pl = lay["t_plate"]
    same(state.get("plate_t", t_pl), t_pl, "plate_t vs layout t_plate")
    put("plate_t", t_pl, "m", "plate (box flange) thickness")
    put("z_top_plate", lay["z_top_plate"], "m", "top plate mid-plane (w_tab + t/2: on the top socket tabs)")
    put("z_base_plate", lay["z_base_plate"], "m", "base plate mid-plane (-(c_root + w_tab + t/2))")
    put("plate_z_top", lay["z_base_plate"] + t_pl / 2.0, "m", "base plate top face (floor of the board stack)")
    put("top_plate_z_bot", lay["z_top_plate"] - t_pl / 2.0, "m", "top plate bottom face (ceiling of the board stack)")
    put("z_web_lo", lay["z_base_plate"] + t_pl / 2.0, "m", "web bottom (base plate top face)")
    put("z_web_hi", lay["z_top_plate"] - t_pl / 2.0, "m", "web top (top plate bottom face)")
    same(lay["plate"]["half_side"], arm["r_root"], "plate half-side vs root clamp")
    put("plate_half_side", lay["plate"]["half_side"], "m", "plate square half-side (turned with the box) = r_root")
    put("plate_r_clip", lay["plate"]["r_clip"], "m", "plate corner clip distance from O (past the box corners)")
    same(lay["z_top_plate"] - t_pl / 2.0, arm["w_tab"], "top plate underside vs top socket tab")
    same(lay["z_base_plate"] + t_pl / 2.0, -(arm["c_root"] + arm["w_tab"]), "base plate top vs base socket tab")
    if hp.get("side") is not None:
        same(hp["side"], lay["hub_side"], "hub_params side vs layout hub_side")

    # motors, pods, props
    mot_d = _f(state, "motor_outer_d")
    put("motor_d", mot_d, "m", "motor outer diameter")
    mot_h = _f(state, "motor_height")
    put("motor_h", mot_h, "m", "motor height")
    put("motor_bc", state.get("motor_bolt_circle", 0.5 * mot_d), "m", "motor bolt circle")
    put("pod_r", arm["r_floor"], "m",
        f"pod floor radius: motor radius + frame.pod_rim_to_wall ({fr.pod_rim_to_wall:g}) x printed_wall_min")
    put("pod_t", di.seed_dims["pod_base_t"], "m", "pod floor thickness")
    put("pod_z0", lay["z_pod_floor"] - di.seed_dims["pod_base_t"], "m",
        "pod floor underside: on the pod sleeve over the leading edge (w_s above the blade)")
    same(arm["pod_sleeve_len"], 2.0 * arm["r_floor"], "pod sleeve length")
    put("pod_sleeve_len", arm["pod_sleeve_len"], "m", "pod sleeve along the blade tip, centred on the motor axis")
    put("prop_D", _f(state, "prop_D"), "m", "prop diameter")
    put("z_rotor", lay["z_rotor"], "m", "prop plane height above O (layout)")
    put_r("prop_t", _f(state, "prop_D"), "prop_disk_t_to_d")

    # bought parts in detail (FreeCAD): prop blades from M2's BEMT geometry, the motor from its catalog envelope
    hub_d, hub_h = _f(state, "prop_hub_d"), di.seed_dims["prop_hub_offset"]
    put("prop_hub_d", hub_d, "m", "prop hub diameter (catalog, or M2's default share of D)")
    put("prop_hub_h", hub_h, "m", "prop hub thickness = seed_dims.prop_hub_offset, centred on the prop plane")
    put("prop_blades", state.get("prop_blades", 2), "-", "blades per prop (catalog)")
    p.prop = {"stations": prop_sections(_f(state, "prop_D"), _f(state, "prop_pitch"), hub_d)}
    from kestrel.m6_dynamics.params import SPIN_SIGN
    p.prop["spin"] = [(-1 if s > 0 else 1) for s in SPIN_SIGN]      # +1: counter-clockwise from above (M6 mixer)
    root = p.prop["stations"][1]
    put("prop_root_clear", lay["z_rotor"] + float(root["loop"][:, 1].min()) - (lay["z_pod_floor"] + mot_h), "m",
        "lowest point of the blade root section above the motor top (must stay positive)")
    put("bolt_d", fr.bolt_d, "m", "M3 thread diameter of the socket bolts and motor screws (frame.bolt_d)")
    for k, name in (("head_d", "cap_head_d_to_d"), ("nut_af", "nut_af_to_d"), ("screw_engage", "motor_screw_engage_to_d")):
        put_r(k, fr.bolt_d, name)
    put("head_h", fr.bolt_head_h, "m", "socket cap screw head height (frame.bolt_head_h, ISO 4762)")
    put("nut_h", fr.nut_h, "m", "hex nut height (frame.nut_h, ISO 4032)")
    put("head_clear_d", ratio("cap_head_d_to_d") * fr.bolt_hole_d, "m",
        "spot face for a screw head: head diameter x (clearance hole / thread), as ISO 273 for the shank")
    put("mount_holes", ratio("motor_mount_holes"), "-", DERIVED_RATIOS["motor_mount_holes"][1])
    if all(state.get(k) is not None for k in ("motor_stator_d", "motor_stator_h", "motor_slots", "motor_poles")):
        put("motor_stator_d", _f(state, "motor_stator_d"), "m", "stator diameter (catalog)")
        put("motor_stator_h", _f(state, "motor_stator_h"), "m", "stator stack height (catalog)")
        put("motor_slots", _f(state, "motor_slots"), "-", "stator slots (catalog)")
        put("motor_poles", _f(state, "motor_poles"), "-", "magnet poles (catalog)")
        put("motor_shaft_d", state.get("motor_shaft_d", fr.bolt_d), "m", "motor shaft diameter (catalog)")
        put("motor_shaft_top", state.get("motor_total_h", mot_h + hub_h), "m",
            "shaft end above the mounting face (catalog height incl. shaft; else the prop plane)")
        md = motor_detail(mot_h, mot_d, _f(state, "motor_stator_d"), _f(state, "motor_stator_h"),
                          int(round(_f(state, "motor_slots"))), int(round(_f(state, "motor_poles"))))
        for k, v in md.items():
            put(k, v, "m", "motor inside (motor_detail: catalog envelope x motor_* ratios)")

    # centre stack (M9 boards): M3 hole pattern through both plates, board yaw, stack clearances
    el = getattr(di, "electronics", None)
    if el is not None:
        from kestrel.m9_electronics.boards import board_yaw_deg
        put("stack_pattern", el.stack_pattern, "m", "FC/PDB M3 hole pattern (square)")
        put("stack_hole_d", el.stack_hole_d, "m", "M3 clearance hole in the plates")
        put("pcb_yaw", board_yaw_deg(), "deg", "board yaw about +z: each ESC edge faces its motor arm (turned with the box)")
        put("stack_clear", el.stack_clearance, "m", "min. gap part -> next board or plate; the slack is spread evenly")
        put("spacer_d", el.stack_spacer_d, "m", "M3 round spacer outer diameter")

    # legs: NACA fin under a saddle clamp around the blade at the leg station
    put("leg_chord", leg["chord"], "m", "leg fin chord (along the flight direction x)")
    put("leg_tc", leg["tc"], "-", "leg fin thickness ratio")
    put("leg_h", leg["height"], "m", "leg fin height")
    put("leg_z_bottom", leg["z_bottom"], "m", "leg fin bottom (ground contact)")
    put("notch_depth", leg["notch_depth"], "m", "breakaway notch depth per side")
    put_r("notch_h", leg["notch_depth"], "notch_height_to_depth")
    put("notch_z_frac", ratio("notch_z_frac"), "-", DERIVED_RATIOS["notch_z_frac"][1])
    put("notch_min", ratio("notch_min_fraction"), "-", DERIVED_RATIOS["notch_min_fraction"][1])
    put("naca_xc", ratio("naca_axis_x_frac"), "-", DERIVED_RATIOS["naca_axis_x_frac"][1])
    put("x_leg", leg["x_arm"], "m", "leg station, arm frame x (the clamp centre)")
    c_leg = float(blade_chord(leg["x_arm"], arm["L"], arm["c_root"], arm["taper"]))
    put("c_leg", c_leg, "m", "blade chord at the leg station")
    same(leg["z_top"], -c_leg - arm["w_socket"], "leg fin top vs clamp underside")
    put("leg_clamp_len", leg["chord"], "m", "leg clamp along the blade (= leg fin chord, M4 clamp mass)")
    for i, (x, y) in enumerate(leg["xy"]):
        put(f"leg{i}_x", x, "m", f"leg {i} x (under the blade at the leg station)")
        put(f"leg{i}_y", y, "m", f"leg {i} y")

    # gripper
    put("R_g", _f(state, "R_g"), "m", "gripper disc radius")
    put("r_0", _f(state, "r_0"), "m", "gripper inlet radius")
    put("h_star", _f(state, "h_star"), "m", "operating gap")
    put("z_face", _f(state, "z_gripper_face"), "m", "gripper disc face height")
    put("disc_t", gd["disc_t"], "m", "gripper disc thickness")
    put("gfair_h", gd["fairing_h"], "m", "gripper fairing height: duct + blower + nut gap under the base plate (M5)")
    put("gduct_l", gd["duct_l"], "m", "duct between the gripper disc and the blower (M5)")
    put("bat_pad_t", fr.bolt_head_h, "m", "battery pad on the top plate = socket bolt head height (frame.bolt_head_h)")
    put("gfair_r", gd["fairing_r"], "m", "gripper fairing outer radius around the blower (M5)")
    put("gfair_t", gd["fairing_wall"], "m", "gripper fairing wall (M5)")
    put("blower_d", gd["blower_d"], "m", "blower diameter")
    put("blower_l", gd["blower_l"], "m", "blower length")
    put_r("pad_size", _f(state, "R_g"), "pad_size_to_rg")
    put("pad_count", ratio("gripper_pad_count"), "-", DERIVED_RATIOS["gripper_pad_count"][1])

    # reference bodies
    put("bat_L", bat[0], "m", "battery length")
    put("bat_W", bat[1], "m", "battery width")
    put("bat_H", bat[2], "m", "battery height")
    put_r("bat_edge_r", bat[2], "battery_edge_r_to_h")
    bx, by, bz = _battery_position(state, lay)
    put("bat_x", bx, "m", "battery centre x")
    put("bat_y", by, "m", "battery centre y")
    put("bat_z", bz, "m", "battery centre z")
    fc = state.get("fc_dims")
    if fc:
        put("fc_L", fc[0], "m", "FC length")
        put("fc_W", fc[1], "m", "FC width")
        put("fc_H", fc[2], "m", "FC height")
    put("payload_d", pay.diameter, "m", "payload diameter")
    put("payload_t", pay.thickness, "m", "payload thickness")

    # sleeves on the tapering blade: the pod sleeve's inboard end and the two ends of the leg clamp
    def c_at(x):
        return float(blade_chord(x, arm["L"], arm["c_root"], arm["taper"]))

    h_pod, h_leg = arm["pod_sleeve_len"] / 2.0, leg["chord"] / 2.0
    same(c_at(arm["L"]), arm["c_tip"], "blade chord at the motor axis vs the tip chord")
    p.blade = blade_sections(arm["c_root"], arm["c_tip"], c_leg, arm["tc"], arm["t_wall"], arm["w_socket"],
                             extra={"pod_in": c_at(arm["L"] - h_pod), "leg_in": c_at(leg["x_arm"] - h_leg),
                                    "leg_out": c_at(leg["x_arm"] + h_leg)})
    p.blade["material"] = BLADE_MATERIAL[arm["key"]]
    p.blade["option"] = arm["key"]
    return p


def _battery_position(state, lay):
    """Battery centre from M1's mass table when present, else on the top plate (layout)."""
    for row in state.get("mass_table", []) or []:
        if "battery" in str(row.get("part", "")).lower():
            try:
                return float(row["x"]), float(row["y"]), float(row["z"])
            except (KeyError, TypeError, ValueError):
                break
    return 0.0, 0.0, lay["z_battery"]


def arm_angles(n_rotors: int = 4) -> list[float]:
    """Arm directions [rad], X configuration: 180/n + 360 i/n deg (quad: 45, 135, 225, 315)."""
    return [math.radians(180.0 / n_rotors + 360.0 * i / n_rotors) for i in range(n_rotors)]


def plate_polygon(half_side: float, r_clip: float, psi0_rad: float, n_rotors: int = 4) -> np.ndarray:
    """Plate outline (CCW, body frame xy): square turned with the box (edge normals on the arm directions,
    distance half_side), corners clipped by lines normal to the bisectors between the arms at r_clip.
    Same octagon as kestrel.m1_mass.layout.plate_outline (area s^2 - 4 d^2)."""
    lines = []
    for k in range(n_rotors):
        a = psi0_rad + 2.0 * math.pi * k / n_rotors
        lines.append((a, half_side))
        if r_clip < half_side / math.cos(math.pi / n_rotors):   # corner lies beyond the clip line
            lines.append((a + math.pi / n_rotors, r_clip))
    pts = []
    for (a1, d1), (a2, d2) in zip(lines, lines[1:] + lines[:1]):
        A = np.array([[math.cos(a1), math.sin(a1)], [math.cos(a2), math.sin(a2)]])
        pts.append(np.linalg.solve(A, [d1, d2]))
    return np.array(pts)
