"""CAD parameter set: every dimension the CAD uses, derived from design_state.

This is the only place where geometry numbers are assembled.  Values come from
``design_state.json`` and from :func:`kestrel.m1_mass.layout.layout` (the vertical
stack and the hub box, the same function M1, M3, M4 and M5 use); the few CAD-only
choices (size of a gripper pad, notch shape, ...) are the named ratios in
:data:`DERIVED_RATIOS`, each expressed relative to a computed dimension, so they
scale with the design.  Ratios that a sizing module also uses (the motor-pod rim
and saddle) are read from the config (``ctx.di.frame``), not repeated here.

Two parts:

* scalar parameters ``p[alias] = P(value, unit, desc)`` (the FreeCAD Params sheet),
* ``p.truss``: the sized truss arm of M4 in the arm frame (x along the arm from the
  root, z up, top chords at z = 0), with the joint geometry worked out from the M4
  joint model (socket sleeves, gusset cheeks), in SI units.

Both the numpy mesh builder (``geometry.py``) and the FreeCAD macro template use
this parameter set, so the two CAD paths cannot drift apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Named CAD-only ratios (dimensionless).  Change here, never inline.
# ---------------------------------------------------------------------------
DERIVED_RATIOS: dict[str, tuple[float, str]] = {
    "canopy_tip_xi": (0.002, "nose/tail truncation of the canopy loft, fraction of canopy length (keeps end sections non-degenerate)"),
    "naca_axis_x_frac": (0.30, "member / leg axis at this chord fraction of a NACA 00xx section (max-thickness station)"),
    "notch_height_to_depth": (1.5, "breakaway-notch height / notch depth"),
    "notch_min_fraction": (0.1, "minimum remaining thickness fraction at the notch (if notch_depth >= half thickness)"),
    "notch_z_frac": (0.15, "notch position below the leg root, fraction of leg height"),
    "pad_size_to_rg": (0.12, "gripper rim-pad size / gripper disc radius"),
    "gripper_pad_count": (6, "number of rim friction pads"),
    "prop_disk_t_to_d": (0.005, "visual thickness of the prop reference disk / prop diameter"),
}


def ratio(name: str) -> float:
    return DERIVED_RATIOS[name][0]


# materials.yaml assignment keys of the truss parts, by section kind and joint kind (M4 build_options)
MEMBER_MATERIAL = {"rod": "truss_rod", "strip": "truss_strip", "airfoil": "truss_printed"}
NODE_MATERIAL = {"socket": "truss_node", "gusset": "truss_strip"}


# ---------------------------------------------------------------------------
# canopy shape
# ---------------------------------------------------------------------------

def canopy_factor(xi, x_max_frac: float, n_nose: float, n_tail: float):
    """Section scale factor f(xi) in [0, 1] along the canopy, xi = s/L from the nose.

    Nose (xi <= xi_m): superellipse  f = (1 - (1 - xi/xi_m)^n_nose)^(1/n_nose)  (n=2: ellipse).
    Tail (xi >  xi_m): power taper   f = 1 - ((xi - xi_m)/(1 - xi_m))^n_tail  (pointed tail).
    Section at xi is an ellipse with semi-axes f*W/2 (lateral) and f*H/2 (vertical).
    Identical to kestrel.m3_aero.canopy.Canopy.f (M3 sizes the shape, M7 draws it).
    """
    xi = np.asarray(xi, float)
    xm = float(x_max_frac)
    f = np.empty_like(xi)
    nose = xi <= xm
    u = np.clip(1.0 - xi[nose] / xm, 0.0, 1.0)
    f[nose] = (1.0 - u ** n_nose) ** (1.0 / n_nose)
    v = np.clip((xi[~nose] - xm) / (1.0 - xm), 0.0, 1.0)
    f[~nose] = 1.0 - v ** n_tail
    return f


def canopy_stations(n: int, x_max_frac: float, tip_xi: float) -> np.ndarray:
    """Station positions xi in [tip, 1-tip], clustered at both ends, max-thickness included."""
    t = np.linspace(0.0, np.pi, n)
    xi = tip_xi + (1.0 - 2.0 * tip_xi) * 0.5 * (1.0 - np.cos(t))
    xi = np.unique(np.append(xi, x_max_frac))
    return xi


def rib_stations(n_ribs: int, spacing: float, L: float) -> np.ndarray:
    """Rib positions xi = k s / L, k = 1..n_ribs, from the nose (M4: L split into n_ribs + 1 equal bays)."""
    return np.array([k * spacing / L for k in range(1, int(n_ribs) + 1)], float)


# ---------------------------------------------------------------------------
# parameter set
# ---------------------------------------------------------------------------

@dataclass
class P:
    value: float
    unit: str
    desc: str


class CadParams(dict):
    """dict[alias -> P] of scalar CAD parameters, plus ``.truss`` (SI, arm frame; see :func:`truss_cad`)."""

    truss: dict


def _f(state, key, default=None):
    v = state.get(key, default)
    if v is None:
        raise KeyError(f"M7 needs design_state key {key!r}")
    return v


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def truss_cad(tr: dict) -> dict:
    """Solid geometry of one truss arm from the M4 record (arm frame, SI).

    Members run between node centres.  Joints follow the M4 joint model
    (kestrel.m4_structure.truss.joint_mass):

    * socket: a printed node = core sphere of radius R_core = max(d/2 + w) over the rods it joins, and per
      rod a socket of outer radius R = d/2 + w: a solid plug from where it leaves the sphere,
      s0 = sqrt(R_core^2 - R^2), to the rod end s_end, then the sleeve (bore d, wall w) from s_end to
      s_end + l_e.  The rod ends at s_end = max(sqrt(R_core^2 - (d/2)^2), setback) from the node centre;
      the setback (largest (R_a + R_b) / sin theta to another member at the node) keeps the sockets of
      members at an acute angle clear of each other.  R_core, s_end and setback come from M4's joint_detail.
    * gusset: the strip ends at its setback (strips as cylinders of radius deep/2 + t_cheek); two cheeks of
      t_cheek per strip end, from the node centre to setback + l_ov, (w + 2 t_cheek) wide, either side.
    * integral: members overlap at the nodes; no node solids.

    Section orientation (strips, airfoils): the deep direction of kestrel.m3_aero.truss_aero.deep_direction
    (vertical projected normal to the member; the arm axis for vertical members), airfoil leading edge up.
    """
    from kestrel.m3_aero.truss_aero import deep_direction

    nodes = np.asarray(tr["nodes"], float)
    members = np.asarray(tr["members"], int)
    secs = tr["sections"]
    joint = str(tr.get("joint", "socket"))
    kinds = sorted({s["kind"] for s in secs})
    if len(kinds) != 1:
        raise ValueError(f"truss mixes section kinds {kinds}; M4 options use one kind per arm")
    detail = tr.get("joint_detail") or []
    n_nodes, n_mem = len(nodes), len(members)

    need = {"socket": ("l_e", "wall", "R_core", "s_end", "setback"), "gusset": ("l_ov", "setback")}.get(joint, ())
    for j in detail:
        miss = [k for k in need if k not in j]
        if miss:
            raise KeyError(f"truss joint_detail (node {j.get('node')}, member {j.get('member')}) lacks {miss}; "
                           "re-run M4 (kestrel.m4_structure.truss.joint_mass)")
    R = np.zeros(n_nodes)
    if joint == "socket":
        for j in detail:
            R[j["node"]] = float(j["R_core"])
    axes = [_unit(nodes[b] - nodes[a]) for a, b in members]
    lengths = [float(np.linalg.norm(nodes[b] - nodes[a])) for a, b in members]
    deep_dir = [deep_direction(ax) for ax in axes]
    trim = np.zeros((n_mem, 2))          # member end from the node centre: socket s_end, gusset setback

    sleeves, cheeks, notes = [], [], []
    for j in detail:
        i, n = int(j["member"]), int(j["node"])
        end = 0 if int(members[i][0]) == n else 1
        d, t = secs[i]["deep"], secs[i]["thin"]
        if joint == "socket":
            r_in, r_out = d / 2.0, d / 2.0 + j["wall"]
            if r_out > R[n] * (1.0 + 1e-9):
                raise ValueError(f"node {n}: socket of member {i} ({r_out * 1e3:.2f} mm) is wider than the core "
                                 f"R_core = {R[n] * 1e3:.2f} mm")
            s_end = float(j["s_end"])
            if s_end < math.sqrt(max(R[n] ** 2 - r_in ** 2, 0.0)) * (1.0 - 1e-6):
                raise ValueError(f"node {n}: rod {i} ends inside the core (s_end {s_end * 1e3:.2f} mm)")
            trim[i, end] = s_end
            # outer cylinder s0..s1 = solid plug (s0..s_end) + sleeve (s_end..s1); the bore starts at s_end
            sleeves.append({"member": i, "node": n, "end": end, "r_in": r_in, "r_out": r_out,
                            "s0": math.sqrt(max(R[n] ** 2 - r_out ** 2, 0.0)), "s1": s_end + float(j["l_e"])})
        elif joint == "gusset":
            trim[i, end] = float(j["setback"])
            cheeks.append({"member": i, "node": n, "end": end, "l_ov": float(j["l_ov"]), "w": d, "thin": t,
                           "t": float(tr.get("t_cheek", 0.0))})
    for i in range(n_mem):
        s = [x["s1"] for x in sleeves if x["member"] == i]
        if len(s) == 2 and sum(s) > lengths[i]:
            notes.append(f"member {i}: the two sockets meet ({sum(s) * 1e3:.1f} mm of sleeves on "
                         f"{lengths[i] * 1e3:.1f} mm)")
        if trim[i].sum() >= lengths[i]:
            raise ValueError(f"truss member {i} ({lengths[i] * 1e3:.1f} mm) is shorter than its two set-back "
                             f"ends ({trim[i, 0] * 1e3:.1f} + {trim[i, 1] * 1e3:.1f} mm)")

    # the drawn member prisms from the set-back ends: none should run into another
    clashes = member_clashes(nodes, members, secs, trim)
    for c in clashes:
        notes.append(f"node {c['node']}: members {c['members'][0]} and {c['members'][1]} ({c['angle_deg']:.0f} deg "
                     f"apart) overlap up to {c['s_clear'] * 1e3:.1f} mm from the node centre "
                     f"(member ends at {c['trim'] * 1e3:.1f} mm)")

    nb = int(tr["n_bays"])
    return {
        "clashes": clashes,
        "joint": joint,
        "nodes": nodes.tolist(),
        "members": members.tolist(),
        "kind": [s["kind"] for s in secs],
        "deep": [float(s["deep"]) for s in secs],
        "thin": [float(s["thin"]) for s in secs],
        "label": [s.get("label", "") for s in secs],
        "axis": [a.tolist() for a in axes],
        "length": lengths,
        "deep_dir": [d.tolist() for d in deep_dir],
        "trim": trim.tolist(),
        "node_R": R.tolist(),
        "sleeves": sleeves,
        "cheeks": cheeks,
        "tip_top": [3 * nb, 3 * nb + 1],
        "member_material": MEMBER_MATERIAL[kinds[0]],
        "node_material": NODE_MATERIAL.get(joint),
        "notes": notes,
    }


def section_outline(kind: str, deep: float, thin: float, xc: float, n: int = 24) -> np.ndarray:
    """Points on the outline of a member section in (deep direction, thin direction) coordinates: rod circle
    of radius deep/2, strip rectangle deep x thin, NACA 00xx airfoil (leading edge at +deep, axis at xc of
    the chord), as drawn by both CAD paths."""
    if kind == "rod":
        phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        return deep / 2.0 * np.column_stack([np.cos(phi), np.sin(phi)])
    if kind == "strip":
        t = np.linspace(-1.0, 1.0, max(n // 4, 2) + 1)[:-1]
        hd, ht = deep / 2.0, thin / 2.0
        one = np.ones_like(t)
        return np.vstack([np.column_stack([hd * t, -ht * one]), np.column_stack([hd * one, ht * t]),
                          np.column_stack([-hd * t, ht * one]), np.column_stack([-hd * one, -ht * t])])
    if kind == "airfoil":
        loop = naca00_loop(deep, thin / deep, max(n // 2, 8))
        return np.column_stack([xc * deep - loop[:, 0], loop[:, 1]])
    raise ValueError(kind)


def _inside_section(kind: str, deep: float, thin: float, xc: float, yd, ye, eps: float):
    """True where (yd, ye) lies inside the section by more than eps (same section as section_outline)."""
    if kind == "rod":
        return yd * yd + ye * ye < (deep / 2.0 - eps) ** 2
    if kind == "strip":
        return (np.abs(yd) < deep / 2.0 - eps) & (np.abs(ye) < thin / 2.0 - eps)
    x = (xc * deep - yd) / deep                       # chord fraction from the leading edge
    inside = (x > 0.0) & (x < 1.0)
    return inside & (np.abs(ye) < deep * naca00_half_thickness(np.clip(x, 0.0, 1.0), thin / deep) - eps)


def _clash_extent(ua, ta, ha, sa, ub, tb, hb, sb, xc, n_s: int, n_phi: int, eps: float) -> float | None:
    """Farthest station s on member a (from the shared node) whose section outline has a point inside the
    prism of member b (its section, from tb to hb along ub); None if there is none.  s* = (kind, deep, thin)."""
    from kestrel.m3_aero.truss_aero import deep_direction

    da, db = deep_direction(ua), deep_direction(ub)
    ea, eb = np.cross(ua, da), np.cross(ub, db)
    o = section_outline(*sa, xc, n_phi)
    s = np.linspace(ta, ha, n_s)
    q = s[:, None, None] * ua + o[None, :, 0, None] * da + o[None, :, 1, None] * ea
    ax = q @ ub
    hit = (ax > tb + eps) & (ax < hb - eps) & _inside_section(*sb, xc, q @ db, q @ eb, eps)
    hit = hit.any(axis=1)
    return float(s[hit].max()) if hit.any() else None


def member_clashes(nodes: np.ndarray, members: np.ndarray, sections: list[dict], trim: np.ndarray,
                   xc: float | None = None, n_s: int = 200, n_phi: int = 48, eps: float = 1e-7) -> list[dict]:
    """Members that run into each other next to a shared node.

    Each member is the prism the CAD draws (rod circle, strip rectangle, NACA airfoil; deep side along
    kestrel.m3_aero.truss_aero.deep_direction) from its trimmed end to mid-length.  Two members clash where
    a point of one's section outline lies inside the other (eps: touching does not count); s_clear is the
    farthest such station from the node centre.  Hand case: two rods of radius r_a, r_b at theta in one
    plane give s_clear = (r_b + r_a cos theta) / sin theta.  M4 sets member ends back by
    (h_a + h_b) / sin theta with the in-plane half-widths h of the padded sections
    (kestrel.m4_structure.truss.pair_setback), a bound on this test, so a sized truss should give none;
    one that remains is reported, not resolved.
    """
    xc = float(DERIVED_RATIOS["naca_axis_x_frac"][0] if xc is None else xc)
    sec = [(str(s["kind"]), float(s["deep"]), float(s["thin"])) for s in sections]
    out = []
    ends: dict[int, list[tuple[int, int]]] = {}
    for i, (a, b) in enumerate(members):
        ends.setdefault(int(a), []).append((i, 0))
        ends.setdefault(int(b), []).append((i, 1))
    for n, inc in ends.items():
        c = np.asarray(nodes[n], float)
        rays = []
        for i, end in inc:
            other = np.asarray(nodes[members[i][1 - end]], float)
            L = float(np.linalg.norm(other - c))
            rays.append((i, (other - c) / L, float(trim[i][end]), 0.5 * L))
        for k, (i, ui, ti, hi) in enumerate(rays):
            for j, uj, tj, hj in rays[k + 1:]:
                e = [x for x in (_clash_extent(ui, ti, hi, sec[i], uj, tj, hj, sec[j], xc, n_s, n_phi, eps),
                                 _clash_extent(uj, tj, hj, sec[j], ui, ti, hi, sec[i], xc, n_s, n_phi, eps))
                     if x is not None]
                if e:
                    ang = math.degrees(math.acos(float(np.clip(ui @ uj, -1.0, 1.0))))
                    out.append({"node": n, "members": [i, j], "angle_deg": ang, "s_clear": max(e),
                                "trim": max(ti, tj)})
    return out


def cad_params(state, ctx) -> CadParams:
    """All CAD dimensions in SI (metres, degrees for angles, - for ratios)."""
    from kestrel.m1_mass.layout import layout

    lay = layout(state, ctx)
    cp = _f(state, "canopy_params")
    leg = _f(state, "leg_params")
    tr = _f(state, "truss")
    hp = state.get("hub_params") or {}
    ribs = state.get("rib_params") or {}
    gd = _f(state, "gripper_dims")
    bat = list(_f(state, "battery_dims"))
    pay = ctx.di.payload
    di = ctx.di

    p = CadParams()

    def put(k, v, u, d):
        p[k] = P(float(v), u, d)

    def put_r(k, base, name):
        put(k, ratio(name) * base, "m", DERIVED_RATIOS[name][1])

    # canopy
    put("canopy_L", cp["L"], "m", "canopy length")
    put("canopy_W", cp["W"], "m", "canopy max width")
    put("canopy_H", cp["H"], "m", "canopy max height")
    put("canopy_xmax", cp["x_max_frac"], "-", "max-thickness position / L")
    put("canopy_nnose", cp["n_nose"], "-", "nose exponent")
    put("canopy_ntail", cp["n_tail"], "-", "tail exponent")
    put("canopy_t", cp["t_shell"], "m", "canopy shell thickness")
    put("canopy_zc", cp["z_center"], "m", "canopy axis height above O")
    put("canopy_xc", cp.get("x_center", 0.0), "m", "body-frame x of the canopy max-thickness station")
    put("canopy_inc", cp.get("incidence_deg", 0.0), "deg", "canopy nose-up incidence (negative = nose down)")
    put("canopy_tip_xi", ratio("canopy_tip_xi"), "-", DERIVED_RATIOS["canopy_tip_xi"][1])

    # canopy ring ribs (M4 box.size_ribs): equal bays along L, depth x t_rib, inside the skin
    n_ribs = int(ribs.get("n_ribs", 0) or 0)
    if n_ribs > 0:
        put("rib_n", n_ribs, "-", "number of canopy ring ribs")
        put("rib_t", ribs["t_rib"], "m", "rib thickness (along the canopy axis)")
        put("rib_depth", ribs["depth"], "m", "rib depth (radial, inward from the skin)")
        put("rib_spacing", ribs["spacing"], "m", "rib spacing along the canopy")
        xi = rib_stations(n_ribs, ribs["spacing"], cp["L"])
        f = canopy_factor(xi, cp["x_max_frac"], cp["n_nose"], cp["n_tail"])
        if ribs.get("f_ribs") is not None:      # M4 sized each ring at its own section: the same stations
            f_m4 = np.asarray(ribs["f_ribs"], float)
            if f_m4.shape != f.shape or not np.allclose(f_m4, f, rtol=0.0, atol=1e-9):
                raise ValueError(f"rib_params f_ribs {f_m4.tolist()} != canopy section factor at k spacing "
                                 f"{f.tolist()}")
            f = f_m4
        for k, (a, b) in enumerate(zip(xi, f)):
            put(f"rib_xi_{k:02d}", a, "-", f"rib {k}: s/L from the nose")
            put(f"rib_f_{k:02d}", b, "-", f"rib {k}: canopy section factor")

    # arms (truss) and hub box girder
    n_rot = int(getattr(di, "n_rotors", 4))
    put("n_rotors", n_rot, "-", "number of arms")
    put("arm_psi0", 180.0 / n_rot, "deg", "first arm direction from +x (X configuration)")
    L_wb = _f(state, "L_wheelbase")
    put("wheelbase", L_wb, "m", "motor-to-motor diagonal")
    put("r_motor", lay["r_motor"], "m", "motor axis radius from O")
    put("r_root", tr["r_root"], "m", "root-node centres from O (just outboard of the hub webs)")
    put("truss_L", tr["L"], "m", "truss arm length, root to tip stations")
    put("L_arm", lay["L_arm"], "m", "free arm length r_motor - r_root")
    put("h_root", tr["h_root"], "m", "truss depth at the root (top chords to bottom chord)")
    put("h_tip", tr["h_tip"], "m", "truss depth at the tip")
    put("b_root", tr["b_root"], "m", "top-chord spacing at the root")
    put("b_tip", tr["b_tip"], "m", "top-chord spacing at the tip")
    put("node_r", tr["node_r"], "m", "root-node half-size (chord centre to plate face)")
    put("naca_xc", ratio("naca_axis_x_frac"), "-", DERIVED_RATIOS["naca_axis_x_frac"][1])
    put("hub_side", lay["hub_side"], "m", "hub box side, web centreline to centreline (each side faces one arm)")
    put("t_web", lay["t_web"], "m", "hub web thickness")
    t_pl = lay["t_plate"]
    put("plate_t", t_pl, "m", "plate (box flange) thickness")
    put("z_top_plate", lay["z_top_plate"], "m", "top plate mid-plane (c_node + t/2)")
    put("z_base_plate", lay["z_base_plate"], "m", "base plate mid-plane (-(h_root + c_node + t/2))")
    put("plate_z_top", lay["z_base_plate"] + t_pl / 2.0, "m", "base plate top face (floor of the board stack)")
    put("top_plate_z_bot", lay["z_top_plate"] - t_pl / 2.0, "m", "top plate bottom face (ceiling of the board stack)")
    put("z_web_lo", lay["z_base_plate"] + t_pl / 2.0, "m", "web bottom (base plate top face)")
    put("z_web_hi", lay["z_top_plate"] - t_pl / 2.0, "m", "web top (top plate bottom face)")
    put("plate_half_side", lay["plate"]["half_side"], "m", "plate square half-side (turned with the box)")
    put("plate_r_clip", lay["plate"]["r_clip"], "m", "plate corner clip distance from O (past the box corners)")
    if hp.get("side") is not None and abs(float(hp["side"]) - lay["hub_side"]) > 1e-9:
        raise ValueError(f"hub_params side {hp['side']} != layout hub_side {lay['hub_side']}")

    # motors, pods, props
    mot_d = _f(state, "motor_outer_d")
    put("motor_d", mot_d, "m", "motor outer diameter")
    put("motor_h", _f(state, "motor_height"), "m", "motor height")
    put("motor_bc", state.get("motor_bolt_circle", 0.5 * mot_d), "m", "motor bolt circle")
    wall = float(di.printed_wall_min)
    fr = di.frame
    put("pod_r", mot_d / 2.0 + fr.pod_rim_to_wall * wall, "m",
        f"pod floor radius: motor radius + frame.pod_rim_to_wall ({fr.pod_rim_to_wall:g}) x printed_wall_min")
    put("pod_t", di.seed_dims["pod_base_t"], "m", "pod floor thickness (layout: motor base = c_node + pod_base_t)")
    put("pod_z0", lay["c_node"], "m", "pod floor underside (top of the tip top nodes, layout c_node)")
    put("saddle_len", fr.pod_saddle_len_to_motor_d * mot_d, "m",
        f"pod saddle length along the arm: frame.pod_saddle_len_to_motor_d ({fr.pod_saddle_len_to_motor_d:g}) x motor_d")
    put("saddle_w", 2.0 * (tr["node_r"] + wall), "m", "saddle width across the arm: node + printed wall each side")
    put("prop_D", _f(state, "prop_D"), "m", "prop diameter")
    put("z_rotor", lay["z_rotor"], "m", "prop plane height above O (layout)")
    put_r("prop_t", _f(state, "prop_D"), "prop_disk_t_to_d")

    # centre stack (M9 boards): M3 hole pattern through both plates, board yaw, stack clearances
    el = getattr(di, "electronics", None)
    if el is not None:
        from kestrel.m9_electronics.boards import board_yaw_deg
        put("stack_pattern", el.stack_pattern, "m", "FC/PDB M3 hole pattern (square)")
        put("stack_hole_d", el.stack_hole_d, "m", "M3 clearance hole in the plates")
        put("pcb_yaw", board_yaw_deg(), "deg", "board yaw about +z: each ESC edge faces its motor arm (turned with the box)")
        put("stack_clear", el.stack_clearance, "m", "min. gap part -> next board or plate; the slack is spread evenly")
        put("spacer_d", el.stack_spacer_d, "m", "M3 round spacer outer diameter")

    # legs
    put("leg_chord", leg["chord"], "m", "leg fin chord")
    put("leg_tc", leg["tc"], "-", "leg fin thickness ratio")
    put("leg_h", leg["height"], "m", "leg fin height")
    put("leg_z_bottom", leg["z_bottom"], "m", "leg fin bottom (ground contact)")
    put("notch_depth", leg["notch_depth"], "m", "breakaway notch depth per side")
    put_r("notch_h", leg["notch_depth"], "notch_height_to_depth")
    put("notch_z_frac", ratio("notch_z_frac"), "-", DERIVED_RATIOS["notch_z_frac"][1])
    put("notch_min", ratio("notch_min_fraction"), "-", DERIVED_RATIOS["notch_min_fraction"][1])
    for i, (x, y) in enumerate(leg["xy"]):
        put(f"leg{i}_x", x, "m", f"leg {i} x (under the bottom node of station {leg.get('station', '?')})")
        put(f"leg{i}_y", y, "m", f"leg {i} y")

    # gripper
    put("R_g", _f(state, "R_g"), "m", "gripper disc radius")
    put("r_0", _f(state, "r_0"), "m", "gripper inlet radius")
    put("h_star", _f(state, "h_star"), "m", "operating gap")
    put("z_face", _f(state, "z_gripper_face"), "m", "gripper disc face height")
    put("disc_t", gd["disc_t"], "m", "gripper disc thickness")
    put("gfair_h", gd["fairing_h"], "m", "gripper fairing height")
    put("blower_d", gd["blower_d"], "m", "blower diameter")
    put("blower_l", gd["blower_l"], "m", "blower length")
    put_r("pad_size", _f(state, "R_g"), "pad_size_to_rg")
    put("pad_count", ratio("gripper_pad_count"), "-", DERIVED_RATIOS["gripper_pad_count"][1])

    # reference bodies
    put("bat_L", bat[0], "m", "battery length")
    put("bat_W", bat[1], "m", "battery width")
    put("bat_H", bat[2], "m", "battery height")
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

    p.truss = truss_cad(tr)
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


def naca00_half_thickness(x, tc: float):
    """NACA 4-digit symmetric half-thickness (closed trailing edge), x = chord fraction."""
    x = np.asarray(x, float)
    return 5.0 * tc * (0.2969 * np.sqrt(np.clip(x, 0, None)) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)


def naca00_loop(chord: float, tc: float, n: int = 40) -> np.ndarray:
    """Closed CCW NACA 00xx loop in (u, v): u along chord from LE (0) to TE (chord)."""
    beta = np.linspace(0.0, np.pi, n + 1)
    x = 0.5 * (1.0 - np.cos(beta))  # 0 .. 1 cosine spacing
    yt = naca00_half_thickness(x, tc)
    upper = np.column_stack([x[::-1], yt[::-1]])          # TE -> LE (includes both)
    lower = np.column_stack([x[1:-1], -yt[1:-1]])         # LE -> TE (exclusive)
    loop = np.vstack([upper, lower]) * chord
    return loop
