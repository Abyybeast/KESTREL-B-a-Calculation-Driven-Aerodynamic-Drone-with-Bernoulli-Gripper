"""Module 1 — mass budget, centre of gravity and inertia tensor (PLAN §4).

    m_AUW = (1 + k_margin) sum m_i,      r_CG = sum m_i r_i / sum m_i
    I = sum [ I_i + m_i ((d_i . d_i) E - d_i d_i^T) ],   d_i = r_i - r_CG

Structural masses come from the module that sizes the part (M4 blade arms, root
sockets, hub plates and webs, motor pods, legs, M5 gripper) or, once M7 has run,
from the CAD solids.  Bought parts come from the catalog via M2.  Anything not
yet computed uses ``seed_masses`` and is labelled as a seed in the table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kestrel.core import plotting
from kestrel.core.context import Context
from kestrel.core.state import DesignState

from .layout import ARM_ANGLES, layout

SOURCE = "m1_mass"


# ---------------------------------------------------------------------------
# primitive inertias about the part's own CG, local axes (axis = local z)
# ---------------------------------------------------------------------------
def inertia_solid_cylinder(m: float, r: float, h: float) -> np.ndarray:
    ixx = m * (3 * r * r + h * h) / 12.0
    return np.diag([ixx, ixx, 0.5 * m * r * r])


def inertia_tube(m: float, ro: float, ri: float, h: float) -> np.ndarray:
    ixx = m * (3 * (ro * ro + ri * ri) + h * h) / 12.0
    return np.diag([ixx, ixx, 0.5 * m * (ro * ro + ri * ri)])


def inertia_box(m: float, a: float, b: float, c: float) -> np.ndarray:
    """Box with sides a (x), b (y), c (z)."""
    return np.diag([m * (b * b + c * c) / 12.0, m * (a * a + c * c) / 12.0, m * (a * a + b * b) / 12.0])


def inertia_ellipsoid_shell(m: float, a: float, b: float, c: float) -> np.ndarray:
    """Thin ellipsoidal shell with semi-axes a, b, c (exact for a sphere: 2/3 m R^2)."""
    return np.diag([m * (b * b + c * c) / 3.0, m * (a * a + c * c) / 3.0, m * (a * a + b * b) / 3.0])


def inertia_disk(m: float, r: float) -> np.ndarray:
    """Thin disk in the local x-y plane (prop disk average)."""
    return np.diag([m * r * r / 4.0, m * r * r / 4.0, m * r * r / 2.0])


def rot_z_to(direction: np.ndarray) -> np.ndarray:
    """Rotation matrix taking local z onto `direction`."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, d)
    s, c = np.linalg.norm(v), float(np.dot(z, d))
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


@dataclass
class Part:
    name: str
    category: str
    material: str
    mass: float
    pos: np.ndarray
    I_own: np.ndarray
    origin: str  # where the mass came from (catalog id, module, seed)


def combine(parts: list[Part]) -> tuple[float, np.ndarray, np.ndarray]:
    m = sum(p.mass for p in parts)
    r = sum(p.mass * p.pos for p in parts) / m
    E = np.eye(3)
    I = np.zeros((3, 3))
    for p in parts:
        d = p.pos - r
        I += p.I_own + p.mass * (np.dot(d, d) * E - np.outer(d, d))
    return m, r, I


# ---------------------------------------------------------------------------
# component list
# ---------------------------------------------------------------------------
def _mass(state: DesignState, key: str, seed: float, cad_key: str | None = None) -> tuple[float, str]:
    """Mass of a part group: CAD (M7) > sizing module > seed."""
    cad = state.get("cad_parts") or {}
    if cad_key and cad_key in cad:
        return float(cad[cad_key]["mass"]), "m7_cad"
    v = state.get(key)
    if v is not None:
        return float(v), state.source(key)
    return seed, "seed"


def build_parts(state: DesignState, ctx: Context) -> list[Part]:
    di, sd, sm = ctx.di, ctx.di.seed_dims, ctx.di.seed_masses
    lay = layout(state, ctx)
    mats = ctx.mats.assignments
    n = di.n_rotors
    parts: list[Part] = []

    # --- bought propulsion parts (catalog via M2) ---------------------------
    m_motor = float(state.get("motor_mass", sm["motors"] / n))
    m_prop = float(state.get("prop_mass", sm["props"] / n))
    m_esc = float(state.get("esc_mass", sm["escs"] / n))
    mo_d = float(state.get("motor_outer_d", sd["motor_outer_d"]))
    mo_h = float(state.get("motor_height", sd["motor_height"]))
    D = float(state.get("prop_D", sd["prop_D"]))
    src_m = state.get("motor_id", "seed")
    z_mid = 0.5 * (lay["z_top_plate"] + lay["z_base_plate"])  # inside the hub box
    for i, a in enumerate(ARM_ANGLES):
        pm = np.array(lay["motors"][i])
        parts.append(Part(f"motor_{i}", "propulsion", "bought", m_motor, pm, inertia_solid_cylinder(m_motor, mo_d / 2, mo_h), str(src_m)))
        pr = np.array(lay["rotors"][i])
        parts.append(Part(f"prop_{i}", "propulsion", "bought", m_prop, pr, inertia_disk(m_prop, D / 2 * 0.6), str(state.get("prop_id", "seed"))))
        pe = np.array([lay["r_root"] * math.cos(a), lay["r_root"] * math.sin(a), z_mid])
        parts.append(Part(f"esc_{i}", "propulsion", "bought", m_esc, pe, np.zeros((3, 3)), str(state.get("esc_id", "seed"))))

    # --- battery -------------------------------------------------------------
    m_bat = float(state.get("battery_mass", sm["battery"]))
    bd = lay["battery_dims"]
    parts.append(Part("battery", "propulsion", "bought", m_bat, np.array([0.0, 0.0, lay["z_battery"]]),
                      inertia_box(m_bat, *bd), str(state.get("battery_id", "seed"))))

    # --- avionics (FC between the plates) -----------------------------------
    m_av = float(state.get("avionics_mass", sm["avionics"]))
    parts.append(Part("avionics", "avionics", "bought", m_av, np.array([0.0, 0.0, z_mid]),
                      inertia_box(m_av, 0.06, 0.05, sd["fc_h"]), str(state.get("avionics_ids", "seed"))))

    # --- structure ------------------------------------------------------------
    L_arm = lay["L_arm"]
    m_bl, src = _mass(state, "m_arm_blades", sm["arm_blades"], "arm_blades")
    arm = state.get("arm")
    for i, a in enumerate(ARM_ANGLES):
        Rm = rot_z_to(np.array([math.cos(a), math.sin(a), 0.0]))
        if arm:
            # lumped at the element midpoints (rho A dx at the section centroid), the root piece bonded in the
            # socket and the stub inside the pod, in the arm frame shifted to the root clamp, then scaled to the
            # group mass
            x = np.asarray(arm["stations"], float)
            A = np.asarray(arm["A"], float)
            uc = np.asarray(arm["u_c"], float)
            w = list(arm["rho"] * 0.5 * (A[1:] + A[:-1]) * np.diff(x))
            pts = [[lay["r_root"] + 0.5 * (x[k] + x[k + 1]), 0.0, -0.5 * (uc[k] + uc[k + 1])] for k in range(len(x) - 1)]
            m_in = arm.get("m_root_in", 0.0)
            w.append(m_in)
            pts.append([lay["r_root"] - arm.get("L_socket", lay["L_socket"]) / 2, 0.0, -uc[0]])
            w.append(max(arm["m_blade"] - sum(w), 0.0))
            pts.append([lay["r_root"] + x[-1] + arm["r_floor"] / 2, 0.0, -uc[-1]])
            w = np.asarray(w) * (m_bl / n) / sum(w)
            pts = np.asarray(pts)
            c = (w[:, None] * pts).sum(axis=0) / w.sum()
            dd = pts - c
            I_loc = sum(wi * (np.dot(di_, di_) * np.eye(3) - np.outer(di_, di_)) for wi, di_ in zip(w, dd))
            pos = Rm @ c
        else:
            c_r = lay["c_root"]
            pos = Rm @ np.array([lay["r_root"] + L_arm / 2, 0.0, -c_r / 2])
            I_loc = inertia_box(m_bl / n, L_arm, sd["arm_t_root"], c_r)
        parts.append(Part(f"arm_blade_{i}", "structure", ctx.mats.assignments["arm_shell"], m_bl / n, pos,
                          Rm @ I_loc @ Rm.T, src))

    m_so, src = _mass(state, "m_arm_sockets", sm["arm_sockets"], "arm_sockets")
    r_so = lay["r_root"] - lay["L_socket"] / 2
    for i, a in enumerate(ARM_ANGLES):
        Rm = rot_z_to(np.array([math.cos(a), math.sin(a), 0.0]))
        I_loc = inertia_box(m_so / n, lay["L_socket"], lay["b_socket"], lay["c_root"])
        parts.append(Part(f"arm_socket_{i}", "structure", mats["arm_socket"], m_so / n,
                          Rm @ np.array([r_so, 0.0, -lay["c_root"] / 2]), Rm @ I_loc @ Rm.T, src))

    m_webs, src = _mass(state, "m_hub_webs", sm["hub_webs"], "hub_webs")
    side = lay["hub_side"]   # square box turned 45 deg: the yaw inertia of a square does not depend on the turn
    parts.append(Part("hub_webs", "structure", mats["hub_web"], m_webs, np.array([0.0, 0.0, z_mid]),
                      inertia_box(m_webs, side, side, lay["h_box"]), src))

    m_plates, src = _mass(state, "m_plates", sm["plates"], "plates")
    ps = 2.0 * lay["plate"]["half_side"]   # octagonal plate taken as its square (inertia slightly high)
    for zname, frac in (("z_base_plate", 0.5), ("z_top_plate", 0.5)):
        parts.append(Part(f"plate_{zname[2:]}", "structure", mats["base_plate"], m_plates * frac, np.array([0.0, 0.0, lay[zname]]),
                          inertia_box(m_plates * frac, ps, ps, lay["t_plate"]), src))

    m_pods, src = _mass(state, "m_motor_pods", sm["motor_pods"], "motor_pods")
    for i in range(n):
        pos = np.array(lay["motors"][i]) - np.array([0, 0, mo_h / 2])
        parts.append(Part(f"motor_pod_{i}", "structure", mats["motor_pod"], m_pods / n, pos, np.zeros((3, 3)), src))

    m_legs, src = _mass(state, "m_leg_fins", sm["leg_fins"], "leg_fins")
    legp = state.get("leg_params")
    for i, a in enumerate(ARM_ANGLES):
        if legp:
            x, y = legp["xy"][i]
            z = 0.5 * legp["z_bottom"]
        else:
            r = lay["r_root"] + 0.25 * L_arm
            x, y, z = r * math.cos(a), r * math.sin(a), 0.5 * lay["z_leg_bottom"]
        parts.append(Part(f"leg_fin_{i}", "structure", mats["leg_fin"], m_legs / n, np.array([x, y, z]), np.zeros((3, 3)), src))

    # --- gripper (blower + duct + disc + fairing) -----------------------------
    cad = state.get("cad_parts") or {}
    if "gripper_structure" in cad and state.get("blower_mass") is not None:
        # CAD solids (disc + fairing) + bought drive (blower, duct, wiring) from M5
        m_grip, src = float(cad["gripper_structure"]["mass"]) + float(state["blower_mass"]), "m7_cad+m5_gripper"
    else:
        m_grip, src = _mass(state, "m_gripper", sm["gripper"])
    gd = lay["gripper_dims"]
    z_g = 0.5 * (lay["z_base_plate"] + lay["z_gripper_face"])
    r_g = float(state.get("R_g", 0.045))
    parts.append(Part("gripper", "gripper", "mixed", m_grip, np.array([0.0, 0.0, z_g]),
                      inertia_solid_cylinder(m_grip, max(r_g, gd["blower_d"] / 2), gd["blower_l"]), src))
    return parts


def payload_part(ctx: Context, lay: dict) -> Part:
    pl = ctx.di.payload
    return Part("payload", "payload", "payload", pl.mass, np.array([0.0, 0.0, lay["z_payload"]]),
                inertia_solid_cylinder(pl.mass, pl.diameter / 2, pl.thickness), "requirements")


def run(state: DesignState, ctx: Context) -> dict:
    lay = layout(state, ctx)
    parts = build_parts(state, ctx)
    m_sum, r_cg, I = combine(parts)
    k = ctx.di.k_margin
    margin_mass = k * m_sum
    # margin mass (wiring, fasteners, glue) is spread like the parts themselves
    m_auw = m_sum + margin_mass
    I_auw = I * (1.0 + k)

    pay = payload_part(ctx, lay)
    scaled = [Part(p.name, p.category, p.material, p.mass * (1 + k), p.pos, p.I_own * (1 + k), p.origin) for p in parts]
    m_p, r_cg_p, I_p = combine(scaled + [pay])

    # first iteration: only the seed AUW is trusted (PLAN §4)
    seeded = all(p.origin == "seed" for p in parts if p.category in ("structure", "propulsion"))
    if state.iteration <= 1 and seeded:
        scale = ctx.di.seed_auw / m_auw
        m_auw = ctx.di.seed_auw
        I_auw = I_auw * scale

    table = [
        {"part": p.name, "category": p.category, "material": p.material, "mass": p.mass,
         "x": float(p.pos[0]), "y": float(p.pos[1]), "z": float(p.pos[2]), "origin": p.origin}
        for p in parts
    ]
    table.append({"part": "margin (wiring, fasteners, glue)", "category": "margin", "material": "-", "mass": margin_mass,
                  "x": float(r_cg[0]), "y": float(r_cg[1]), "z": float(r_cg[2]), "origin": f"k_margin={k}"})

    # fixed mass = everything that does not depend on the propulsion choice (for M2)
    m_fixed = sum(p.mass for p in parts if p.category not in ("propulsion",))
    S = SOURCE
    state.set("m_auw", m_auw, "kg", S)
    state.set("m_payload", ctx.di.payload.mass, "kg", S)
    state.set("m_total_payload", m_p, "kg", S)
    state.set("m_fixed", m_fixed, "kg", S, "structure + avionics + gripper, before margin")
    state.set("r_cg", r_cg, "m", S)
    state.set("r_cg_payload", r_cg_p, "m", S)
    state.set("dz_cg_payload", float(r_cg_p[2] - r_cg[2]), "m", S)
    state.set("I_tensor", I_auw, "kg m^2", S)
    state.set("I_tensor_payload", I_p, "kg m^2", S)
    state.set("mass_table", table, "kg, m", S)
    state.set("cg_offset_xy", float(math.hypot(r_cg[0], r_cg[1])), "m", S)
    state.set("z_rotor", float(lay["z_rotor"]), "m", S, "prop plane height above O (layout)")
    state.set("cg_below_rotor", float(lay["z_rotor"] - r_cg[2]), "m", S, "positive = CG below the rotor plane")

    if ctx.plots:
        _plot(table, state)
    return {"m_auw": m_auw, "r_cg": r_cg.tolist(), "Ixx": I_auw[0, 0], "Iyy": I_auw[1, 1], "Izz": I_auw[2, 2], "seeded": seeded}


def _plot(table: list[dict], state: DesignState) -> None:
    cats: dict[str, float] = {}
    for row in table:
        key = row["part"].rsplit("_", 1)[0] if row["part"][-1].isdigit() else row["part"]
        cats[key] = cats.get(key, 0.0) + row["mass"]
    items = sorted(cats.items(), key=lambda kv: kv[1])
    fig, ax = plotting.figure(size=(6.4, 4.6))
    ax.barh([plotting.words(k) for k, _ in items], [v * 1000 for _, v in items], color=plotting.color(0))
    for i, (_, v) in enumerate(items):
        ax.text(v * 1000 + 5, i, f"{v * 1000:.0f} g", va="center", fontsize=8)
    ax.set_xlim(0, max(v for _, v in items) * 1000 * 1.14)  # room for the value labels
    ax.set_xlabel("Mass [g]")
    ax.set_title(f"Mass budget — AUW {state['m_auw'] * 1000:.0f} g (iteration {state.iteration})")
    ax.grid(axis="y", alpha=0.0)
    plotting.save(fig, "mass_budget", SOURCE)
