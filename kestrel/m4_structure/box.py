"""Hub box girder (PLAN §7, blade-arm X frame).

The hub is a closed box girder, square in plan, turned so that each side faces one arm (the corners lie
on the body axes, between the arms):

    top plate   = compression flange   (the upper tab of each arm's root socket bolts under it)
    base plate  = tension flange       (the lower tab bolts on it)
    four webs   = the box sides; each arm lands on the web it faces, like a girder on a diaphragm

Opposite arms are in line, so the root moment of one arm crosses the hub through the flanges to the
other: flange force F_fl = M / h_box.  The web the arm faces takes the arm shear V.  The box side comes
from what it holds: the 30.5 mm flight-controller stack with its clearance (M9 rule).

All functions are pure; tests/test_box.py pins them with hand calculations.
"""

from __future__ import annotations

import math


# ---------------------------------------------------------------------------
# plate stability (Timoshenko & Gere, Theory of Elastic Stability, ch. 9)
# ---------------------------------------------------------------------------
def plate_buckling_stress(E: float, nu: float, t: float, b: float, k: float = 4.0) -> float:
    """Compression buckling of a long plate, all edges simply supported (k = 4):
    sigma_cr = k pi^2 E / (12 (1 - nu^2)) (t / b)^2."""
    return k * math.pi**2 * E / (12.0 * (1.0 - nu * nu)) * (t / b) ** 2


def shear_buckling_coefficient(h: float, a: float) -> float:
    """k_s of a simply supported web panel h deep, a long:  5.35 + 4 (h/a)^2 for a >= h, else 4 + 5.35 (h/a)^2."""
    return 5.35 + 4.0 * (h / a) ** 2 if a >= h else 4.0 + 5.35 * (h / a) ** 2


def shear_buckling_stress(E: float, nu: float, t: float, h: float, a: float) -> float:
    """tau_cr = k_s pi^2 E / (12 (1 - nu^2)) (t / h)^2, with h the smaller panel side."""
    ks = shear_buckling_coefficient(h, a)
    return ks * math.pi**2 * E / (12.0 * (1.0 - nu * nu)) * (t / min(h, a)) ** 2


# ---------------------------------------------------------------------------
# box girder
# ---------------------------------------------------------------------------
def flange_force(M: float, h_box: float) -> float:
    """Flange couple of a moment M over the flange centroid distance h_box."""
    return M / h_box


def web_shear_stress(V: float, h_w: float, t_w: float, n_webs: int = 2) -> float:
    """Average web shear: tau = V / (n_webs h_w t_w)."""
    return V / (n_webs * h_w * t_w)


def bredt_shear_flow(T: float, A_enclosed: float) -> float:
    """Shear flow of a closed thin-walled cell in torsion: q = T / (2 A)."""
    return T / (2.0 * A_enclosed)


def bearing_stress(F: float, d: float, t: float) -> float:
    """Bolt bearing on a plate: sigma_br = F / (d t)."""
    return F / (d * t)


def bolt_shear_stress(F: float, d: float, n_planes: int = 1) -> float:
    """Single-bolt shear: tau = F / (n pi d^2 / 4)."""
    return F / (n_planes * math.pi * d * d / 4.0)


def size_hub(*, M_root: float, V_root: float, T_torsion: float, R_node: float, side: float, h_box: float,
             b_root: float, t_plate: float, plate: dict, web_t_options: list[float], bolt_d: float, bolt: dict,
             node_bearing: float, sf: float) -> dict:
    """Check the hub box girder and pick the thinnest web that passes.

    M_root   arm moment at the web face [N m]          V_root  arm shear [N]
    T_torsion  twisting moment about the arm axis [N m] (a tangential leg load)
    R_node   largest socket-bolt load [N]              side    box side (each side faces one arm) [m]
    h_box    flange centroid distance [m]              b_root  socket tab width at the root [m]
    plate    material dict (E, nu, sigma_t, sigma_c, tau, bearing, rho)
    """
    a = side
    h_w = h_box - t_plate                       # web depth between the plates
    F_fl = flange_force(M_root, h_box)
    checks = {}
    # flange at the root: the force enters over the socket tab width b_root
    checks["flange strength at the root"] = plate["sigma_c"] * b_root * t_plate / F_fl
    # flange stability: the compressed plate is supported by the webs, side a
    s_avg = F_fl / (a * t_plate)
    checks["top flange buckling"] = plate_buckling_stress(plate["E"], plate["nu"], t_plate, a) / s_avg
    checks["plate bolt bearing"] = plate["bearing"] / bearing_stress(R_node, bolt_d, t_plate)
    checks["bolt shear"] = bolt["tau"] / bolt_shear_stress(R_node, bolt_d)
    # printed socket tab: thickness for bolt bearing with the safety factor (an output, not a check)
    t_lug = sf * R_node / (bolt_d * node_bearing)
    # torsion about the arm axis: closed cell normal to it, a wide and h_box deep
    q = bredt_shear_flow(T_torsion, a * h_box)
    checks["top plate torsion shear"] = plate["tau"] / (q / t_plate)
    web = None
    for t_w in sorted(web_t_options):
        tau = web_shear_stress(V_root, h_w, t_w, n_webs=1) + q / t_w
        sf_s = plate["tau"] / tau
        sf_b = shear_buckling_stress(plate["E"], plate["nu"], t_w, h_w, a) / tau
        web = {"t": t_w, "tau": tau, "SF_strength": sf_s, "SF_buckling": sf_b}
        if sf_s >= sf and sf_b >= sf:
            break
    checks["web shear"] = web["SF_strength"]
    checks["web shear buckling"] = web["SF_buckling"]
    m_webs = 4.0 * a * h_w * web["t"] * plate["rho"]
    return {"side": a, "h_box": h_box, "h_web": h_w, "F_flange": F_fl, "sigma_flange_avg": s_avg,
            "shear_flow_torsion": q, "t_web": web["t"], "t_lug": t_lug, "m_webs": m_webs,
            "SF": checks, "SF_min": min(checks.values()), "ok": min(checks.values()) >= sf}
