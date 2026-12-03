"""Truss arm (PLAN §7, truss frame): a tapered tri-chord cantilever truss, sized like a cantilever truss bridge.

Local arm frame: x along the arm from the root (hub flange, x = 0) to the motor axis (x = L), y lateral,
z up.  Each bay is a triangular prism.  Two top chords (T+, T-) run at z = 0, y = +-b(x)/2; they carry the
motor seat.  One bottom chord (B) runs at y = 0, z = -h(x).  Each of the three faces has a Warren diagonal,
and each station has a triangular section frame (three struts).

Every bay adds 3 nodes (9 degrees of freedom) and 9 members.  With the 3 root nodes pinned to the hub, the
truss is statically determinate (Maxwell: m = 3 j) and stable.  So its member forces do not depend on the
member sizes, and each member can be sized for its own force (fully stressed design).  Stiffness
(deflection, R8) and frequency (R9) are then met by upsizing the members that matter most per gram.

Analysis: direct stiffness method for a pin-jointed space truss (3 DOF per node), static and modal (lumped
mass).  Member checks follow structural practice for trusses: tension yield/rupture, compression with the
Euler-Johnson column curve, slenderness limits (KL/r <= 200 compression, 300 tension, AISC 360 E2/D1
recommendation), and joint strength.

All functions are pure; tests/test_truss.py pins them with hand calculations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh

from . import beam as bm

TOP_P, TOP_M, BOT = 0, 1, 2  # node order within a station


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
@dataclass
class Truss:
    nodes: np.ndarray            # (N, 3) [m], local arm frame
    members: np.ndarray          # (M, 2) node indices
    group: list[str]             # member group per member
    stations: np.ndarray         # x of each station
    h: np.ndarray                # depth at each station
    b: np.ndarray                # top-chord spacing at each station
    fixed: np.ndarray            # root node indices (pinned to the hub)

    @property
    def n_bays(self) -> int:
        return len(self.stations) - 1

    def node(self, k: int, j: int) -> int:
        """Node index of station k, position j (TOP_P, TOP_M, BOT)."""
        return 3 * k + j

    @property
    def tip(self) -> tuple[int, int, int]:
        k = self.n_bays
        return self.node(k, TOP_P), self.node(k, TOP_M), self.node(k, BOT)

    def lengths(self) -> np.ndarray:
        d = self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]]
        return np.linalg.norm(d, axis=1)

    def directions(self) -> np.ndarray:
        d = self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]]
        return d / np.linalg.norm(d, axis=1)[:, None]


def tri_chord(L: float, n_bays: int, h_root: float, h_tip: float, b_root: float, b_tip: float) -> Truss:
    """Tapered tri-chord cantilever: depth h and top-chord spacing b vary linearly from root to tip."""
    if n_bays < 1 or L <= 0 or min(h_root, h_tip, b_root, b_tip) <= 0:
        raise ValueError("tri_chord needs L > 0, n_bays >= 1 and positive depths and widths")
    x = np.linspace(0.0, L, n_bays + 1)
    h = h_root + (h_tip - h_root) * x / L
    b = b_root + (b_tip - b_root) * x / L
    nodes = np.zeros((3 * (n_bays + 1), 3))
    for k in range(n_bays + 1):
        nodes[3 * k + TOP_P] = (x[k], +b[k] / 2.0, 0.0)
        nodes[3 * k + TOP_M] = (x[k], -b[k] / 2.0, 0.0)
        nodes[3 * k + BOT] = (x[k], 0.0, -h[k])
    mem: list[tuple[int, int]] = []
    grp: list[str] = []

    def add(a, c, g):
        mem.append((a, c))
        grp.append(g)

    for k in range(n_bays):
        n0, n1 = 3 * k, 3 * (k + 1)
        add(n0 + TOP_P, n1 + TOP_P, "top_chord")
        add(n0 + TOP_M, n1 + TOP_M, "top_chord")
        add(n0 + BOT, n1 + BOT, "bottom_chord")
        # Warren diagonals, direction alternating bay by bay
        if k % 2 == 0:
            add(n0 + TOP_P, n1 + TOP_M, "diag_top")
            add(n0 + BOT, n1 + TOP_P, "diag_side")
            add(n0 + BOT, n1 + TOP_M, "diag_side")
        else:
            add(n0 + TOP_M, n1 + TOP_P, "diag_top")
            add(n0 + TOP_P, n1 + BOT, "diag_side")
            add(n0 + TOP_M, n1 + BOT, "diag_side")
        # section frame at the outboard station
        add(n1 + TOP_P, n1 + TOP_M, "strut_top")
        add(n1 + TOP_P, n1 + BOT, "strut_side")
        add(n1 + TOP_M, n1 + BOT, "strut_side")
    return Truss(nodes, np.array(mem, dtype=int), grp, x, h, b, np.array([0, 1, 2]))


# ---------------------------------------------------------------------------
# direct stiffness method (pin-jointed space truss)
# ---------------------------------------------------------------------------
def stiffness(nodes: np.ndarray, members: np.ndarray, EA: np.ndarray) -> np.ndarray:
    """Global stiffness matrix, 3 DOF per node: k_e = EA/L [e e^T, -e e^T; -e e^T, e e^T]."""
    n = len(nodes)
    a, c = members[:, 0], members[:, 1]
    d = nodes[c] - nodes[a]
    L = np.linalg.norm(d, axis=1)
    e = d / L[:, None]
    k = (np.asarray(EA, float) / L)[:, None, None] * np.einsum("mi,mj->mij", e, e)   # (M, 3, 3)
    K = np.zeros((n, 3, n, 3))
    i3 = np.arange(3)
    for rows, cols, sgn in ((a, a, 1.0), (c, c, 1.0), (a, c, -1.0), (c, a, -1.0)):
        np.add.at(K, (rows[:, None, None], i3[None, :, None], cols[:, None, None], i3[None, None, :]), sgn * k)
    return K.reshape(3 * n, 3 * n)


def free_dofs(n_nodes: int, fixed: np.ndarray) -> np.ndarray:
    fixed_dofs = {3 * int(i) + j for i in fixed for j in range(3)}
    return np.array([d for d in range(3 * n_nodes) if d not in fixed_dofs], dtype=int)


def solve_static(nodes: np.ndarray, members: np.ndarray, EA: np.ndarray, fixed: np.ndarray,
                 loads: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Displacements (N, 3), member axial forces (M,) (tension +) and support reactions (N, 3)."""
    K = stiffness(nodes, members, EA)
    f = free_dofs(len(nodes), fixed)
    P = np.asarray(loads, float).reshape(-1)
    u = np.zeros(3 * len(nodes))
    u[f] = np.linalg.solve(K[np.ix_(f, f)], P[f])
    R = (K @ u - P).reshape(-1, 3)
    U = u.reshape(-1, 3)
    d = nodes[members[:, 1]] - nodes[members[:, 0]]
    L = np.linalg.norm(d, axis=1)
    e = d / L[:, None]
    N = EA / L * np.einsum("ij,ij->i", e, U[members[:, 1]] - U[members[:, 0]])
    return U, N, R


def modal(nodes: np.ndarray, members: np.ndarray, EA: np.ndarray, fixed: np.ndarray, m_node: np.ndarray,
          n_modes: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Natural frequencies [Hz] and mode shapes (N, 3, n) with lumped node masses: K phi = w^2 M phi."""
    K = stiffness(nodes, members, EA)
    f = free_dofs(len(nodes), fixed)
    Md = np.repeat(np.asarray(m_node, float), 3)
    w2, v = eigh(K[np.ix_(f, f)], np.diag(Md[f]))
    w2 = np.clip(w2, 0.0, None)
    k = min(n_modes, len(w2))
    full = np.zeros((3 * len(nodes), k))
    full[f] = v[:, :k]
    return np.sqrt(w2[:k]) / (2.0 * math.pi), full.reshape(len(nodes), 3, k)


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Section:
    """Member cross-section.  'deep' lies along the vertical-ish direction normal to the member axis
    (strip width, airfoil chord), 'thin' across it; for a rod both are the diameter."""
    kind: str        # "rod", "strip", "airfoil"
    A: float         # area [m^2]
    I_min: float     # weakest second moment [m^4] (buckling)
    deep: float      # [m]
    thin: float      # [m]
    label: str

    @property
    def r_min(self) -> float:
        return math.sqrt(self.I_min / self.A)


def rod(d: float) -> Section:
    """Solid round rod: A = pi d^2 / 4, I = pi d^4 / 64."""
    return Section("rod", math.pi * d * d / 4.0, math.pi * d**4 / 64.0, d, d, f"rod {d * 1e3:.1f}")


def strip(t: float, w: float) -> Section:
    """Rectangular strip cut from a plate of thickness t, width w: A = t w, I_min = w t^3 / 12 (t <= w)."""
    a, c = min(t, w), max(t, w)
    return Section("strip", t * w, c * a**3 / 12.0, c, a, f"strip {t * 1e3:.1f}x{w * 1e3:.1f}")


def airfoil(c: float, tc: float) -> Section:
    """Solid NACA 00xx member of chord c (printed): area and weak-axis I from beam.naca_section."""
    s = bm.naca_section(c, tc)
    return Section("airfoil", s["A"], s["I_weak"], c, tc * c, f"NACA {tc * 100:02.0f} c{c * 1e3:.0f}")


# ---------------------------------------------------------------------------
# member strength
# ---------------------------------------------------------------------------
def johnson_transition(E: float, sigma_c: float) -> float:
    """Slenderness where the Euler and Johnson curves meet: lambda_c = pi sqrt(2 E / sigma_c)."""
    return math.pi * math.sqrt(2.0 * E / sigma_c)


def column_stress(E: float, sigma_c: float, slenderness: float) -> float:
    """Euler-Johnson column curve: critical stress at KL/r.

    lambda >= lambda_c:  sigma_cr = pi^2 E / lambda^2          (Euler, elastic buckling)
    lambda <  lambda_c:  sigma_cr = sigma_c (1 - sigma_c lambda^2 / (4 pi^2 E))   (Johnson parabola)
    """
    lam = max(slenderness, 0.0)
    if lam >= johnson_transition(E, sigma_c):
        return math.pi**2 * E / lam**2
    return sigma_c * (1.0 - sigma_c * lam**2 / (4.0 * math.pi**2 * E))


@dataclass(frozen=True)
class Material:
    name: str
    E: float
    rho: float
    sigma_t: float   # design tensile strength (printed: across-layer knock-down already applied)
    sigma_c: float   # design compressive (crushing) strength


def member_capacity(sec: Section, mat: Material, L: float, K_eff: float) -> tuple[float, float, float]:
    """Tension capacity, compression capacity [N] and slenderness K L / r."""
    lam = K_eff * L / sec.r_min
    return mat.sigma_t * sec.A, column_stress(mat.E, mat.sigma_c, lam) * sec.A, lam


def member_frequency(sec: Section, mat: Material, L: float) -> float:
    """First bending mode of a member pinned at both ends (local mode, axial load neglected):
    f = pi / (2 L^2) sqrt(E I_min / (rho A))."""
    return math.pi / (2.0 * L * L) * math.sqrt(mat.E * sec.I_min / (mat.rho * sec.A))


# ---------------------------------------------------------------------------
# joints
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JointRule:
    """How members are joined.

    kind = "socket":  rod bonded into a printed node socket (adhesive shear over pi d l_e; the printed
                      socket ring carries the force in tension: pi ((r + w)^2 - r^2) sigma_node).
    kind = "gusset":  strip bonded into a slotted gusset (two cheeks; adhesive on both faces: 2 l_ov w).
    kind = "integral": printed in one piece with the members (no adhesive; nodes are member overlap).
    """
    kind: str
    tau_adh: float = 0.0        # adhesive design shear strength [Pa]
    sigma_node: float = 0.0     # printed node allowable (across-layer) [Pa]
    rho_node: float = 0.0       # node material density [kg/m^3]
    wall_min: float = 0.0       # minimum printed socket wall / gusset cheek [m]
    embed_min: float = 3.0      # socket: minimum embedment, in rod diameters
    overlap_min: float = 0.0    # gusset: minimum bonded overlap [m] (the lap-shear coupon overlap at which
                                # the adhesive's tau_adh is measured)


def socket_size(d: float, N: float, rule: JointRule, sf: float) -> tuple[float, float]:
    """Embedment length l_e and socket wall w for a rod of diameter d carrying |N| with safety factor sf.

    Adhesive:  sf |N| <= tau_adh pi d l_e          ->  l_e = sf |N| / (tau_adh pi d), at least embed_min d
    Socket:    sf |N| <= sigma_node pi ((r+w)^2 - r^2)  ->  w = sqrt(r^2 + sf |N| / (pi sigma_node)) - r
    """
    r = d / 2.0
    l_e = max(rule.embed_min * d, sf * abs(N) / (rule.tau_adh * math.pi * d))
    w = max(rule.wall_min, math.sqrt(r * r + sf * abs(N) / (math.pi * rule.sigma_node)) - r)
    return l_e, w


def gusset_overlap(w: float, N: float, rule: JointRule, sf: float) -> float:
    """Overlap length of a strip of width w bonded on both faces: sf |N| <= tau_adh 2 l_ov w, and at least
    the coupon overlap the adhesive strength tau_adh was measured on (rule.overlap_min)."""
    return max(rule.overlap_min, sf * abs(N) / (2.0 * rule.tau_adh * w))


def socket_plug(R: float, R_c: float, s_end: float) -> float:
    """Volume of the solid plug (radius R) that joins a socket sleeve to the core sphere (radius R_c >= R),
    counted outside the sphere only.  The plug runs along the member from s0 = sqrt(R_c^2 - R^2), where the
    sphere is R wide, to the rod end s_end; the sphere is sqrt(R_c^2 - s^2) wide at s, so

        V = pi [(R^2 - R_c^2)(b - s0) + (b^3 - s0^3) / 3] + pi R^2 max(s_end - R_c, 0),   b = min(s_end, R_c).

    Without the plug the sleeve (bore r, outer R) would touch the core only along a circle."""
    s0 = math.sqrt(max(R_c * R_c - R * R, 0.0))
    b = min(s_end, R_c)
    if b <= s0:
        return 0.0
    return math.pi * ((R * R - R_c * R_c) * (b - s0) + (b**3 - s0**3) / 3.0) + math.pi * R * R * max(s_end - R_c, 0.0)


def pair_setback(h_a: float, h_b: float, cos_ab: float) -> float:
    """Distance from the node centre beyond which two members stay clear of each other.  Their axes leave the
    node at an angle theta (cos_ab = cos theta); h_a, h_b are their half-widths in the plane of the two axes
    (a rod: its radius).  Projected on that plane, a point of member a at distance s lies s sin(theta) from
    the axis of b, so s >= (h_a + h_b) / sin(theta) keeps the projections apart, and with them the members.
    Members at 90 deg or more only meet inside the core (0 here)."""
    if cos_ab <= 0.0:
        return 0.0
    sin_ab = math.sqrt(max(1.0 - cos_ab * cos_ab, 0.0))
    return math.inf if sin_ab < 1e-9 else (h_a + h_b) / sin_ab


def half_width(sec: Section, u: np.ndarray, v: np.ndarray, pad: float) -> float:
    """Half-extent along v (unit, normal to the member axis u) of the section grown by pad on every face.
    Rods are round; strips and airfoils (as their bounding rectangle) are turned with their deep side along
    the deep direction of M3/M7 (the vertical projected normal to the member)."""
    if sec.kind == "rod":
        return sec.deep / 2.0 + pad
    from kestrel.m3_aero.truss_aero import deep_direction   # lazy: M3 is imported after this module

    d = deep_direction(u)
    e = np.cross(u, d)
    return (sec.deep / 2.0 + pad) * abs(float(d @ v)) + (sec.thin / 2.0 + pad) * abs(float(e @ v))


def node_members(truss: Truss) -> dict[int, list[tuple[int, np.ndarray]]]:
    """For every node: (member, unit vector from the node along the member)."""
    out: dict[int, list[tuple[int, np.ndarray]]] = {}
    for i, (a, c) in enumerate(truss.members):
        d = truss.nodes[c] - truss.nodes[a]
        u = d / np.linalg.norm(d)
        out.setdefault(int(a), []).append((i, u))
        out.setdefault(int(c), []).append((i, -u))
    return out


def node_pairs(truss: Truss) -> dict[int, tuple[list, list]]:
    """Per node: its rays (node_members) and, for every pair of members leaving it,
    (i, j, cos theta, sin theta, |d_i.v_i|, |e_i.v_i|, |d_j.v_j|, |e_j.v_j|): the direction cosines of each
    section's deep (d) and thin (e) sides with the in-plane normal v of its axis.  Geometry only, so it is
    worked out once per truss (the sizing loop calls joint_mass at every step)."""
    cache = getattr(truss, "_pair_cache", None)
    if cache is not None:
        return cache
    from kestrel.m3_aero.truss_aero import deep_direction   # lazy: M3 is imported after this module

    cache = {}
    for node, rays in node_members(truss).items():
        pairs = []
        for k, (i, ui) in enumerate(rays):
            for j, uj in rays[k + 1:]:
                c = float(ui @ uj)
                n = np.cross(ui, uj)
                sn = float(np.linalg.norm(n))
                if sn < 1e-12:
                    pairs.append((i, j, c, 0.0, 1.0, 0.0, 1.0, 0.0))
                    continue
                n /= sn
                f = []
                for u in (ui, uj):
                    v = np.cross(n, u)
                    d = deep_direction(u)
                    f += [abs(float(d @ v)), abs(float(np.cross(u, d) @ v))]
                pairs.append((i, j, c, sn, *f))
        cache[node] = (rays, pairs)
    truss._pair_cache = cache
    return cache


def _h(sec: Section, kd: float, ke: float, pad: float) -> float:
    """half_width from cached direction cosines."""
    if sec.kind == "rod":
        return sec.deep / 2.0 + pad
    return (sec.deep / 2.0 + pad) * kd + (sec.thin / 2.0 + pad) * ke


def setbacks(rays: list[tuple[int, np.ndarray]], pairs: list, secs: list[Section],
             pad: dict[int, float], obtuse: bool = False) -> dict[int, float]:
    """Setback of each member end at one node: the largest pair_setback with any other member there, with
    the half-widths taken in the plane of each pair (pad: socket wall or gusset cheek of each member).

    obtuse (gussets, which have no core sphere): members theta >= 90 deg apart also meet near the node.  In
    the plane of the pair, member j (half-width h_j, from its own setback s_j >= 0 on) reaches at most
    s_j cos theta + h_j sin theta <= h_j sin theta along member i, so s_i >= h_j sin theta keeps i clear of j
    (and s_j >= h_i sin theta keeps j clear of i): h at 90 deg, nothing for members in line."""
    out = {i: 0.0 for i, _ in rays}
    for i, j, c, sn, kdi, kei, kdj, kej in pairs:
        hi, hj = _h(secs[i], kdi, kei, pad[i]), _h(secs[j], kdj, kej, pad[j])
        if c <= 0.0:
            if obtuse:
                out[i] = max(out[i], hj * sn)
                out[j] = max(out[j], hi * sn)
            continue
        s = math.inf if sn < 1e-9 else (hi + hj) / sn
        out[i] = max(out[i], s)
        out[j] = max(out[j], s)
    return out


def joint_mass(truss: Truss, secs: list[Section], N_abs: np.ndarray, rule: JointRule, sf: float,
               t_cheek: float = 0.0) -> tuple[np.ndarray, dict]:
    """Mass at every node [kg] for the joint rule, and joint details (embedment, walls, overlaps, setbacks).

    socket: core sphere of radius R_c = max(d/2 + w) over the rods at the node; each rod ends where it is clear
            of every other rod's socket and of the core, s_end = max(sqrt(R_c^2 - (d/2)^2), setback); a solid
            plug of the socket's outer radius joins the core to the rod end (socket_plug, outside the sphere),
            and the sleeve runs l_e past it.  Plugs of members at an acute angle overlap each other next to the
            core (counted twice, conservative).
    gusset: two cheeks per strip, from the node to the strip end (setback, also from members 90 deg or more
            apart: no core) and l_ov past it.
    Both:   the member itself runs between its two ends only: info["trim"][i] = (end at the first node, end at
            the second node) from the node centres (s_end or setback), so the member mass is
            rho A (L - trim_0 - trim_1).  Where the sleeves or cheeks of the two ends would overlap
            (trim_0 + l_0 + trim_1 + l_1 > L) they meet: each length is cut in proportion so that together
            they span the member once, l_k (L - trim_0 - trim_1) / (l_0 + l_1), and nothing is counted twice.
            joint_detail keeps the built length (l_e / l_ov) and the required one (l_e_req / l_ov_req).
    """
    nM = len(truss.members)
    m = np.zeros(len(truss.nodes))
    info: dict = {"kind": rule.kind, "trim": np.zeros((nM, 2)), "detail": []}
    if rule.kind == "integral":
        return m, info
    L = truss.lengths()
    ends: list[dict] = []
    for node, (rays, pairs) in node_pairs(truss).items():
        if rule.kind == "socket":
            size = {i: socket_size(secs[i].deep, N_abs[i], rule, sf) for i, _ in rays}
            R = {i: secs[i].deep / 2 + size[i][1] for i, _ in rays}
            R_c = max(R.values())
            sb = setbacks(rays, pairs, secs, {i: size[i][1] for i, _ in rays})
            m[node] += rule.rho_node * 4.0 / 3.0 * math.pi * R_c**3
            for i, _ in rays:
                r = secs[i].deep / 2
                s_end = max(math.sqrt(max(R_c * R_c - r * r, 0.0)), sb[i])
                ends.append({"node": node, "member": i, "end": 0 if truss.members[i, 0] == node else 1,
                             "trim": s_end, "l_req": size[i][0], "wall": size[i][1], "R": R[i], "r": r,
                             "R_core": R_c, "setback": sb[i]})
        elif rule.kind == "gusset":
            sb = setbacks(rays, pairs, secs, {i: t_cheek for i, _ in rays}, obtuse=True)
            for i, _ in rays:
                ends.append({"node": node, "member": i, "end": 0 if truss.members[i, 0] == node else 1,
                             "trim": sb[i], "l_req": gusset_overlap(secs[i].deep, N_abs[i], rule, sf),
                             "w": secs[i].deep, "setback": sb[i]})
    by_member: dict[int, list[dict]] = {}
    for e in ends:
        info["trim"][e["member"], e["end"]] = e["trim"]
        by_member.setdefault(e["member"], []).append(e)
    for i, es in by_member.items():
        free = L[i] - sum(e["trim"] for e in es)
        l_sum = sum(e["l_req"] for e in es)
        k = 1.0 if l_sum <= free else max(free, 0.0) / l_sum
        for e in es:
            e["l"] = e["l_req"] * k
    detail = []
    for e in ends:
        n, i = e["node"], e["member"]
        if rule.kind == "socket":
            vol = socket_plug(e["R"], e["R_core"], e["trim"]) + math.pi * (e["R"] ** 2 - e["r"] ** 2) * e["l"]
            detail.append({"node": n, "member": i, "end": e["end"], "l_e": e["l"], "l_e_req": e["l_req"],
                           "wall": e["wall"], "R_core": e["R_core"], "s_end": e["trim"], "setback": e["setback"]})
        else:
            vol = 2.0 * t_cheek * (e["trim"] + e["l"]) * (e["w"] + 2.0 * t_cheek)
            detail.append({"node": n, "member": i, "end": e["end"], "l_ov": e["l"], "l_ov_req": e["l_req"],
                           "setback": e["setback"]})
        m[n] += rule.rho_node * vol
    info["detail"] = detail
    return m, info


# ---------------------------------------------------------------------------
# sizing
# ---------------------------------------------------------------------------
@dataclass
class Option:
    """A way to build the truss: material, section catalogue (sorted by mass per length), joint rule."""
    name: str
    material: Material
    sections: list[Section]
    joint: JointRule
    t_cheek: float = 0.0
    notes: str = ""


@dataclass
class LoadCase:
    name: str
    loads: np.ndarray            # (N, 3) nodal forces [N]


@dataclass
class Design:
    option: str
    truss: Truss
    sec_idx: np.ndarray
    sections: list[Section]
    forces: dict[str, np.ndarray]     # per load case, member axial force [N]
    N_t: np.ndarray
    N_c: np.ndarray
    sf_member: np.ndarray
    slenderness: np.ndarray
    m_members: float
    m_nodes: float
    node_mass: np.ndarray
    delta_tip: float
    freqs: np.ndarray
    ok: bool
    fail: list[str] = field(default_factory=list)
    joints: dict = field(default_factory=dict)
    reactions: dict = field(default_factory=dict)

    @property
    def mass(self) -> float:
        return self.m_members + self.m_nodes


def _pick(sec_list: list[Section], mat: Material, L: float, Nt: float, Nc: float, sf: float, K_eff: float,
          lam_c: float, lam_t: float, start: int = 0) -> int | None:
    for j in range(start, len(sec_list)):
        cap_t, cap_c, lam = member_capacity(sec_list[j], mat, L, K_eff)
        if Nt > 0 and (cap_t < sf * Nt or lam > lam_t):
            continue
        if Nc > 0 and (cap_c < sf * Nc or lam > lam_c):
            continue
        if Nt <= 0 and Nc <= 0 and lam > lam_t:
            continue
        return j
    return None


def size(truss: Truss, opt: Option, cases: list[LoadCase], defl_case: str, tip_nodes: tuple[int, ...],
         m_tip: float, delta_max: float, f_min: float, band: tuple[float, float] | None, sf: float,
         K_eff: float = 1.0, lam_c: float = 200.0, lam_t: float = 300.0, max_steps: int = 400) -> Design:
    """Fully stressed sizing for strength, then stiffness-driven upsizing for R8 / R9.

    Strength: the truss is statically determinate, so member forces do not depend on the sections.  Each
    member gets the lightest section that carries its worst tension and compression with factor sf and
    stays within the slenderness limits.

    Deflection (R8): delta = sum_i N_i n_i L_i / (E A_i) (unit-load method; n = member forces from a unit
    load at the tip, also independent of the sections).  Growing member i from A to A' lowers delta by
    exactly N_i n_i L_i / E (1/A - 1/A'); the member with the largest drop per added gram is grown.

    Local modes: every member's own pinned-pinned bending mode is raised to the global limit first.

    Frequency (R9 and the blade-pass band): first-order Rayleigh sensitivity with mass-normalised modes,
    d(w^2) = dK_i - w^2 dM_i, where dK_i is the member's modal strain energy times (A'/A - 1) and dM_i the
    added mass at its end nodes; the member with the largest d(w^2) per added gram is grown.
    """
    mat, secs_all = opt.material, opt.sections
    L = truss.lengths()
    nM = len(L)
    ones = np.ones(nM)
    forces = {c.name: solve_static(truss.nodes, truss.members, ones, truss.fixed, c.loads)[1] for c in cases}
    F = np.array(list(forces.values()))
    N_t = np.clip(F.max(axis=0), 0.0, None)
    N_c = np.clip(-F.min(axis=0), 0.0, None)
    N_j = np.maximum(N_t, N_c)
    fail: list[str] = []
    # admissible sections per member, lightest first: strength, slenderness and local mode (members are
    # only ever moved along this list, so growing one for stiffness never breaks its strength check)
    f_local_min = max(f_min, band[1] if band is not None else 0.0)
    adm: list[list[int]] = []
    for i in range(nM):
        ok_j = [j for j in range(len(secs_all))
                if _pick(secs_all[j:j + 1], mat, L[i], N_t[i], N_c[i], sf, K_eff, lam_c, lam_t) is not None
                and member_frequency(secs_all[j], mat, L[i]) >= f_local_min]
        if not ok_j:
            fail.append(f"member {i} ({truss.group[i]}): no section carries {max(N_t[i], N_c[i]):.1f} N "
                        f"with a local mode above {f_local_min:.0f} Hz")
            ok_j = [len(secs_all) - 1]
        # keep strictly growing areas: a step that adds no area adds no stiffness
        mono = [ok_j[0]]
        for j in ok_j[1:]:
            if secs_all[j].A > secs_all[mono[-1]].A * (1.0 + 1e-9):
                mono.append(j)
        adm.append(mono)
    pos = np.zeros(nM, dtype=int)            # position in adm[i]
    idx = np.array([adm[i][0] for i in range(nM)], dtype=int)
    N_defl = forces[defl_case]
    unit = np.zeros_like(truss.nodes)
    for t in tip_nodes:
        unit[t, 2] = 1.0 / len(tip_nodes)  # virtual load conjugate to the mean tip deflection
    n_unit = solve_static(truss.nodes, truss.members, ones, truss.fixed, unit)[1]
    d = truss.nodes[truss.members[:, 1]] - truss.nodes[truss.members[:, 0]]
    e = d / L[:, None]

    def evaluate(ix):
        secs = [secs_all[j] for j in ix]
        A = np.array([s.A for s in secs])
        EA = mat.E * A
        delta = float(np.sum(N_defl * n_unit * L / EA))
        m_node, jinfo = joint_mass(truss, secs, N_j, opt.joint, sf, opt.t_cheek)
        m_mem = mat.rho * A * np.clip(L - jinfo["trim"].sum(axis=1), 0.0, None)   # between its joints
        mn = m_node.copy()
        np.add.at(mn, truss.members[:, 0], m_mem / 2.0)
        np.add.at(mn, truss.members[:, 1], m_mem / 2.0)
        for t in tip_nodes:
            mn[t] += m_tip / len(tip_nodes)
        fr, ph = modal(truss.nodes, truss.members, EA, truss.fixed, mn, n_modes=6)
        return secs, A, EA, delta, m_mem, m_node, fr, ph

    steps = 0
    while True:
        secs, A, EA, delta, m_mem, m_node, fr, ph = evaluate(idx)
        f1 = float(fr[0])
        in_band = band is not None and band[0] <= f1 <= band[1]
        need_f = max(f_min, band[1]) if in_band else f_min
        ok_d = abs(delta) <= delta_max
        ok_f = f1 >= need_f
        if (ok_d and ok_f) or steps >= max_steps:
            break
        cand = np.array([i for i in range(nM) if pos[i] + 1 < len(adm[i])], dtype=int)
        if len(cand) == 0:
            break
        A_next = np.array([secs_all[adm[i][pos[i] + 1]].A for i in cand])
        dm = mat.rho * (A_next - A[cand]) * L[cand]
        if not ok_d:
            gain = np.sign(delta) * N_defl[cand] * n_unit[cand] * L[cand] / mat.E * (1.0 / A[cand] - 1.0 / A_next)
        else:
            phi = ph[:, :, 0]
            w2 = (2.0 * math.pi * f1) ** 2
            stretch = np.einsum("ij,ij->i", e, phi[truss.members[:, 1]] - phi[truss.members[:, 0]])
            dK = (EA / L * stretch**2)[cand] * (A_next / A[cand] - 1.0)
            ends = truss.members[cand]
            dM = w2 * dm / 2.0 * (np.sum(phi[ends[:, 0]] ** 2, axis=1) + np.sum(phi[ends[:, 1]] ** 2, axis=1))
            gain = dK - dM
        score = gain / np.maximum(dm, 1e-12)
        k = int(np.argmax(score))
        if score[k] <= 0.0:
            break
        i = int(cand[k])
        pos[i] += 1
        idx[i] = adm[i][pos[i]]
        steps += 1

    sf_m = np.zeros(nM)
    lam = np.zeros(nM)
    for i in range(nM):
        cap_t, cap_c, lam[i] = member_capacity(secs[i], mat, L[i], K_eff)
        s_t = cap_t / N_t[i] if N_t[i] > 0 else math.inf
        s_c = cap_c / N_c[i] if N_c[i] > 0 else math.inf
        sf_m[i] = min(s_t, s_c)
    if abs(delta) > delta_max:
        fail.append(f"tip deflection {abs(delta) * 1e3:.2f} mm > {delta_max * 1e3:.2f} mm")
    if f1 < need_f:
        fail.append(f"first mode {f1:.0f} Hz < {need_f:.0f} Hz")
    _, info = joint_mass(truss, secs, N_j, opt.joint, sf, opt.t_cheek)
    free = L - info["trim"].sum(axis=1)
    for i in np.flatnonzero(free <= 0.0):
        fail.append(f"member {i} ({truss.group[i]}): its two joints take up its whole length "
                    f"({L[i] * 1e3:.1f} mm, ends at {info['trim'][i, 0] * 1e3:.1f} + {info['trim'][i, 1] * 1e3:.1f} mm)")
    reac = {c.name: solve_static(truss.nodes, truss.members, EA, truss.fixed, c.loads)[2][truss.fixed]
            for c in cases}
    return Design(opt.name, truss, idx.copy(), secs, forces, N_t, N_c, sf_m, lam, float(m_mem.sum()),
                  float(m_node.sum()), m_node, abs(delta), fr, not fail, fail, info, reac)


def to_record(d: Design, opt: Option) -> dict:
    """JSON-serialisable description of a sized truss (arm frame, SI units)."""
    T = d.truss
    return {
        "option": opt.name, "material": opt.material.name, "joint": opt.joint.kind, "n_bays": T.n_bays,
        "L": float(T.stations[-1]), "h_root": float(T.h[0]), "h_tip": float(T.h[-1]), "b_root": float(T.b[0]),
        "b_tip": float(T.b[-1]), "stations": T.stations.tolist(), "nodes": T.nodes.tolist(),
        "members": T.members.tolist(), "group": list(T.group),
        "sections": [{"kind": s.kind, "deep": s.deep, "thin": s.thin, "A": s.A, "I_min": s.I_min, "label": s.label}
                     for s in d.sections],
        "N_t": d.N_t.tolist(), "N_c": d.N_c.tolist(), "sf_member": [min(x, 1e3) for x in d.sf_member.tolist()],
        "slenderness": d.slenderness.tolist(), "node_mass": d.node_mass.tolist(), "m_members": d.m_members,
        "m_nodes": d.m_nodes, "mass": d.mass, "t_cheek": opt.t_cheek, "joint_detail": d.joints.get("detail", []),
        "rho_member": opt.material.rho, "rho_node": opt.joint.rho_node, "E": opt.material.E,
        "freqs": d.freqs.tolist(), "delta_tip": d.delta_tip,
        "forces": {k: v.tolist() for k, v in d.forces.items()},
    }


# ---------------------------------------------------------------------------
# load cases
# ---------------------------------------------------------------------------
def thrust_loads(truss: Truss, F: float, Q: float, sign_q: float = 1.0) -> np.ndarray:
    """k_dyn T_max upward shared by the two tip top nodes, plus the motor torque Q as a horizontal couple
    (+-Q/b_tip along x at y = +-b_tip/2)."""
    P = np.zeros_like(truss.nodes)
    tp, tm, _ = truss.tip
    P[tp, 2] += F / 2.0
    P[tm, 2] += F / 2.0
    fx = sign_q * Q / truss.b[-1]
    P[tp, 0] += fx
    P[tm, 0] -= fx
    return P


def leg_loads(truss: Truss, k: int, F: float, angle_rad: float, h_leg: float, direction: str,
              sign: float = 1.0) -> np.ndarray:
    """Landing reaction F at a leg below bottom-chord node k (k >= 1), inclined by angle from vertical and
    acting at the leg tip h_leg below the node.  The force is moved to the node with its transfer moment
    M = r x F, r = (0, 0, -h_leg), so M = (h_leg F_y, -h_leg F_x, 0); the moment goes into the truss as a
    statically equivalent couple of vertical node forces:

    direction = "radial":     lateral component sign * (-x) (friction toward the hub for sign = +1);
                              M_y through the bottom-chord nodes k and its neighbour k2: f = M_y / (x_k2 - x_k).
    direction = "tangential": lateral component sign * (+y); M_x through the top nodes of station k:
                              g = M_x / b_k at T+ and -g at T-.
    """
    if not 1 <= k <= truss.n_bays:
        raise ValueError("the leg must sit on a free bottom-chord node (1 <= k <= n_bays)")
    P = np.zeros_like(truss.nodes)
    nb = truss.node(k, BOT)
    Fv, Fh = F * math.cos(angle_rad), sign * F * math.sin(angle_rad)
    Fvec = np.array([-Fh, 0.0, Fv]) if direction == "radial" else np.array([0.0, Fh, Fv])
    if direction not in ("radial", "tangential"):
        raise ValueError(direction)
    P[nb] += Fvec
    Mx, My = h_leg * Fvec[1], -h_leg * Fvec[0]
    if direction == "radial":
        # neighbour on the chord; a free node when there is one, so the couple loads the truss members
        k2 = k - 1 if k >= 2 or k == truss.n_bays else k + 1
        f = My / (truss.stations[k2] - truss.stations[k])
        P[nb, 2] += f
        P[truss.node(k2, BOT), 2] -= f
    else:
        g = Mx / truss.b[k]
        P[truss.node(k, TOP_P), 2] += g
        P[truss.node(k, TOP_M), 2] -= g
    return P


def unit_stiffness_at(truss: Truss, EA: np.ndarray, node: int, axis: int = 2) -> float:
    """Stiffness [N/m] of the truss at a node along an axis (unit load, k = 1 / u)."""
    P = np.zeros_like(truss.nodes)
    P[node, axis] = 1.0
    U, _, _ = solve_static(truss.nodes, truss.members, EA, truss.fixed, P)
    return 1.0 / abs(U[node, axis])
