"""Blade arm (PLAN §7, blade frame): a tapered, thin-walled cantilever of NACA 00xx section.

Each arm is a closed streamlined shell, chord vertical (leading edge up, into the rotor stream), built like a
box girder of a bridge: the two flanks carry the bending of the thrust as a deep web, the closed cell carries
the twist (Bredt), and the depth tapers towards the motor where the moment is small.

Arm frame: x along the arm from the root clamp (x = 0, the outer edge of the hub plates) to the motor axis
(x = L), y horizontal, z up.  The leading edge is straight at z = 0, so the blade tapers from below:

    c(x) = c_root (1 - (1 - taper) x / L),      thickness tc c(x),      wall t (constant).

Section, local u down the chord from the leading edge, v across it:
    outer contour   NACA 00xx with the closed trailing edge (last coefficient -0.1036)
    cavity          the outer polygon eroded by the wall t: the intersection of its edges' half-planes moved
                    inward by t (exact for a convex polygon, which the symmetric NACA outline is); near the
                    trailing edge, where the two skins meet, the section is solid.
Properties of the outer polygon minus the cavity, exact polygon integrals (Green's theorem):
    A,  u_c (centroid),  I_yy = int (u - u_c)^2 dA  (vertical loads),  I_zz = int v^2 dA  (horizontal loads).
Torsion, closed thin cell (Bredt):  J = 4 A_m^2 t / P_m,  tau = T / (2 A_m t),  with the midline area and
perimeter taken as the means of the outer and cavity contours.  A solid section (wall thicker than the cell)
uses the ellipse analogy J = 4 I_yy I_zz / (I_yy + I_zz).

Stresses (Navier; y and z are principal axes by symmetry), (N, M_x, M_y, M_z) the force and moment of the loads
outboard of the station about its centroid:
    sigma = N / A + M_y zeta / I_yy - M_z y / I_zz,     zeta = z - z_c,     tau = M_x / (2 A_m t)
    strength   SF = 1 / sqrt((sigma / sigma_allow)^2 + (tau / tau_allow)^2) at every point of the outer contour
               (sigma_allow = sigma_t in tension, sigma_c in compression)
    buckling   the longest compressed arc b of the contour as a long plate, all edges simply supported
               (k = 4; the curvature and the stress gradient both raise the real value, so this is conservative):
               sigma_cr = k pi^2 E / (12 (1 - nu^2)) (t / b)^2.

Stiffness, Euler-Bernoulli beam elements (cubic Hermite), each with the section at its mid-length:
    vertical plane     EI_yy: tip deflection (R8) and bending modes with the shell mass and the tip mass;
    horizontal plane   EI_zz bending coupled with GJ torsion: the motor and propeller sit above the section,
                       so a sideways sway of the tip and a twist of the arm move their mass the same way.
All functions are pure; tests/test_blade.py pins them with hand calculations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

NACA_A = (0.2969, -0.1260, -0.3516, 0.2843, -0.1036)   # NACA 4-digit thickness, closed trailing edge
N_HALF = 61                                             # points on each surface, cosine spacing


# ---------------------------------------------------------------------------
# outline and polygon integrals
# ---------------------------------------------------------------------------
def naca_half_thickness(xi: np.ndarray, tc: float) -> np.ndarray:
    """Half thickness of a unit-chord NACA 00xx with a closed trailing edge at chord stations xi."""
    xi = np.asarray(xi, float)
    a0, a1, a2, a3, a4 = NACA_A
    eta = 5.0 * tc * (a0 * np.sqrt(xi) + a1 * xi + a2 * xi**2 + a3 * xi**3 + a4 * xi**4)
    return np.maximum(eta, 0.0)


def naca_upper(tc: float, n: int = N_HALF) -> np.ndarray:
    """Upper surface of a unit-chord NACA 00xx (closed trailing edge), (u, v) from (0, 0) to (1, 0)."""
    xi = (1.0 - np.cos(np.linspace(0.0, math.pi, n))) / 2.0
    eta = naca_half_thickness(xi, tc)
    eta[0] = eta[-1] = 0.0
    return np.column_stack([xi, eta])


def outline(c: float, tc: float, n: int = N_HALF) -> np.ndarray:
    """Closed outer contour of chord c, counter-clockwise in (u, v): the lower surface from the leading edge to
    the trailing edge, then the upper one back (the first point is not repeated)."""
    up = naca_upper(tc, n) * c
    low = up[1:-1] * np.array([1.0, -1.0])
    return np.vstack([up[:1], low, up[-1:], up[-2:0:-1]])


def polygon_props(P: np.ndarray) -> dict:
    """Area integrals of a simple polygon (counter-clockwise, Green's theorem):
    A, S_u = int u dA, S_v = int v dA, I_uu = int u^2 dA, I_vv = int v^2 dA, and the perimeter."""
    u, v = P[:, 0], P[:, 1]
    u1, v1 = np.roll(u, -1), np.roll(v, -1)
    cr = u * v1 - u1 * v
    return {"A": cr.sum() / 2.0, "S_u": ((u + u1) * cr).sum() / 6.0, "S_v": ((v + v1) * cr).sum() / 6.0,
            "I_uu": ((u * u + u * u1 + u1 * u1) * cr).sum() / 12.0,
            "I_vv": ((v * v + v * v1 + v1 * v1) * cr).sum() / 12.0,
            "perimeter": float(np.hypot(u1 - u, v1 - v).sum())}


def _clip(P: np.ndarray, nrm: np.ndarray, d: float) -> np.ndarray:
    """Sutherland-Hodgman: the part of polygon P with nrm . p <= d."""
    s = P @ nrm - d
    inside = s <= 0.0
    if inside.all():
        return P
    if not inside.any():
        return P[:0]
    out = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if inside[i]:
            out.append(P[i])
        if inside[i] != inside[j]:
            out.append(P[i] + s[i] / (s[i] - s[j]) * (P[j] - P[i]))
    return np.asarray(out)


def erode(P: np.ndarray, t: float) -> np.ndarray:
    """Convex polygon P (counter-clockwise) shrunk by t: the intersection of its edges' half-planes moved
    inward by t.  Empty when nothing is left."""
    Q = P
    for i in range(len(P)):
        e = P[(i + 1) % len(P)] - P[i]
        L = math.hypot(*e)
        if L < 1e-15:
            continue
        nrm = np.array([e[1], -e[0]]) / L          # outward normal of a counter-clockwise polygon
        Q = _clip(Q, nrm, float(nrm @ P[i]) - t)
        if len(Q) < 3:
            return P[:0]
    return Q


# ---------------------------------------------------------------------------
# section
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Section:
    c: float          # chord (vertical) [m]
    tc: float         # thickness / chord
    t: float          # wall [m]
    A: float          # material area [m^2]
    u_c: float        # centroid below the leading edge [m]
    I_yy: float       # vertical bending [m^4]
    I_zz: float       # horizontal bending [m^4]
    A_m: float        # midline enclosed area [m^2] (0: solid)
    P_m: float        # midline perimeter [m]
    J: float          # torsion constant [m^4]
    A_out: float      # outer area (whole section) [m^2]
    P_out: float      # outer perimeter [m]

    @property
    def solid(self) -> bool:
        return self.A_m <= 0.0

    def tau(self, T: float) -> float:
        """Torsion shear: Bredt in a closed cell, else T (half thickness) / J."""
        if not self.solid:
            return abs(T) / (2.0 * self.A_m * self.t)
        return abs(T) * 0.5 * self.tc * self.c / self.J


def section(c: float, tc: float, t: float, n: int = N_HALF) -> Section:
    """Section of a NACA 00xx shell of chord c and wall t (exact polygons; see the module text)."""
    return hollow_section(outline(c, tc, n), t, c, tc)


def hollow_section(Po: np.ndarray, t: float, c: float = 0.0, tc: float = 0.0) -> Section:
    """Section of a convex outer polygon Po (counter-clockwise, v symmetric) with wall t: outer minus the
    eroded cavity; Bredt torsion on the mean contour, or the ellipse analogy when the cavity closes."""
    o = polygon_props(Po)
    Pc = erode(Po, t)
    k = polygon_props(Pc) if len(Pc) >= 3 else {"A": 0.0, "S_u": 0.0, "S_v": 0.0, "I_uu": 0.0, "I_vv": 0.0,
                                                 "perimeter": 0.0}
    A = o["A"] - k["A"]
    u_c = (o["S_u"] - k["S_u"]) / A
    I_yy = (o["I_uu"] - k["I_uu"]) - A * u_c * u_c
    I_zz = o["I_vv"] - k["I_vv"]
    if k["A"] > 0.0:
        A_m = 0.5 * (o["A"] + k["A"])
        P_m = 0.5 * (o["perimeter"] + k["perimeter"])
        J = 4.0 * A_m * A_m * t / P_m
    else:
        A_m, P_m = 0.0, o["perimeter"]
        J = 4.0 * I_yy * I_zz / (I_yy + I_zz)
    return Section(c, tc, t, A, u_c, I_yy, I_zz, A_m, P_m, J, o["A"], o["perimeter"])


TAU_GRID = np.geomspace(1e-3, 0.25, 90)     # wall / chord of the unit-section table


@lru_cache(maxsize=64)
def unit_table(tc: float) -> dict:
    """Section properties of a unit chord against tau = t / c (exact polygons), for fast scaling:
    a section of chord c and wall t has A = c^2 a(tau), u_c = c u(tau), I = c^4 i(tau), A_m = c^2 am(tau),
    P_m = c pm(tau) (every length scales with c at a fixed t / c)."""
    rows = [section(1.0, tc, float(tau)) for tau in TAU_GRID]
    return {k: np.array([getattr(s, k) for s in rows]) for k in ("A", "u_c", "I_yy", "I_zz", "A_m", "P_m", "J")} | {
        "A_out": rows[0].A_out, "P_out": rows[0].P_out}


def section_fast(c: float, tc: float, t: float) -> Section:
    """section() from the unit table (log-linear interpolation in t / c; within 0.5 % of the exact polygons,
    tests/test_blade.py)."""
    tab = unit_table(round(tc, 6))
    tau = t / c
    if not (TAU_GRID[0] <= tau <= TAU_GRID[-1]):
        return section(c, tc, t)
    x = np.log(tau)
    xs = np.log(TAU_GRID)

    def f(k):
        return float(np.interp(x, xs, tab[k]))

    solid = np.flatnonzero(tab["A_m"] <= 0.0)
    if solid.size and x >= xs[max(int(solid[0]) - 1, 0)]:
        return section(c, tc, t)          # at or next to the walls that close the cell: no interpolation
    A_m = f("A_m") * c * c
    P_m = f("P_m") * c
    return Section(c, tc, t, f("A") * c * c, f("u_c") * c, f("I_yy") * c**4, f("I_zz") * c**4, A_m, P_m,
                   4.0 * A_m * A_m * t / P_m, tab["A_out"] * c * c, tab["P_out"] * c)


# ---------------------------------------------------------------------------
# blade geometry
# ---------------------------------------------------------------------------
def chord(x: np.ndarray | float, L: float, c_root: float, taper: float):
    """c(x) = c_root (1 - (1 - taper) x / L)."""
    return c_root * (1.0 - (1.0 - taper) * np.asarray(x, float) / L)


@dataclass
class Load:
    """A force F [N] at the point p (arm frame) and a couple C [N m]."""
    p: np.ndarray
    F: np.ndarray
    C: np.ndarray


def internal(x: float, z_c: float, loads: list[Load]) -> np.ndarray:
    """(N, M_x, M_y, M_z) at station x: the loads outboard of x, moments about the centroid (x, 0, z_c)."""
    r = np.array([x, 0.0, z_c])
    N, M = 0.0, np.zeros(3)
    for ld in loads:
        if ld.p[0] > x + 1e-12:
            N += float(ld.F[0])
            M += np.cross(ld.p - r, ld.F) + ld.C
    return np.array([N, *M])


def point_stress(sec: Section, nm: np.ndarray, y: np.ndarray, zeta: np.ndarray) -> np.ndarray:
    """Normal stress at points (y, zeta) of the section: N/A + M_y zeta / I_yy - M_z y / I_zz."""
    N, _, My, Mz = nm
    return N / sec.A + My * zeta / sec.I_yy - Mz * y / sec.I_zz


def compressed_arc(P: np.ndarray, sigma: np.ndarray) -> tuple[float, float]:
    """Longest contiguous run of the closed contour P with sigma < 0: its length [m] and its largest
    compression [Pa] (0, 0 when nothing is compressed)."""
    neg = sigma < 0.0
    if not neg.any():
        return 0.0, 0.0
    seg = np.hypot(*(np.roll(P, -1, axis=0) - P).T)     # edge i: point i to point i + 1
    if neg.all():
        return float(seg.sum()), float(-sigma.min())
    n = len(P)
    idx = (np.arange(n) + int(np.flatnonzero(~neg)[0])) % n     # start on a tensile point
    s, g, ng = sigma[idx], seg[idx], neg[idx]
    best = (0.0, 0.0)
    i = 1
    while i < n:
        if not ng[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ng[j + 1]:
            j += 1
        # run i..j between two tensile points: up to the zero crossings on the edges either side
        jn = (j + 1) % n
        length = (1.0 - s[i - 1] / (s[i - 1] - s[i])) * g[i - 1] + g[i:j].sum() + s[j] / (s[j] - s[jn]) * g[j]
        if length > best[0]:
            best = (float(length), float(-s[i:j + 1].min()))
        i = j + 1
    return best


def plate_buckling_stress(E: float, nu: float, t: float, b: float, k: float = 4.0) -> float:
    """sigma_cr = k pi^2 E / (12 (1 - nu^2)) (t / b)^2 (long plate, simply supported edges)."""
    return k * math.pi**2 * E / (12.0 * (1.0 - nu * nu)) * (t / b) ** 2


def strength_sf(sigma: np.ndarray, tau: float, sigma_t: float, sigma_c: float, tau_allow: float) -> float:
    """Smallest SF = 1 / sqrt((sigma / sigma_allow)^2 + (tau / tau_allow)^2) over the points."""
    sa = np.where(sigma >= 0.0, sigma_t, sigma_c)
    r = np.sqrt((sigma / sa) ** 2 + (tau / tau_allow) ** 2)
    return float(1.0 / max(float(r.max()), 1e-30))


# ---------------------------------------------------------------------------
# beam elements
# ---------------------------------------------------------------------------
def _bend_k(EI: float, h: float) -> np.ndarray:
    return EI / h**3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                                 [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])


def _bend_m(mu: float, h: float) -> np.ndarray:
    return mu * h / 420.0 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                                      [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])


def bending_matrices(x: np.ndarray, EI: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stiffness and consistent mass of a beam on nodes x (DOF per node: w, slope), EI and mu per element;
    the root node (x[0]) clamped: returned without its two DOFs."""
    n = len(x)
    K = np.zeros((2 * n, 2 * n))
    M = np.zeros((2 * n, 2 * n))
    for e in range(n - 1):
        h = x[e + 1] - x[e]
        s = slice(2 * e, 2 * e + 4)
        K[s, s] += _bend_k(EI[e], h)
        M[s, s] += _bend_m(mu[e], h)
    return K[2:, 2:], M[2:, 2:]


def tip_deflection(x: np.ndarray, EI: np.ndarray, F: float, node: int = -1) -> float:
    """Deflection of node `node` of the clamped beam under a force F at that node (the tip by default; exact
    for EI constant per element)."""
    K, _ = bending_matrices(x, EI, np.zeros(len(x) - 1))
    j = (node % len(x)) - 1                      # DOF block of the node once the root is removed
    f = np.zeros(len(K))
    f[2 * j] = F
    return float(np.linalg.solve(K, f)[2 * j])


def _eig(K: np.ndarray, M: np.ndarray, k: int) -> np.ndarray:
    from scipy.linalg import eigh

    w2 = eigh(K, M, eigvals_only=True, subset_by_index=[0, min(k, len(K)) - 1])
    return np.sqrt(np.maximum(w2, 0.0)) / (2.0 * math.pi)


def vertical_modes(x: np.ndarray, EI: np.ndarray, mu: np.ndarray, m_tip: float, I_tip: float,
                   k: int = 3) -> np.ndarray:
    """Bending modes [Hz] in the vertical plane: the beam and a tip mass m_tip with rotary inertia I_tip
    (about the horizontal axis normal to the arm)."""
    K, M = bending_matrices(x, EI, mu)
    M[-2, -2] += m_tip
    M[-1, -1] += I_tip
    return _eig(K, M, k)


def lateral_torsion_modes(x: np.ndarray, EI: np.ndarray, GJ: np.ndarray, mu: np.ndarray, mu_p: np.ndarray,
                          m_tip: float, e_tip: float, I_x: float, I_z: float, k: int = 3) -> np.ndarray:
    """Coupled sideways bending and twist [Hz].  DOFs per node (v, dv/dx, phi); per element EI (horizontal
    bending), GJ, mass per length mu and polar mass per length mu_p (linear twist shape: h/6 [2 1; 1 2]).
    Tip mass m_tip with its centre e_tip above the section centroid (a twist phi moves it sideways by
    -e_tip phi), rotary inertias I_x (about the arm axis, through its own centre) and I_z (about the vertical)."""
    n = len(x)
    K = np.zeros((3 * n, 3 * n))
    M = np.zeros((3 * n, 3 * n))
    for e in range(n - 1):
        h = x[e + 1] - x[e]
        b = [3 * e, 3 * e + 1, 3 * e + 3, 3 * e + 4]
        t = [3 * e + 2, 3 * e + 5]
        K[np.ix_(b, b)] += _bend_k(EI[e], h)
        M[np.ix_(b, b)] += _bend_m(mu[e], h)
        K[np.ix_(t, t)] += GJ[e] / h * np.array([[1.0, -1.0], [-1.0, 1.0]])
        M[np.ix_(t, t)] += mu_p[e] * h / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
    v, s, p = 3 * (n - 1), 3 * (n - 1) + 1, 3 * (n - 1) + 2
    # kinetic energy of the tip body: 1/2 m (v - e phi)^2 + 1/2 I_x phi^2 + 1/2 I_z (dv/dx)^2
    M[v, v] += m_tip
    M[v, p] -= m_tip * e_tip
    M[p, v] -= m_tip * e_tip
    M[p, p] += m_tip * e_tip**2 + I_x
    M[s, s] += I_z
    return _eig(K[3:, 3:], M[3:, 3:], k)


def torsion_spring(x: np.ndarray, GJ: np.ndarray) -> float:
    """Tip twist stiffness of the clamped arm: k_t = 1 / sum(h / GJ)."""
    return 1.0 / float(np.sum(np.diff(x) / GJ))


# ---------------------------------------------------------------------------
# tip body and joints
# ---------------------------------------------------------------------------
def tip_body(parts: list[tuple[float, float, float, float]]) -> dict:
    """Bodies on the motor axis, each (mass, height z, own inertia about a horizontal axis through its centre,
    own inertia about the vertical axis).  Returns the mass, the height of its centre and the inertias about
    that centre: I_h = sum (I_h,i + m_i (z_i - z)^2) about a horizontal axis, I_v = sum I_v,i."""
    m = sum(p[0] for p in parts)
    z = sum(p[0] * p[1] for p in parts) / m
    return {"m": m, "z": z, "I_h": sum(p[2] + p[0] * (p[1] - z) ** 2 for p in parts), "I_v": sum(p[3] for p in parts)}


def socket_length(d_bolt: float, edge: float, pitch: float, M: float, c_root: float, P_out: float,
                  tau_adh: float, sf: float) -> tuple[float, str]:
    """Root socket length along the arm: two bolts in a row through each tab, edge distances at both ends,
    L_bolts = (2 edge + pitch) d; and the bond of the blade in the sleeve, each half of the perimeter carrying the
    flange force of the root moment over a lever of half the chord (conservative: the real lever is longer),
    F = 2 M / c_root,  L_bond = sf F / (tau_adh P_out / 2).  The longer one governs."""
    L_bolts = (2.0 * edge + pitch) * d_bolt
    L_bond = sf * (2.0 * M / c_root) / (tau_adh * P_out / 2.0)
    return (L_bolts, "bolt row") if L_bolts >= L_bond else (L_bond, "bond")


def socket_bolt_load(M: float, h_box: float, V: float, n_per_flange: int = 2) -> float:
    """Largest socket-bolt load: the flange force M / h_box shared by the bolts of one flange (shear in the
    plate plane) and the arm shear V shared by all of them, R = sqrt((M / (h n))^2 + (V / (2 n))^2)."""
    return math.hypot(M / (h_box * n_per_flange), V / (2.0 * n_per_flange))
