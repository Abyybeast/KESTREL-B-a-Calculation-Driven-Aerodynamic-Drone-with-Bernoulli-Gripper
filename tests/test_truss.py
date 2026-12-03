"""Truss arm library (kestrel.m4_structure.truss): every equation against a hand calculation."""

import math

import numpy as np
import pytest

from kestrel.m4_structure import truss as tr

# Tripod used by several tests: apex at (0, 0, 1), feet on the unit circle at z = 0, 120 deg apart.
# Each bar: L = sqrt(2), cos(theta) = 1/sqrt(2) to the vertical.
TRIPOD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-0.5, math.sqrt(3) / 2, 0.0], [-0.5, -math.sqrt(3) / 2, 0.0]])
TRIPOD_M = np.array([[0, 1], [0, 2], [0, 3]])
TRIPOD_FIX = np.array([1, 2, 3])


def test_tripod_forces_and_deflection():
    P = np.zeros((4, 3))
    P[0, 2] = -30.0
    U, N, R = tr.solve_static(TRIPOD, TRIPOD_M, np.full(3, 1e6), TRIPOD_FIX, P)
    # 3 N cos(theta) = P  ->  N = 30 / (3 / sqrt 2) = 14.142 N, compression
    assert N == pytest.approx([-14.1421] * 3, rel=1e-4)
    # delta = P L / (3 EA cos^2 theta) = 30 * 1.41421 / (3e6 * 0.5) = 2.8284e-5 m, downward
    assert U[0, 2] == pytest.approx(-2.8284e-5, rel=1e-4)
    assert U[0, :2] == pytest.approx([0.0, 0.0], abs=1e-15)
    # reactions balance the load: sum R_z = +30 N
    assert R[TRIPOD_FIX, 2].sum() == pytest.approx(30.0)


def test_tripod_modal():
    m = np.array([1.0, 0.0, 0.0, 0.0])
    f, phi = tr.modal(TRIPOD, TRIPOD_M, np.full(3, 1e6), TRIPOD_FIX, m, n_modes=3)
    # k_x = k_y = 3 EA sin^2 / (2 L) = 5.3033e5 N/m -> f = sqrt(k/m) / 2 pi = 115.90 Hz (twice)
    # k_z = 3 EA cos^2 / L = 1.06066e6 N/m -> 163.91 Hz
    assert f == pytest.approx([115.903, 115.903, 163.911], rel=1e-4)
    assert phi.shape == (4, 3, 3)


def test_stiffness_assembly_matches_member_loop():
    T = tr.tri_chord(0.2, 4, 0.04, 0.02, 0.05, 0.025)
    EA = np.linspace(1e5, 3e5, len(T.members))
    K = tr.stiffness(T.nodes, T.members, EA)
    K2 = np.zeros_like(K)
    for (a, c), ea in zip(T.members, EA):
        d = T.nodes[c] - T.nodes[a]
        L = np.linalg.norm(d)
        k = ea / L * np.outer(d, d) / L**2
        for r, s, sg in ((a, a, 1), (c, c, 1), (a, c, -1), (c, a, -1)):
            K2[3 * r:3 * r + 3, 3 * s:3 * s + 3] += sg * k
    assert np.allclose(K, K2, rtol=1e-12, atol=1e-6)  # round-off only (K ~ 1e7 N/m)
    assert np.allclose(K, K.T)


def test_tri_chord_is_statically_determinate():
    for n in (1, 3, 6):
        T = tr.tri_chord(0.18, n, 0.05, 0.02, 0.06, 0.025)
        # 9 members and 3 nodes per bay; Maxwell: m + r = 3 j with 9 reactions at the 3 root pins
        assert len(T.members) == 9 * n
        assert len(T.nodes) == 3 * (n + 1)
        assert len(T.members) + 9 == 3 * len(T.nodes)
        K = tr.stiffness(T.nodes, T.members, np.ones(len(T.members)))
        f = tr.free_dofs(len(T.nodes), T.fixed)
        assert np.linalg.matrix_rank(K[np.ix_(f, f)]) == len(f)   # stable (no mechanism)
    # tip geometry: top chords at +-b_tip/2, bottom chord h_tip below
    T = tr.tri_chord(0.18, 3, 0.05, 0.02, 0.06, 0.025)
    tp, tm, b = T.tip
    assert T.nodes[tp] == pytest.approx([0.18, 0.0125, 0.0])
    assert T.nodes[tm] == pytest.approx([0.18, -0.0125, 0.0])
    assert T.nodes[b] == pytest.approx([0.18, 0.0, -0.02])


def test_determinate_forces_do_not_depend_on_sections():
    T = tr.tri_chord(0.18, 4, 0.05, 0.02, 0.06, 0.025)
    P = tr.thrust_loads(T, 40.0, 0.5)
    _, N1, _ = tr.solve_static(T.nodes, T.members, np.ones(len(T.members)), T.fixed, P)
    rng = np.random.default_rng(1)
    _, N2, _ = tr.solve_static(T.nodes, T.members, rng.uniform(1e4, 1e6, len(T.members)), T.fixed, P)
    assert np.allclose(N1, N2, rtol=1e-8, atol=1e-9)


def test_cantilever_root_reactions():
    # Upward tip force F at x = L: moment about y at the root = -F L; only the bottom root node (z = -h)
    # can resist it with an x reaction:  -F L - h R_x,B = 0  ->  R_x,B = -F L / h  (bottom chord in tension)
    L, h, F = 0.2, 0.04, 50.0
    T = tr.tri_chord(L, 5, h, h, 0.03, 0.03)
    P = tr.thrust_loads(T, F, 0.0)
    _, N, R = tr.solve_static(T.nodes, T.members, np.ones(len(T.members)), T.fixed, P)
    assert R[tr.BOT, 0] == pytest.approx(-F * L / h)          # -250 N
    assert R[tr.TOP_P, 0] + R[tr.TOP_M, 0] == pytest.approx(F * L / h)
    assert R[T.fixed, 2].sum() == pytest.approx(-F)
    bottom = [i for i, g in enumerate(T.group) if g == "bottom_chord"]
    assert N[bottom[0]] > 0  # tension


def test_energy_balance_and_unit_load():
    # Clapeyron: external work = strain energy;  unit-load method gives the same tip deflection
    T = tr.tri_chord(0.2, 4, 0.05, 0.02, 0.06, 0.025)
    EA = np.linspace(2e5, 6e5, len(T.members))
    P = tr.thrust_loads(T, 30.0, 0.0)
    U, N, _ = tr.solve_static(T.nodes, T.members, EA, T.fixed, P)
    L = T.lengths()
    assert 0.5 * np.sum(P * U) == pytest.approx(np.sum(N**2 * L / (2 * EA)), rel=1e-9)
    tp, tm, _ = T.tip
    unit = np.zeros_like(P)
    unit[tp, 2] = unit[tm, 2] = 0.5
    _, n, _ = tr.solve_static(T.nodes, T.members, EA, T.fixed, unit)
    assert 0.5 * (U[tp, 2] + U[tm, 2]) == pytest.approx(np.sum(N * n * L / EA), rel=1e-9)


def test_sections():
    r = tr.rod(0.002)
    assert r.A == pytest.approx(3.14159e-6, rel=1e-5)        # pi d^2 / 4
    assert r.I_min == pytest.approx(7.85398e-13, rel=1e-5)   # pi d^4 / 64
    assert r.r_min == pytest.approx(0.0005)                  # d / 4
    s = tr.strip(0.001, 0.010)
    assert s.A == pytest.approx(1e-5)
    assert s.I_min == pytest.approx(8.3333e-13, rel=1e-4)    # w t^3 / 12
    assert s.r_min == pytest.approx(0.001 / math.sqrt(12))
    assert (s.deep, s.thin) == (0.010, 0.001)
    a = tr.airfoil(0.010, 0.25)
    # NACA 00xx area ~ 0.685 t c
    assert a.A == pytest.approx(0.685 * 0.0025 * 0.010, rel=0.01)


def test_column_curve():
    E, sc = 28e9, 240e6
    # lambda_c = pi sqrt(2 E / sigma_c) = pi sqrt(233.33) = 47.989
    assert tr.johnson_transition(E, sc) == pytest.approx(47.9886, rel=1e-5)
    # Euler: pi^2 28e9 / 100^2 = 27.635 MPa
    assert tr.column_stress(E, sc, 100.0) == pytest.approx(27.6349e6, rel=1e-5)
    # Johnson: 240e6 (1 - 240e6 * 900 / (4 pi^2 28e9)) = 193.10 MPa
    assert tr.column_stress(E, sc, 30.0) == pytest.approx(193.103e6, rel=1e-5)
    # the curves meet at sigma_c / 2
    lc = tr.johnson_transition(E, sc)
    assert tr.column_stress(E, sc, lc) == pytest.approx(sc / 2)
    assert tr.column_stress(E, sc, lc * (1 - 1e-9)) == pytest.approx(sc / 2, rel=1e-6)
    assert tr.column_stress(E, sc, 0.0) == pytest.approx(sc)


def test_member_capacity():
    mat = tr.Material("cf", 28e9, 1500.0, 400e6, 240e6)
    cap_t, cap_c, lam = tr.member_capacity(tr.rod(0.003), mat, 0.1, 1.0)
    # r = 0.75 mm -> KL/r = 133.3 (Euler); A = 7.0686e-6 m^2
    assert lam == pytest.approx(133.333, rel=1e-5)
    assert cap_t == pytest.approx(2827.43, rel=1e-5)          # 400e6 A
    assert cap_c == pytest.approx(109.878, rel=1e-5)          # pi^2 E / lam^2 * A


def test_joint_sizes():
    rule = tr.JointRule("socket", tau_adh=5e6, sigma_node=30e6, rho_node=1200.0, wall_min=0.001, embed_min=3.0)
    l_e, w = tr.socket_size(0.002, 300.0, rule, 2.0)
    # l_e = 600 / (5e6 pi 0.002) = 19.10 mm (> 3 d = 6 mm)
    assert l_e == pytest.approx(0.0190986, rel=1e-5)
    # w = sqrt(1e-6 + 600 / (pi 30e6)) - 1e-3 = 1.714 mm (> 1 mm wall_min)
    assert w == pytest.approx(0.00171407, rel=1e-5)
    l_e, w = tr.socket_size(0.002, 10.0, rule, 2.0)
    assert (l_e, w) == pytest.approx((0.006, 0.001))          # minimums govern
    g = tr.JointRule("gusset", tau_adh=5e6, overlap_min=0.0125)
    # 600 / (2 5e6 0.01) = 6 mm: the 12.5 mm lap-shear coupon overlap governs
    assert tr.gusset_overlap(0.010, 300.0, g, 2.0) == pytest.approx(0.0125)
    assert tr.gusset_overlap(0.010, 3000.0, g, 2.0) == pytest.approx(0.060)   # 6000 / (2 5e6 0.01)


def test_socket_plug():
    # equal core and socket radius (R_c = R = 3 mm, s0 = 0), rod end 5 mm out: the plug outside the sphere is
    # the cylinder pi R^2 x 5 minus the sphere's half pi R^3 2/3 = 141.372 - 56.549 = 84.823 mm^3
    assert tr.socket_plug(0.003, 0.003, 0.005) == pytest.approx(math.pi * 9e-6 * 0.005 - 2 / 3 * math.pi * 27e-9)
    # rod end inside the sphere (s_end = 2 mm < R_c): pi [0 + 8 / 3] = 8.3776 mm^3
    assert tr.socket_plug(0.003, 0.003, 0.002) == pytest.approx(math.pi * 8e-9 / 3, rel=1e-9)
    # a smaller socket on a bigger core: R = 2, R_c = 4 mm, s0 = sqrt(12) = 3.4641, end at 6 mm:
    # pi [(4 - 16)(4 - 3.4641) + (64 - 41.569) / 3] + pi 4 (6 - 4) = pi [-6.4308 + 7.4770 + 8] = 28.418 mm^3
    s0 = math.sqrt(12.0)
    exp = math.pi * ((4 - 16) * (4 - s0) + (64 - s0**3) / 3 + 4 * 2) * 1e-9
    assert tr.socket_plug(0.002, 0.004, 0.006) == pytest.approx(exp, rel=1e-9)
    assert exp == pytest.approx(28.418e-9, rel=1e-4)
    # the rod ends before the sphere is as narrow as the socket: no plug
    assert tr.socket_plug(0.002, 0.004, 0.003) == 0.0


def test_joint_mass_socket_tripod():
    T = tr.Truss(TRIPOD, TRIPOD_M, ["a"] * 3, np.array([0.0, 1.0]), np.ones(2), np.ones(2), TRIPOD_FIX)
    rule = tr.JointRule("socket", tau_adh=5e6, sigma_node=30e6, rho_node=1200.0, wall_min=0.001, embed_min=3.0)
    secs = [tr.rod(0.002)] * 3
    m, info = tr.joint_mass(T, secs, np.full(3, 300.0), rule, 2.0)
    l_e, w = 0.0190986, 0.00171407
    R = 0.001 + w
    ring = math.pi * (R**2 - 0.001**2) * l_e
    sphere = 4 / 3 * math.pi * R**3
    # apex: the legs leave it 75.5 deg apart (cos = 0.25), so each rod is set back to
    # 2 R / sin 75.5 deg = 5.4281 / 0.96825 = 5.6062 mm; a plug of radius R fills the node from the
    # core (the sleeve's outer radius equals the core radius, so it leaves the sphere at s0 = 0) to there
    s_end = 2 * R / math.sqrt(1 - 0.25**2)
    assert s_end == pytest.approx(0.0056062, rel=1e-4)
    # plug outside the sphere: pi R^3 / 3 (from s0 = 0 to R_c = R) + pi R^2 (s_end - R)
    plug = math.pi * R**3 / 3 + math.pi * R**2 * (s_end - R)
    assert m[0] == pytest.approx(1200.0 * (3 * ring + sphere + 3 * plug), rel=1e-4)    # apex: 3 sockets
    # foot: one socket, the rod ends where it leaves the sphere, s_core = sqrt(R^2 - r^2) = 2.5231 mm, and
    # the plug fills the annulus between bore and sleeve there: pi s_core^3 / 3
    s_core = math.sqrt(R**2 - 0.001**2)
    assert m[1] == pytest.approx(1200.0 * (ring + sphere + math.pi * s_core**3 / 3), rel=1e-4)
    apex = [j for j in info["detail"] if j["node"] == 0]
    assert all(j["s_end"] == pytest.approx(s_end, rel=1e-4) for j in apex)
    # each leg (length sqrt 2) runs between its two rod ends
    assert info["trim"] == pytest.approx(np.array([[s_end, s_core]] * 3), rel=1e-4)
    m0, _ = tr.joint_mass(T, secs, np.full(3, 300.0), tr.JointRule("integral"), 2.0)
    assert not m0.any()


def test_pair_setback():
    # two 3 mm sockets 30 deg apart separate 6 mm / sin 30 = 12 mm from the node centre
    assert tr.pair_setback(0.003, 0.003, math.cos(math.radians(30))) == pytest.approx(0.012)
    # unequal radii at 60 deg: (2 + 4) / 0.866025 = 6.928 mm
    assert tr.pair_setback(0.002, 0.004, 0.5) == pytest.approx(0.0069282, rel=1e-5)
    # at 90 deg or more they only meet inside the core; in line they never part
    assert tr.pair_setback(0.003, 0.003, 0.0) == 0.0
    assert tr.pair_setback(0.003, 0.003, -0.5) == 0.0
    assert tr.pair_setback(0.003, 0.003, 1.0) == math.inf


def test_half_width_follows_the_section():
    s = tr.strip(0.001, 0.006)                          # 1 mm thick, 6 mm deep (stands on edge)
    x, y, z = np.eye(3)
    # a horizontal strip: deep side vertical
    assert tr.half_width(s, x, z, 0.001) == pytest.approx(0.003 + 0.001)
    assert tr.half_width(s, x, y, 0.001) == pytest.approx(0.0005 + 0.001)
    # at 45 deg between the two: (4 + 1.5) / sqrt 2 = 3.889 mm
    assert tr.half_width(s, x, (y + z) / math.sqrt(2), 0.001) == pytest.approx(0.0055 / math.sqrt(2))
    assert tr.half_width(tr.rod(0.004), x, y, 0.0015) == pytest.approx(0.0035)


def test_gusset_setback_lengthens_cheeks():
    # two strips 30 deg apart in a horizontal plane: they meet thin face to thin face, so the cheeks run
    # 2 (t/2 + t_cheek) / sin 30 = 6 mm past the node centre before the overlap l_ov
    nodes = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1 * math.cos(math.radians(30)), 0.1 * 0.5, 0.0]])
    T = tr.Truss(nodes, np.array([[0, 1], [0, 2]]), ["a", "a"], np.array([0.0, 0.1]), np.ones(2), np.ones(2),
                 np.array([1, 2]))
    g = tr.JointRule("gusset", tau_adh=5e6, rho_node=1500.0, overlap_min=0.0125)
    secs = [tr.strip(0.001, 0.006)] * 2
    m, info = tr.joint_mass(T, secs, np.full(2, 100.0), g, 2.0, t_cheek=0.001)
    sb = 2 * (0.0005 + 0.001) / 0.5                    # 6 mm
    l_ov = 0.0125                                       # coupon overlap governs (200 / (2 5e6 0.006) = 3.3 mm)
    vol = 2 * (2 * 0.001 * (sb + l_ov) * (0.006 + 0.002))
    assert m[0] == pytest.approx(1500.0 * vol, rel=1e-9)
    assert [j["setback"] for j in info["detail"] if j["node"] == 0] == pytest.approx([sb, sb])
    # the strips run from 6 mm past the node to their free ends (single-member nodes: no setback there)
    assert info["trim"] == pytest.approx(np.array([[sb, 0.0], [sb, 0.0]]))
    # the same pair in a vertical plane meets deep side to deep side: 2 (3 + 1) / 0.5 = 16 mm
    nodes_v = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1 * math.cos(math.radians(30)), 0.0, 0.1 * 0.5]])
    T_v = tr.Truss(nodes_v, T.members, T.group, T.stations, T.h, T.b, T.fixed)
    _, info_v = tr.joint_mass(T_v, secs, np.full(2, 100.0), g, 2.0, t_cheek=0.001)
    sb_v = [j["setback"] for j in info_v["detail"] if j["node"] == 0]
    # the inclined strip's deep direction (the vertical projected normal to it) also lies in that plane,
    # so both present their deep half-width w/2 + t_cheek = 4 mm: (4 + 4) / sin 30 = 16 mm
    assert sb_v == pytest.approx([0.016, 0.016], rel=1e-9)


def test_gusset_setback_at_90_deg_and_beyond():
    # gussets have no core: members 90 deg or more apart also need a setback.  Three horizontal 1 x 6 mm strips
    # leave node 0 along x, y and at 210 deg (120 deg from y, 150 from x); seen in the horizontal plane each is
    # t/2 + t_cheek = 1.5 mm wide either side.  s_i >= h_j sin(theta_ij):
    #   x: max(1.5 sin 90, 1.5 sin 150) = 1.5 mm;  y: max(1.5 sin 90, 1.5 sin 120) = 1.5 mm;
    #   210 deg: max(1.5 sin 150, 1.5 sin 120) = 1.299 mm
    a = math.radians(210)
    nodes = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1 * math.cos(a), 0.1 * math.sin(a), 0.0]])
    T = tr.Truss(nodes, np.array([[0, 1], [0, 2], [0, 3]]), ["a"] * 3, np.array([0.0, 0.1]), np.ones(2), np.ones(2),
                 np.array([1, 2, 3]))
    g = tr.JointRule("gusset", tau_adh=5e6, rho_node=1500.0, overlap_min=0.0125)
    _, info = tr.joint_mass(T, [tr.strip(0.001, 0.006)] * 3, np.full(3, 100.0), g, 2.0, t_cheek=0.001)
    sb = {j["member"]: j["setback"] for j in info["detail"] if j["node"] == 0}
    assert [sb[0], sb[1], sb[2]] == pytest.approx([0.0015, 0.0015, 0.0015 * math.sin(math.radians(120))])
    # sockets keep 0 for these pairs: the core sphere holds them apart
    r = tr.JointRule("socket", tau_adh=5e6, sigma_node=30e6, rho_node=1200.0, wall_min=0.001)
    _, si = tr.joint_mass(T, [tr.rod(0.002)] * 3, np.full(3, 10.0), r, 2.0)
    assert all(j["setback"] == 0.0 for j in si["detail"] if j["node"] == 0)


def test_overlapping_cheeks_are_counted_once():
    # a 20 mm strip between two single-member nodes: both ends want the 12.5 mm coupon overlap (25 mm in all),
    # so the two cheek pairs meet and each is cut to 12.5 x 20 / 25 = 10 mm: one pair over the whole strip
    nodes = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]])
    T = tr.Truss(nodes, np.array([[0, 1]]), ["a"], np.array([0.0, 0.02]), np.ones(2), np.ones(2), np.array([1]))
    g = tr.JointRule("gusset", tau_adh=5e6, rho_node=1500.0, overlap_min=0.0125)
    m, info = tr.joint_mass(T, [tr.strip(0.001, 0.006)], np.array([100.0]), g, 2.0, t_cheek=0.001)
    assert [j["l_ov"] for j in info["detail"]] == pytest.approx([0.010, 0.010])
    assert [j["l_ov_req"] for j in info["detail"]] == pytest.approx([0.0125, 0.0125])
    assert m.sum() == pytest.approx(1500.0 * 2 * 0.001 * 0.020 * 0.008, rel=1e-9)   # 2 t L (w + 2 t)


def test_thrust_and_leg_load_resultants():
    T = tr.tri_chord(0.2, 4, 0.05, 0.02, 0.06, 0.025)
    P = tr.thrust_loads(T, 40.0, 0.6)
    assert P.sum(axis=0) == pytest.approx([0.0, 0.0, 40.0])
    mz = np.sum(T.nodes[:, 0] * P[:, 1] - T.nodes[:, 1] * P[:, 0])
    assert abs(mz) == pytest.approx(0.6)                      # the motor torque couple
    F, ang, h = 30.0, math.radians(15), 0.08
    Fv, Fh = F * math.cos(ang), F * math.sin(ang)
    for direction, F_exp, M_exp in (("radial", [-Fh, 0, Fv], [0, h * Fh, 0]),
                                    ("tangential", [0, Fh, Fv], [h * Fh, 0, 0])):
        for k in (1, 2, 4):
            P = tr.leg_loads(T, k, F, ang, h, direction)
            assert P.sum(axis=0) == pytest.approx(F_exp)
            # moment about the leg tip (h below the node) must vanish: the nodal set is equivalent to F there
            tip = T.nodes[T.node(k, tr.BOT)] + [0, 0, -h]
            M = np.cross(T.nodes - tip, P).sum(axis=0)
            assert M == pytest.approx([0, 0, 0], abs=1e-9)
            M_node = np.cross(T.nodes - T.nodes[T.node(k, tr.BOT)], P).sum(axis=0)
            assert M_node == pytest.approx(M_exp, abs=1e-9)
    with pytest.raises(ValueError):
        tr.leg_loads(T, 0, F, ang, h, "radial")


def _option():
    mat = tr.Material("cf_rod", 28e9, 1500.0, 400e6, 240e6)
    secs = [tr.rod(d) for d in (0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.005, 0.006)]
    rule = tr.JointRule("socket", tau_adh=5e6, sigma_node=30e6, rho_node=1200.0, wall_min=0.001)
    return tr.Option("rods", mat, secs, rule)


def test_size_meets_strength_and_is_fully_stressed():
    T = tr.tri_chord(0.18, 4, 0.05, 0.02, 0.06, 0.025)
    opt = _option()
    cases = [tr.LoadCase("thrust", tr.thrust_loads(T, 40.0, 0.5)), tr.LoadCase("thrust_q-", tr.thrust_loads(T, 40.0, 0.5, -1))]
    d = tr.size(T, opt, cases, "thrust", T.tip[:2], 0.08, delta_max=1.0, f_min=0.0, band=None, sf=2.0)
    assert d.ok, d.fail
    assert np.all(d.sf_member >= 2.0 - 1e-9)
    assert np.all(d.slenderness[d.N_c > 0] <= 200.0)
    # fully stressed: with no stiffness limit, no member could take the next lighter rod
    L = T.lengths()
    for i, j in enumerate(d.sec_idx):
        if j == 0:
            continue
        lighter = opt.sections[j - 1]
        cap_t, cap_c, lam = tr.member_capacity(lighter, opt.material, L[i], 1.0)
        assert (cap_t < 2 * d.N_t[i]) or (cap_c < 2 * d.N_c[i]) or (d.N_c[i] > 0 and lam > 200) or lam > 300
    assert d.mass == pytest.approx(d.m_members + d.m_nodes)
    # each rod runs between its two socket ends: rho A (L - s_end_a - s_end_b)
    trim = d.joints["trim"]
    assert np.all(trim > 0) and np.all(trim.sum(axis=1) < L)
    assert d.m_members == pytest.approx(sum(1500 * s.A * (l - t.sum()) for s, l, t in zip(d.sections, L, trim)))


def test_size_upsizes_for_deflection_and_frequency():
    T = tr.tri_chord(0.18, 4, 0.05, 0.02, 0.06, 0.025)
    opt = _option()
    cases = [tr.LoadCase("thrust", tr.thrust_loads(T, 40.0, 0.5))]
    free = tr.size(T, opt, cases, "thrust", T.tip[:2], 0.08, delta_max=1.0, f_min=0.0, band=None, sf=2.0)
    lim = 0.5 * free.delta_tip
    stiff = tr.size(T, opt, cases, "thrust", T.tip[:2], 0.08, delta_max=lim, f_min=0.0, band=None, sf=2.0)
    assert stiff.ok and stiff.delta_tip <= lim and stiff.mass > free.mass
    # the deflection reported by the unit-load sum equals the DSM tip displacement
    EA = opt.material.E * np.array([s.A for s in stiff.sections])
    U, _, _ = tr.solve_static(T.nodes, T.members, EA, T.fixed, cases[0].loads)
    assert stiff.delta_tip == pytest.approx(abs(U[T.tip[0], 2] + U[T.tip[1], 2]) / 2, rel=1e-9)
    f_req = 1.3 * free.freqs[0]
    fr = tr.size(T, opt, cases, "thrust", T.tip[:2], 0.08, delta_max=1.0, f_min=f_req, band=None, sf=2.0)
    assert fr.ok and fr.freqs[0] >= f_req
    # a band around the free first mode pushes it above the band
    band = (0.9 * free.freqs[0], 1.1 * free.freqs[0])
    b = tr.size(T, opt, cases, "thrust", T.tip[:2], 0.08, delta_max=1.0, f_min=0.0, band=band, sf=2.0)
    assert b.ok and b.freqs[0] > band[1]


def test_size_reports_impossible_load():
    T = tr.tri_chord(0.18, 2, 0.01, 0.01, 0.02, 0.02)
    cases = [tr.LoadCase("thrust", tr.thrust_loads(T, 5000.0, 0.0))]
    d = tr.size(T, _option(), cases, "thrust", T.tip[:2], 0.08, delta_max=1.0, f_min=0.0, band=None, sf=2.0)
    assert not d.ok and any("no section" in f for f in d.fail)


def test_member_frequency():
    mat = tr.Material("cf_rod", 28e9, 1500.0, 400e6, 240e6)
    # pi / (2 L^2) * r * sqrt(E / rho) = 628.32 * 0.5e-3 * 4320.5 = 1357.3 Hz (rod 2 mm, L = 50 mm)
    assert tr.member_frequency(tr.rod(0.002), mat, 0.05) == pytest.approx(1357.3, rel=1e-4)
