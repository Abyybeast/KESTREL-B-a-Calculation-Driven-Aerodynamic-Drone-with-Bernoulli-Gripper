"""M1 mass properties: inertia primitives, parallel-axis combination, budget closure."""

import numpy as np
import pytest

import kestrel.m1_mass as m1
from kestrel.core.reference_state import reference_state


def test_solid_cylinder():
    # m = 2, r = 0.1, h = 0.3: Ixx = m (3 r^2 + h^2) / 12 = 2 (0.03 + 0.09) / 12 = 0.02; Izz = m r^2 / 2 = 0.01
    assert np.diag(m1.inertia_solid_cylinder(2.0, 0.1, 0.3)) == pytest.approx([0.02, 0.02, 0.01])


def test_box_and_sphere_shell():
    # m = 12, sides 1 x 2 x 3: Ixx = 12 (4 + 9) / 12 = 13, Iyy = 10, Izz = 5
    assert np.diag(m1.inertia_box(12.0, 1.0, 2.0, 3.0)) == pytest.approx([13.0, 10.0, 5.0])
    # thin spherical shell: 2/3 m R^2
    assert np.diag(m1.inertia_ellipsoid_shell(3.0, 0.5, 0.5, 0.5)) == pytest.approx([0.5, 0.5, 0.5])


def test_parallel_axis_two_point_masses():
    z = np.zeros((3, 3))
    parts = [m1.Part("a", "c", "-", 1.0, np.array([1.0, 0, 0]), z, "t"),
             m1.Part("b", "c", "-", 1.0, np.array([-1.0, 0, 0]), z, "t")]
    m, r, I = m1.combine(parts)
    assert m == 2.0
    assert r == pytest.approx([0, 0, 0])
    assert np.diag(I) == pytest.approx([0.0, 2.0, 2.0])  # sum m d^2 about y and z


def test_rot_z_to():
    R = m1.rot_z_to(np.array([1.0, 0, 0]))
    assert R @ np.array([0, 0, 1.0]) == pytest.approx([1, 0, 0])
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_run_budget_closes(ctx_min):
    st = reference_state()
    st.iteration = 2
    r = m1.run(st, ctx_min)
    table = st["mass_table"]
    assert st["m_auw"] == pytest.approx(sum(p["mass"] for p in table), rel=1e-9)
    assert r["seeded"] is False
    # symmetric quad: CG on the z axis within a few mm (battery / FC are centred)
    assert abs(st["r_cg"][0]) < 0.01 and abs(st["r_cg"][1]) < 0.01
    # payload below the frame lowers the CG
    assert st["dz_cg_payload"] < 0
    I = np.array(st["I_tensor"])
    assert np.allclose(I, I.T)
    assert np.all(np.linalg.eigvalsh(I) > 0)
    assert I[2, 2] > I[0, 0]  # flat quad: yaw inertia is the largest
