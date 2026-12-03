"""Minimal watertight triangle-mesh kernel (pure numpy).

Used by M7 to build every part without FreeCAD, to compute volume, mass and CG
with the divergence theorem, and to export binary STL for slicing and CFD.

Conventions: faces are counter-clockwise seen from outside (outward normals);
every builder returns a closed 2-manifold (each edge shared by exactly two
faces), possibly with several nested components (shells).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))

    # -- construction --------------------------------------------------------
    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy())

    def flipped(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces[:, ::-1].copy())

    def transformed(self, R: np.ndarray | None = None, t=(0.0, 0.0, 0.0)) -> "Mesh":
        v = self.vertices if R is None else self.vertices @ np.asarray(R).T
        return Mesh(v + np.asarray(t, dtype=float), self.faces.copy())

    @staticmethod
    def merge(meshes: list["Mesh"]) -> "Mesh":
        vs, fs, off = [], [], 0
        for m in meshes:
            if m is None or len(m.faces) == 0:
                continue
            vs.append(m.vertices)
            fs.append(m.faces + off)
            off += len(m.vertices)
        if not vs:
            return Mesh()
        return Mesh(np.vstack(vs), np.vstack(fs))

    # -- mass properties -----------------------------------------------------
    def signed_volume(self) -> float:
        v = self.vertices[self.faces]
        return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)

    @property
    def volume(self) -> float:
        return self.signed_volume()

    def centroid(self) -> np.ndarray:
        v = self.vertices[self.faces]
        dv = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])) / 6.0
        c = (v[:, 0] + v[:, 1] + v[:, 2]) / 4.0
        vol = dv.sum()
        if abs(vol) < 1e-30:
            return self.vertices.mean(axis=0)
        return (dv[:, None] * c).sum(axis=0) / vol

    def area(self) -> float:
        v = self.vertices[self.faces]
        return float(0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum())

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def oriented_outward(self) -> "Mesh":
        return self.flipped() if self.signed_volume() < 0 else self

    # -- topology checks -----------------------------------------------------
    def is_watertight(self) -> bool:
        """Every directed edge appears exactly once and its reverse exactly once."""
        f = self.faces
        if len(f) == 0:
            return False
        e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        n = len(self.vertices)
        key = e[:, 0] * n + e[:, 1]
        rkey = e[:, 1] * n + e[:, 0]
        uniq, counts = np.unique(key, return_counts=True)
        if np.any(counts != 1):
            return False
        return bool(np.all(np.isin(rkey, uniq)))

    # -- export --------------------------------------------------------------
    def write_stl(self, path: Path, scale: float = 1.0e3, name: str = "kestrel") -> Path:
        """Binary STL, coordinates scaled (default m -> mm)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        v = self.vertices[self.faces] * scale
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ln[ln == 0] = 1.0
        n = n / ln[:, None]
        rec = np.zeros(len(v), dtype=[("n", "<f4", 3), ("v", "<f4", 9), ("a", "<u2")])
        rec["n"] = n
        rec["v"] = v.reshape(-1, 9)
        with open(path, "wb") as fh:
            fh.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
            fh.write(struct.pack("<I", len(v)))
            fh.write(rec.tobytes())
        return path


def read_stl(path: Path, scale: float = 1.0e-3) -> Mesh:
    """Read a binary STL (mm -> m by default) and weld duplicate vertices."""
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=[("n", "<f4", 3), ("v", "<f4", 9), ("a", "<u2")])
    v = rec["v"].reshape(-1, 3).astype(float) * scale
    key = np.round(v / (1e-9 + 1e-6 * scale * 1e3), 0)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    verts = np.zeros((len(uniq), 3))
    verts[inv.ravel()] = v
    return Mesh(verts, inv.reshape(-1, 3).astype(np.int64))


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------

def _signed_area_2d(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def loft(loops: list[np.ndarray], cap_start: bool | np.ndarray = True, cap_end: bool | np.ndarray = True) -> Mesh:
    """Closed solid through a sequence of closed loops (each (K,3), same K, same ordering).

    ``cap_start``/``cap_end``: True -> flat fan cap at the loop centroid; an array of
    shape (3,) -> apex point (pointed end).
    """
    loops = [np.asarray(lp, dtype=float) for lp in loops]
    k = len(loops[0])
    n = len(loops)
    verts = np.vstack(loops)
    faces = []
    for i in range(n - 1):
        a = i * k + np.arange(k)
        b = i * k + (np.arange(k) + 1) % k
        c = (i + 1) * k + (np.arange(k) + 1) % k
        d = (i + 1) * k + np.arange(k)
        faces.append(np.stack([a, b, c], axis=1))
        faces.append(np.stack([a, c, d], axis=1))
    extra = []
    nv = len(verts)
    for which, cap in ((0, cap_start), (n - 1, cap_end)):
        lp = loops[which]
        if cap is False or cap is None:
            continue
        apex = lp.mean(axis=0) if (cap is True) else np.asarray(cap, dtype=float)
        extra.append(apex)
        ci = nv + len(extra) - 1
        j = which * k + np.arange(k)
        j1 = which * k + (np.arange(k) + 1) % k
        if which == 0:
            faces.append(np.stack([np.full(k, ci), j1, j], axis=1))
        else:
            faces.append(np.stack([np.full(k, ci), j, j1], axis=1))
    if extra:
        verts = np.vstack([verts, np.asarray(extra)])
    return Mesh(verts, np.vstack(faces).astype(np.int64)).oriented_outward()


def loft_ring(outer: list[np.ndarray], inner: list[np.ndarray]) -> Mesh:
    """Closed hollow solid between two lofted surfaces with annular end caps.

    ``outer[i]`` and ``inner[i]`` are matched loops (same K, same angular order).
    """
    k = len(outer[0])
    n = len(outer)
    vo = np.vstack(outer)
    vi = np.vstack(inner)
    off = len(vo)
    verts = np.vstack([vo, vi])
    faces = []
    j = np.arange(k)
    j1 = (j + 1) % k
    for i in range(n - 1):
        # outer wall
        faces.append(np.stack([i * k + j, i * k + j1, (i + 1) * k + j1], axis=1))
        faces.append(np.stack([i * k + j, (i + 1) * k + j1, (i + 1) * k + j], axis=1))
        # inner wall (reversed)
        faces.append(np.stack([off + i * k + j, off + (i + 1) * k + j1, off + i * k + j1], axis=1))
        faces.append(np.stack([off + i * k + j, off + (i + 1) * k + j, off + (i + 1) * k + j1], axis=1))
    # start cap (reversed) and end cap
    s, e = 0, (n - 1) * k
    faces.append(np.stack([s + j, off + s + j, off + s + j1], axis=1))
    faces.append(np.stack([s + j, off + s + j1, s + j1], axis=1))
    faces.append(np.stack([e + j, e + j1, off + e + j1], axis=1))
    faces.append(np.stack([e + j, off + e + j1, off + e + j], axis=1))
    return Mesh(verts, np.vstack(faces).astype(np.int64)).oriented_outward()


def _plane_points(uv: np.ndarray, origin, e_u, e_v, axis, s: float) -> np.ndarray:
    uv = np.asarray(uv, dtype=float)
    return (np.asarray(origin, float)[None, :] + uv[:, :1] * np.asarray(e_u, float)[None, :]
            + uv[:, 1:2] * np.asarray(e_v, float)[None, :] + s * np.asarray(axis, float)[None, :])


def extrude(profile_uv: np.ndarray, s0: float, s1: float, origin=(0, 0, 0), e_u=(1, 0, 0), e_v=(0, 1, 0),
            axis=(0, 0, 1)) -> Mesh:
    """Prism from a star-shaped 2-D profile (fan caps from the centroid)."""
    p = np.asarray(profile_uv, float)
    if _signed_area_2d(p) < 0:
        p = p[::-1]
    return loft([_plane_points(p, origin, e_u, e_v, axis, s0), _plane_points(p, origin, e_u, e_v, axis, s1)])


def extrude_ring(outer_uv: np.ndarray, inner_uv: np.ndarray, s0: float, s1: float, origin=(0, 0, 0),
                 e_u=(1, 0, 0), e_v=(0, 1, 0), axis=(0, 0, 1)) -> Mesh:
    """Prism of a profile with one hole; loops must be matched by angle around the hole."""
    o = np.asarray(outer_uv, float)
    i = np.asarray(inner_uv, float)
    if _signed_area_2d(o) < 0:
        o, i = o[::-1], i[::-1]
    return loft_ring([_plane_points(o, origin, e_u, e_v, axis, s0), _plane_points(o, origin, e_u, e_v, axis, s1)],
                     [_plane_points(i, origin, e_u, e_v, axis, s0), _plane_points(i, origin, e_u, e_v, axis, s1)])


def circle(r: float, n: int, centre=(0.0, 0.0)) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)], axis=1)


def _unit(a) -> np.ndarray:
    a = np.asarray(a, float)
    return a / np.linalg.norm(a)


def cylinder(r: float, z0: float, z1: float, n: int = 48, centre=(0.0, 0.0, 0.0), axis=(0, 0, 1)) -> Mesh:
    axis = _unit(axis)
    e_u, e_v = _perp_basis(axis)
    return extrude(circle(r, n), z0, z1, origin=centre, e_u=e_u, e_v=e_v, axis=axis)


def tube(r_out: float, r_in: float, s0: float, s1: float, n: int = 48, origin=(0, 0, 0), axis=(0, 0, 1)) -> Mesh:
    axis = _unit(axis)
    e_u, e_v = _perp_basis(axis)
    return extrude_ring(circle(r_out, n), circle(r_in, n), s0, s1, origin=origin, e_u=e_u, e_v=e_v, axis=axis)


def box(lo, hi) -> Mesh:
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    rect = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    return extrude(rect, lo[2], hi[2])


def revolve(r_of_z: np.ndarray, z: np.ndarray, n: int = 48, centre=(0.0, 0.0, 0.0)) -> Mesh:
    """Solid of revolution about a vertical axis through ``centre``.

    ``r_of_z`` may be zero at the first/last station (pointed end -> apex).
    """
    r = np.asarray(r_of_z, float)
    z = np.asarray(z, float)
    c = np.asarray(centre, float)
    loops, cap0, cap1 = [], True, True
    idx = list(range(len(z)))
    if r[0] <= 1e-12:
        cap0 = c + np.array([0, 0, z[0]])
        idx = idx[1:]
    if r[-1] <= 1e-12:
        cap1 = c + np.array([0, 0, z[-1]])
        idx = idx[:-1]
    for i in idx:
        p = circle(r[i], n)
        loops.append(np.column_stack([p[:, 0] + c[0], p[:, 1] + c[1], np.full(n, c[2] + z[i])]))
    return loft(loops, cap0, cap1)


def revolve_ring(r_out: np.ndarray, r_in: np.ndarray, z: np.ndarray, n: int = 48, centre=(0.0, 0.0, 0.0)) -> Mesh:
    """Hollow solid of revolution (open-ended shell with annular end faces)."""
    c = np.asarray(centre, float)
    outer, inner = [], []
    for ro, ri, zz in zip(r_out, r_in, z):
        po, pi = circle(ro, n), circle(ri, n)
        outer.append(np.column_stack([po + c[:2], np.full(n, c[2] + zz)]))
        inner.append(np.column_stack([pi + c[:2], np.full(n, c[2] + zz)]))
    return loft_ring(outer, inner)


def _perp_basis(axis) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, a)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return u, v


def rot_y(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def slice_z(mesh: Mesh, z0: float) -> np.ndarray:
    """Points where the mesh surface crosses the plane z = z0 (unordered, (N,2))."""
    v = mesh.vertices[mesh.faces]
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za, zb = v[:, a, 2] - z0, v[:, b, 2] - z0
        m = (za * zb) < 0
        t = za[m] / (za[m] - zb[m])
        p = v[m, a] + t[:, None] * (v[m, b] - v[m, a])
        pts.append(p[:, :2])
    return np.vstack(pts) if pts else np.zeros((0, 2))
