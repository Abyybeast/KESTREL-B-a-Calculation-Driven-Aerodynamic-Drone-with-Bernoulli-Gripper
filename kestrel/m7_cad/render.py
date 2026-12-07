"""Shaded views of the CAD preview mesh (outputs/cad/kestrel_b_preview.json) for the report and the preview.

Orthographic projection, flat shading (two lights), painter's algorithm: triangles are drawn far to near
on MATLAB-style axes in millimetres.  No geometry is made here: the mesh is the one M7 built from the
design state (and the KiCad boards FreeCAD placed), so a picture shows exactly what M7 sized.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kestrel.core import plotting

MODULE = "m7_cad"


def load_parts(preview: Path) -> dict[str, tuple[np.ndarray, str]]:
    """{part name: (triangles (n, 3, 3) in mm, colour)} from the preview JSON."""
    data = json.loads(Path(preview).read_text())
    out = {}
    for e in data["parts"]:
        v = np.asarray(e["vertices"], float).reshape(-1, 3)
        f = np.asarray(e["faces"], int).reshape(-1, 3)
        if len(f):
            out[e["name"]] = (v[f], e.get("color", "#808080"))
    return out


def camera(az_deg: float, el_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(towards the viewer, screen right, screen up) for a view from azimuth az and elevation el."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return fwd, right, np.cross(fwd, right)


def draw(ax, parts: dict, az: float, el: float, alpha: dict | None = None, skip=(), box=None) -> None:
    """Shade and draw the parts seen from (az, el); alpha per part, skip parts, keep triangles whose centroid
    lies inside box = (lo, hi) [mm]."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb

    alpha = alpha or {}
    fwd, right, up = camera(az, el)
    key = fwd + 0.6 * up + 0.3 * right
    key /= np.linalg.norm(key)
    fill = np.array([0.3, -0.5, 1.0]) / np.linalg.norm([0.3, -0.5, 1.0])
    P, C, D = [], [], []
    for name, (t, col) in parts.items():
        if name in skip:
            continue
        if box is not None:
            c = t.mean(axis=1)
            t = t[np.all((c >= box[0]) & (c <= box[1]), axis=1)]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nn = np.linalg.norm(n, axis=1)
        ok = nn > 0.0
        t, n = t[ok], n[ok] / nn[ok, None]
        if not len(t):
            continue
        shade = 0.30 + 0.55 * np.abs(n @ key) + 0.20 * np.abs(n @ fill)
        rgb = np.clip(np.array(to_rgb(col))[None] * shade[:, None] + 0.25 * np.abs(n @ key)[:, None] ** 24, 0, 1)
        rgba = np.hstack([rgb, np.full((len(t), 1), alpha.get(name, 1.0))])
        P.append(np.stack([t @ right, t @ up], axis=-1))
        C.append(rgba)
        D.append(t.mean(axis=1) @ fwd)
    P, C, D = np.concatenate(P), np.concatenate(C), np.concatenate(D)
    o = np.argsort(D)
    ax.add_collection(PolyCollection(P[o], facecolors=C[o], edgecolors=C[o], linewidths=0.15))
    pts = P.reshape(-1, 2)
    pad = 0.04 * (pts.max(axis=0) - pts.min(axis=0))
    ax.set_xlim(pts[:, 0].min() - pad[0], pts[:, 0].max() + pad[0])
    ax.set_ylim(pts[:, 1].min() - pad[1], pts[:, 1].max() + pad[1])
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_xlabel("screen x [mm]")
    ax.set_ylabel("screen y [mm]")


ARM_PARTS = ("arm_blade", "arm_socket", "motor_pod", "motor", "leg_fin")
BOX_PAD = 0.05     # display margin of the arm close-up, as a fraction of the arm's own extent


def first_arm_box(parts: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Crop box [mm] around the arm whose motor pod lies nearest the +x +y diagonal, from the mesh itself:
    the triangles of the per-arm parts within half an arm pitch of that pod's direction, plus the hub centre."""
    if "motor_pod" not in parts:
        return None
    pod = parts["motor_pod"][0].mean(axis=1)
    ang = np.arctan2(pod[:, 1], pod[:, 0])
    n = max(len(np.unique(np.round(np.degrees(ang) / 10.0))), 1)
    a0 = ang[np.argmax(pod[:, 0] + pod[:, 1])]
    pts = [np.zeros((1, 3))]
    for name in ARM_PARTS:
        if name in parts:
            c = parts[name][0].mean(axis=1)
            d = (np.arctan2(c[:, 1], c[:, 0]) - a0 + np.pi) % (2 * np.pi) - np.pi
            pts.append(c[(np.abs(d) < np.pi / n) & (np.hypot(c[:, 0], c[:, 1]) > 0)])
    pts = np.vstack(pts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = BOX_PAD * (hi - lo).max()
    return lo - pad, hi + pad


def render_views(preview: Path, label: str = "") -> dict[str, Path]:
    """Iso, x-ray (top plate and gripper fairing transparent), view from below and one arm close up;
    returns {view: png}."""
    parts = load_parts(preview)
    arm_box = first_arm_box(parts)
    views = {
        "render_iso": (dict(az=-35, el=24, skip=("prop_disk",)), "FreeCAD-sized assembly, iso view"),
        "render_xray": (dict(az=-35, el=24, alpha={"top_plate": 0.30, "prop_disk": 0.10, "gripper_fairing": 0.55}),
                        "top plate transparent: hub box girder, battery and boards inside; rotor disks"),
        "render_below": (dict(az=-35, el=-28, skip=("prop_disk",)),
                         "from below: Bernoulli gripper disc, leg fins, blade arms"),
        "render_arm": (dict(az=-100, el=14, box=arm_box,
                            skip=("prop_disk", "gripper_fairing", "gripper_disc", "payload", "blower")),
                       "one blade arm (NACA shell, bolted root socket) from the hub box to the motor pod"),
    }
    out = {}
    for name, (kw, title) in views.items():
        fig, ax = plotting.figure(size=(13, 8.5))
        draw(ax, parts, **kw)
        ax.set_title(f"KESTREL-B: {title}" + (f" ({label})" if label else ""))
        out[name] = plotting.save(fig, name, MODULE)
    return out


__all__ = ["load_parts", "camera", "draw", "render_views"]
