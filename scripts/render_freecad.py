"""Shaded renders of the M7 FreeCAD assembly, made by FreeCAD's own 3D view.

Run inside the FreeCAD GUI (it needs an OpenGL view):

    freecad scripts/render_freecad.py                                   # desktop
    xvfb-run -a -s "-screen 0 1920x1080x24" freecad scripts/render_freecad.py   # headless Linux

It opens outputs/cad/kestrel_b.FCStd (KESTREL_OUTPUTS overrides outputs/), colours every part with the
colour M7 gave it (outputs/cad/kestrel_b_preview.json), hides the navigation cube, and writes
outputs/renders/freecad_<view>.png: iso, x-ray (transparent dome), top, below, side and one arm close up.
Each view is rendered at twice the size and scaled down (anti-aliasing), with a one-line caption.
No geometry is made here: the pictures show exactly what M7 built from the design state.
"""

import json
import math
import os
import re
from pathlib import Path

import FreeCAD as App
import FreeCADGui as Gui


def _outputs() -> Path:
    env = os.environ.get("KESTREL_OUTPUTS")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "scripts"
    return here.parent / "outputs"


OUT = _outputs()
FCSTD = OUT / "cad" / "kestrel_b.FCStd"
PREVIEW = OUT / "cad" / "kestrel_b_preview.json"
STATE = OUT / "design_state.json"
RENDERS = OUT / "renders"
SIZE = (1600, 1000)       # final image size [px]; rendered at twice this and scaled down

# view name: (azimuth, elevation [deg] of the viewer, transparency per part 0-100, hidden parts, caption)
VIEWS = {
    "iso": (-35.0, 24.0, {"prop_disk": 88}, (), "iso view, rotor disks transparent"),
    "xray": (-35.0, 24.0, {"canopy": 78, "prop_disk": 92, "gripper_fairing": 45}, (),
             "lens dome transparent: hub box girder, ring rib, battery, boards, blower"),
    "top": (-90.0, 90.0, {"prop_disk": 80}, (), "top view"),
    "below": (-35.0, -28.0, {"prop_disk": 90}, (), "from below: Bernoulli gripper disc, leg fins, truss bottom chords"),
    "side": (-90.0, 0.0, {"prop_disk": 90}, (), "side view"),
    # arm: the first arm alone (the other three hidden), seen from ahead of it and to its right; the azimuth is
    # relative to the arm direction
    "arm": (-65.0, 22.0, {}, ("canopy", "canopy_rib", "prop_disk", "gripper_fairing", "gripper_disc", "payload",
                              "blower", "battery", "fc", "pcb_pdb", "pcb_fc", "stack_spacers"),
            "one truss arm (tri-chord, socket joints) from the hub box girder to the motor pod"),
}
ZOOM = 0.78               # camera height after fitAll / fitAll height (fills the frame better)
ARM_PARTS = ("truss_members", "truss_nodes", "motor_pod", "motor", "leg_fin")   # one solid set per arm


def _rgb(hex_colour: str) -> tuple:
    h = hex_colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _colours() -> dict:
    data = json.loads(PREVIEW.read_text())
    return {e["name"]: e.get("color", "#999999") for e in data["parts"]}


def _caption() -> str:
    try:
        st = json.loads(STATE.read_text())
        v = st.get("values", st)
        cp = v["canopy_params"]["value"]
        auw = v["m_auw"]["value"]
        lwb = v["L_wheelbase"]["value"]
        it = v["m_auw"].get("iteration", "")
        return (f"KESTREL-B  |  AUW {auw:.3f} kg, wheelbase {lwb * 1e3:.0f} mm, lens dome "
                f"{2 * cp['R'] * 1e3:.0f} x {2 * cp['c'] * 1e3:.0f} mm  |  iteration {it}")
    except Exception:
        return "KESTREL-B"


def _base(obj) -> str:
    """Part name of a document object (FreeCAD may add a numeric suffix to a label)."""
    name = obj.Name
    while name and name[-1].isdigit():
        name = name[:-1]
    return name


def _style(doc, colours: dict, transparency: dict, hidden) -> None:
    for o in doc.Objects:
        vo = getattr(o, "ViewObject", None)
        if vo is None or not hasattr(o, "Shape"):
            continue
        name = _base(o)
        vo.Visibility = name not in hidden
        col = colours.get(name)
        if col is None and name.startswith("pcb"):
            col = colours.get("fc", "#2E8B57")
        if col is not None and hasattr(vo, "ShapeColor"):
            vo.ShapeColor = _rgb(col)
        if hasattr(vo, "Transparency"):
            vo.Transparency = int(transparency.get(name, 0))
        if hasattr(vo, "DisplayMode"):
            # dark outlines on the frame parts read well; the smooth dome and the disks stay plain
            mode = "Shaded" if name in ("canopy", "prop_disk") else "Flat Lines"
            if mode in vo.listDisplayModes():
                vo.DisplayMode = mode
        if hasattr(vo, "LineColor"):
            vo.LineColor = (0.15, 0.15, 0.15)
        if hasattr(vo, "LineWidth"):
            vo.LineWidth = 1.0


def _camera(az: float, el: float, centre=None, height=None, dist: float = 3000.0) -> str:
    """Open Inventor text of an orthographic camera looking from azimuth az, elevation el with +z up on the
    screen (+x up for a view from straight above or below).  Set through view.setCamera, so no Coin Python
    binding is needed."""
    a, e = math.radians(az), math.radians(el)
    back = App.Vector(math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))   # towards the viewer
    up = App.Vector(0, 0, 1) if abs(el) < 89.0 else App.Vector(1, 0, 0)
    right = up.cross(back)
    right.normalize()
    upv = back.cross(right)
    m = App.Matrix(right.x, upv.x, back.x, 0, right.y, upv.y, back.y, 0, right.z, upv.z, back.z, 0, 0, 0, 0, 1)
    rot = App.Rotation(m)
    ax, ang = rot.Axis, rot.Angle
    c = centre or App.Vector(0, 0, 0)
    pos = c + back * dist
    return ("#Inventor V2.1 ascii\n\nOrthographicCamera {\n  viewportMapping ADJUST_CAMERA\n"
            f"  position {pos.x} {pos.y} {pos.z}\n  orientation {ax.x} {ax.y} {ax.z} {ang}\n"
            f"  nearDistance 1\n  farDistance {4 * dist}\n  aspectRatio 1\n  focalDistance {dist}\n"
            f"  height {height or 1000.0}\n}}\n")


def _sheet(doc, alias: str, default: float) -> float:
    try:
        x = doc.getObject("Params").get(alias)
        return float(getattr(x, "Value", x))
    except Exception:
        return default


def _keep_first_arm(doc) -> dict:
    """Leave only the solids of the first arm in the per-arm parts (solid centre within half an arm pitch of
    the arm direction); returns the full shapes so that they can be put back.  Display only: nothing is saved."""
    import Part

    psi0 = _sheet(doc, "arm_psi0", 45.0)
    half = 180.0 / max(_sheet(doc, "n_rotors", 4.0), 1.0)
    saved = {}
    for name in ARM_PARTS:
        o = doc.getObject(name)
        if o is None or o.Shape.isNull():
            continue
        keep = []
        for sol in o.Shape.Solids:
            c = sol.BoundBox.Center
            d = (math.degrees(math.atan2(c.y, c.x)) - psi0 + 180.0) % 360.0 - 180.0
            if math.hypot(c.x, c.y) > 0.0 and abs(d) < half:
                keep.append(sol)
        saved[name] = o.Shape.copy()
        o.Shape = Part.makeCompound(keep)
    return saved


def _restore(doc, saved: dict) -> None:
    for name, shape in saved.items():
        doc.getObject(name).Shape = shape


def _fit(view) -> None:
    """fitAll, then tighten the orthographic height by ZOOM."""
    view.fitAll()
    cam = view.getCamera()
    h = float(re.search(r"height\s+(\S+)", cam).group(1))
    view.setCamera(re.sub(r"height\s+\S+", f"height {ZOOM * h}", cam))


def _finish(path: Path, caption: str) -> None:
    """Scale the 2x render down (smooth) and write the caption (one or two lines, split at a newline)."""
    from PySide import QtCore, QtGui

    img = QtGui.QImage(str(path))
    img = img.scaled(SIZE[0], SIZE[1], QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    f = QtGui.QFont("DejaVu Sans")
    f.setPixelSize(22)
    p.setFont(f)
    p.setPen(QtGui.QColor(40, 40, 40))
    p.drawText(QtCore.QRect(24, img.height() - 84, img.width() - 48, 76), QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
               caption)
    p.end()
    img.save(str(path))


VIEW_PREFS = ("ShowNaviCube", "CornerCoordSystem", "ShowFPS")   # switched off for the renders, restored after


def main() -> None:
    p = App.ParamGet("User parameter:BaseApp/Preferences/View")
    for k in VIEW_PREFS:
        p.SetBool(k, False)
    Gui.showMainWindow()
    doc = App.openDocument(str(FCSTD))
    gdoc = Gui.getDocument(doc.Name)
    Gui.ActiveDocument = gdoc
    view = gdoc.ActiveView
    if hasattr(view, "setAxisCross"):
        view.setAxisCross(False)
    view.setCameraType("Orthographic")
    colours = _colours()
    head = _caption()
    RENDERS.mkdir(parents=True, exist_ok=True)
    for name, (az, el, transp, hidden, text) in VIEWS.items():
        _style(doc, colours, transp, hidden)
        saved = {}
        if name == "arm":
            saved = _keep_first_arm(doc)
            az = az + _sheet(doc, "arm_psi0", 45.0)
        view.setCamera(_camera(az, el))
        _fit(view)
        out = RENDERS / f"freecad_{name}.png"
        view.saveImage(str(out), 2 * SIZE[0], 2 * SIZE[1], "White")
        _restore(doc, saved)
        _finish(out, f"{head}\n{text}")   # design line, then what the view shows (one line overflows)
        print(f"render: {out}")


def _run() -> None:
    import traceback

    only = [v for v in os.environ.get("KESTREL_RENDER_VIEWS", "").split(",") if v]
    if only:
        for k in list(VIEWS):
            if k not in only:
                VIEWS.pop(k)
    code = 0
    prefs = App.ParamGet("User parameter:BaseApp/Preferences/View")
    saved = {k: prefs.GetBool(k, k != "ShowFPS") for k in VIEW_PREFS}
    try:
        main()
    except Exception:
        # FreeCAD sends stderr to its report view: keep the trace in a file next to the renders
        RENDERS.mkdir(parents=True, exist_ok=True)
        (RENDERS / "render_error.txt").write_text(traceback.format_exc())
        code = 1
    finally:
        # put the user's view settings back (a desktop FreeCAD keeps its navigation cube)
        for k, v in saved.items():
            prefs.SetBool(k, v)
        # leave FreeCAD whatever happened: close the documents at App level (no save prompt for the changed
        # view settings, and no recovery data left behind), then end the process
        for name in list(App.listDocuments()):
            try:
                App.closeDocument(name)
            except Exception:
                pass
        os._exit(code)


_run()
