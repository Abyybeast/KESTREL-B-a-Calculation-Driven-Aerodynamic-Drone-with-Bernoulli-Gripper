"""Module 7 — parametric CAD (PLAN §10).

``run(state, ctx)`` builds the CAD from design_state.json: a FreeCAD macro (Params
spreadsheet + expression-bound parts, STEP/STL export, run headless with
freecadcmd when installed) and a pure-numpy mesh model that always runs (STL,
mass properties fed back to M1, web preview, three-view plot).
Rule: never edit the generated macro by hand — change the template or the model.
"""

from .generate import run

__all__ = ["run"]
