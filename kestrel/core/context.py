"""Run context shared by all modules: validated config, materials, catalog location, flags."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import paths
from .io import load_materials, load_requirements
from .schema import Materials, Requirements


@dataclass
class Context:
    req: Requirements
    mats: Materials
    catalog_dir: Path = field(default_factory=lambda: paths.CATALOG)
    plots: bool = True
    verbose: bool = True
    run_external: bool = True  # CalculiX / OpenFOAM / FreeCAD when installed
    fast: bool = False  # coarser grids / shorter sims for tests
    run_cfd: bool = False  # run OpenFOAM cases (slow); case files are always written

    @property
    def env(self):
        return self.req.environment

    @property
    def di(self):
        return self.req.design_inputs

    def log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    @classmethod
    def default(cls, **kw) -> "Context":
        return cls(req=load_requirements(), mats=load_materials(), **kw)
