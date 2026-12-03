"""Repository paths, resolved relative to the package so scripts work from any cwd."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("KESTREL_ROOT", Path(__file__).resolve().parents[2]))
CONFIG = ROOT / "config"
CATALOG = CONFIG / "catalog"
OUTPUTS = Path(os.environ.get("KESTREL_OUTPUTS", ROOT / "outputs"))
PLOTS = OUTPUTS / "plots"
REPORTS = OUTPUTS / "reports"
CAD = OUTPUTS / "cad"
CFD_RESULTS = OUTPUTS / "cfd_results"
FEA_RESULTS = OUTPUTS / "fea_results"
LOGS = OUTPUTS / "logs"
TEST_DATA = OUTPUTS / "test_data"
DESIGN_STATE = OUTPUTS / "design_state.json"
CFD_TEMPLATES = ROOT / "cfd" / "templates"
FEA_TEMPLATES = ROOT / "fea" / "templates"


def ensure_dirs() -> None:
    for p in (OUTPUTS, PLOTS, REPORTS, CAD, CFD_RESULTS, FEA_RESULTS, LOGS, TEST_DATA):
        p.mkdir(parents=True, exist_ok=True)
