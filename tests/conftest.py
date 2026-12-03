"""Test setup: every test writes into a throw-away outputs folder, never into outputs/ of the repo."""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # see kestrel/__init__.py
    os.environ.setdefault(_v, "1")

# must be set before kestrel.core.paths is imported anywhere
os.environ.setdefault("KESTREL_OUTPUTS", tempfile.mkdtemp(prefix="kestrel_test_outputs_"))

import pytest  # noqa: E402

CATALOG_MIN = ROOT / "tests" / "data" / "catalog_min"


@pytest.fixture(scope="session")
def ctx_min():
    """Fast context on the synthetic catalog, no external solvers, no plots."""
    from kestrel.core.context import Context

    return Context.default(catalog_dir=CATALOG_MIN, plots=False, verbose=False, run_external=False, fast=True)


@pytest.fixture(scope="session")
def state_m1_m5(ctx_min):
    """One pass M1 -> M5 -> M1 on the synthetic catalog (shared, read-only for the tests)."""
    import kestrel.m1_mass as m1
    import kestrel.m2_propulsion as m2
    import kestrel.m3_aero as m3
    import kestrel.m4_structure as m4
    import kestrel.m5_gripper as m5
    from kestrel.core.state import DesignState

    st = DesignState()
    st.iteration = 1
    for mod in (m1, m2, m3, m4, m5, m1):
        mod.run(st, ctx_min)
    return st
