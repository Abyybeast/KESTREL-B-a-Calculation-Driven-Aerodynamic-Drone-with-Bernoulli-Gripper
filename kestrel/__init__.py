"""KESTREL-B: calculation-driven aerodynamic quadcopter with a Bernoulli gripper.

Every module reads ``outputs/design_state.json``, computes, and writes its
results back with unit, source module and iteration number.
"""

import os

# The models solve many small dense systems (tens of unknowns).  A multi-threaded BLAS spends far more time
# synchronising threads than computing on them (a 54 x 54 eigenproblem ran 100x slower on 4 cores), so one
# thread is the default unless the caller has set it.  Must run before numpy is first imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

__version__ = "0.1.0"
