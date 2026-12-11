"""Pin OpenBLAS to 2 threads before NumPy loads, so every study script gives the same numbers whatever
the machine's default.

Use: make it the first import of a study script, above numpy:
    import blas_threads          # noqa: F401  before numpy: fixed BLAS thread count

Why: OpenBLAS splits a matrix product across its threads, and that changes the order the partial sums
are added in, so the last bits of X.T @ dA differ between thread counts. The from-scratch neural net
(Assignments/_shared/mlp.py) is already fully seeded (fixed init seed, full-batch Adam, no shuffling),
but 1,500 steps amplify those last bits into different predictions. On this PC (OpenBLAS 0.3.34,
SkylakeX kernels, 24 threads by default) 1 thread and 2+ threads disagree by 0.03 balanced accuracy
on one six-way cell; 2, 3, 4, 6, 8 and 24 threads agree with each other. Without the pin, a
one-core PC, or an OMP_NUM_THREADS left in the shell, silently gives other numbers.

2 matches the workers of baselines.py, baselines_shm.py, prevalence_study.py, openset_study.py and
cross_machine.py, which already ran at 2. calibration.py pins 1 itself before numpy and keeps it
(calibdata.js was made at 1). The pin only works before numpy is imported, because OpenBLAS reads
these variables once, when it loads; if numpy is already loaded this module changes nothing.

Different CPU kernels or another NumPy/OpenBLAS build can still move the net's last bits: the
attemptdata.js and faultdata.js committed on 10/13 came from the old PC and no thread count here
reproduces their neural-net cells (Reference/notes/comp-6630-notes.md, environment note 10/25).
"""

import os
import sys

THREADS = "2"

if "numpy" not in sys.modules:
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = THREADS
