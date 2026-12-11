"""MAFAULDA: how much of the imbalance result could be the recording session?

Run:  .venv/Scripts/python.exe Project/vibration/session_check.py
Reads Project/data/features_all.npz through zoo.py (same runs, recipes, models, splits). Writes
Project/sessiondata.js (window.SESSION).

The second rig showed every file there is its own session: DC offsets alone detect unbalance at 1.00
within one set of recordings. MAFAULDA's healthy runs were also recorded apart from the imbalance runs
(notebook section 15, control D: DC-offset distance from healthy, AUROC 0.94). Two checks here:

  DC baseline     the seven models on the six accelerometers' DC offsets alone, on zoo's three splits.
                  The accelerometers are AC-coupled, so DC carries no vibration. Whatever it scores is the
                  session. A high DC score would make the vibration score on that split uninterpretable;
                  a low one does not prove the session is absent from the vibration features (a sensor
                  remount could change both), so this is one-sided.
  held-out mass   train healthy vs imbalance with one mass left out, test on healthy and that mass only,
                  for each of the seven masses. The left-out mass's runs were never seen, so a classifier
                  that only learned "these particular imbalance recordings" has nothing to match. Run on
                  the shuffled split and on slow -> fast (both the mass and the speeds are new).
                  The healthy test runs still share a session with the healthy training runs. MAFAULDA has
                  one healthy folder, so that half of the confound cannot be split here (the second rig can).

Median of the seven from-scratch models (zoo.MODELS), balanced accuracy, z-scored on training rows only.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import zoo as Z                                                 # noqa: E402

y, hz = Z.y, Z.hz
mass = Z.D["severity"]                                          # grams; 0 for healthy
MASSES = sorted(set(mass[y == 1].tolist()))
DC = Z._A["dc"][Z._K][:, 1:7]                                   # (382, 6) accelerometer means, no vibration
RECIPES = {"DC offsets (control)": DC, **{r: Z.RECIPES[r] for r in ("hertz bands", "shaft orders", "order ratios")}}


def median7(X, tr, te, rng):
    """Median and range of the seven from-scratch models' balanced accuracy."""
    acc = [Z.run(m, X, tr, te, rng, n_boot=1)["acc"] for m in Z.MODELS]
    return {"median": round(float(np.median(acc)), 4), "min": round(min(acc), 4), "max": round(max(acc), 4)}


def main():
    rng = np.random.default_rng(Z.SEED)
    S, cut_rpm = Z.splits()
    base = {r: {s: median7(X, tr, te, rng) for s, (tr, te) in S.items()} for r, X in RECIPES.items()}

    held = {}
    for s in ("shuffled", "slow to fast"):
        a, b = S[s]
        held[s] = {}
        for r, X in RECIPES.items():
            held[s][r] = {}
            for m in MASSES:
                tr = a & (mass != m)                            # every healthy training run, six of seven masses
                te = b & ((y == 0) | (mass == m))               # healthy test runs and the unseen mass only
                held[s][r][str(int(m))] = median7(X, tr, te, rng)

    out = {"cut_rpm": cut_rpm, "masses": MASSES, "baseline": base, "held_out_mass": held}
    (HERE.parent / "sessiondata.js").write_text("window.SESSION = " + json.dumps(out) + ";\n", encoding="utf-8")

    print(f"Healthy vs imbalance, median of 7 [min-max]. Speed cut {cut_rpm:.0f} RPM.")
    print(f"{'':24}" + "".join(f"{s:>22}" for s in S))
    for r, v in base.items():
        print(f"{r:24}" + "".join(f"{c['median']:>10.2f} [{c['min']:.2f}-{c['max']:.2f}]" for c in v.values()))
    for s, v in held.items():
        print(f"\nHeld-out mass, {s} (test = healthy + that mass only)")
        print(f"{'':24}" + "".join(f"{int(m):>7}g" for m in MASSES))
        for r, cells in v.items():
            print(f"{r:24}" + "".join(f"{c['median']:>8.2f}" for c in cells.values()))


if __name__ == "__main__":
    main()
