"""Second rig, two follow-ups to fh_study.py: a detector with no fault data, and how far past the training speeds.

Run:  .venv/Scripts/python.exe Project/vibration/fh_followups.py
Reads Project/data/fh_features.npz through fh_study. Writes Project/fhfollowdata.js (window.FH2).
Every number is scored on the evaluation recordings, which no step of either follow-up trains on.

Detector (MAFAULDA notebook section 15, "No labels at all")
  No fault data at all. "Healthy" is the healthy development recording: its first pass is the run-up
  (fh_study.REF), its second pass sets how far healthy steps normally sit from the run-up curve. A step's
  score is the mean squared z-score of its hertz bands. Three versions:
    minus run-up   z of (features - healthy curve at the step's speed), spread from the second pass
    raw            z of the features themselves against the second pass, all speeds pooled (no speed model)
    DC offsets     the same on the channel means, which carry no vibration (the session control)
  Reported: AUROC of healthy evaluation steps against each unbalanced configuration and all of them
  pooled, and, at a threshold set at the 95th percentile of the second pass, the false-alarm rate on
  healthy evaluation steps and the share of each configuration flagged.

Sweep (MAFAULDA notebook section 14, "How far past the training speeds?")
  Train on development steps below 1,000 RPM only (run-up rows excluded, as in fh_study). Test on the
  evaluation steps in 200 RPM bands from 1,000 to 2,000 RPM, so each band is further past anything seen in
  training. Detect, median of the seven models with a 95% bootstrap interval (fh_study.score).
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import fh_study as S                                             # noqa: E402

TRAIN_MAX = 1000.0
EDGES = [1000, 1200, 1400, 1600, 1800, 2000]
SWEEP_RECIPES = ["hertz bands", "order ratios", "hertz bands + run-up", "hertz bands - run-up"]
H2 = S.dev & (S.cls == 0) & (S.D["pass"] == 2)                   # healthy steps that are not the run-up


def auc(s0, s1):
    """P(an unbalanced step scores above a healthy one), ties counted half (attempts.auc)."""
    d = np.asarray(s1)[:, None] - np.asarray(s0)[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def zscore_against(X, rows):
    mu, sd = X[rows].mean(0), X[rows].std(0) + 1e-12
    return ((X - mu) / sd) ** 2


def detector():
    H = S.RAW["hertz bands"]
    scores = {"minus run-up": zscore_against(H - S.healthy_curve(H, S.REF), H2).mean(1),
              "raw": zscore_against(H, H2).mean(1),
              "DC offsets (control)": zscore_against(S.RAW["DC offsets (control)"], H2).mean(1)}
    out = {}
    for name, sc in scores.items():
        h = sc[S.ev & (S.cls == 0)]
        thr = float(np.percentile(sc[H2], 95))
        out[name] = {"auroc": {**{str(c): round(auc(h, sc[S.ev & (S.cls == c)]), 4) for c in range(1, 5)},
                               "all": round(auc(h, sc[S.ev & (S.cls > 0)]), 4)},
                     "false_alarm": round(float((h > thr).mean()), 4),
                     "flagged": {str(c): round(float((sc[S.ev & (S.cls == c)] > thr).mean()), 4) for c in range(1, 5)}}
    return out


def sweep_job(args):
    recipe, lo, hi = args
    X = S.RECIPES[recipe]
    a = S.dev & S.USE & (S.rpm <= TRAIN_MAX)
    if recipe == "hertz bands + run-up":
        a = a | S.REF
    b = S.ev & (S.rpm > lo) & (S.rpm <= hi)
    return args, S.score(X, S.TASKS["detect"], a, b, "detect")


def main():
    t0 = time.time()
    jobs = [(r, lo, hi) for r in SWEEP_RECIPES for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    with Pool(6) as pool:
        sw = dict(pool.imap_unordered(sweep_job, jobs))
    out = {"train_max_rpm": TRAIN_MAX, "edges": EDGES, "recipes": SWEEP_RECIPES, "detector": detector(),
           "sweep": {r: [{"band": [lo, hi], **sw[(r, lo, hi)]} for lo, hi in zip(EDGES[:-1], EDGES[1:])]
                     for r in SWEEP_RECIPES}}
    (HERE.parent / "fhfollowdata.js").write_text("window.FH2 = " + json.dumps(out) + ";\n", encoding="utf-8")
    print(f"{time.time() - t0:.0f}s")
    print("\nDetector, no fault data. AUROC on the evaluation set, healthy vs configuration 1-4 and all; "
          "false alarms and share flagged at the healthy 95th percentile")
    for name, d in out["detector"].items():
        print(f"  {name:22} AUROC {d['auroc']}  false alarm {d['false_alarm']:.2f}  flagged {d['flagged']}")
    print(f"\nSweep: train on development steps <= {TRAIN_MAX:.0f} RPM, test on evaluation bands (detect, median of 7)")
    print(f"  {'':24}" + "".join(f"{lo}-{hi:>5}".rjust(20) for lo, hi in zip(EDGES[:-1], EDGES[1:])))
    for r in SWEEP_RECIPES:
        print(f"  {r:24}" + "".join(f"{c['median']:>8.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}]" for c in out["sweep"][r]))
    print("  test steps per band:", [c["n_test"] for c in out["sweep"]["hertz bands"]],
          " training steps:", out["sweep"]["hertz bands"][0]["n_train"])


if __name__ == "__main__":
    main()
