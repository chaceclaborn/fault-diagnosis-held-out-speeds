"""Fault size (severity shift): train a fault detector on faults of one size, test it on faults of another size.

Run:  .venv/Scripts/python.exe Project/vibration/severity_shift.py
Reads the features through baselines.py (Fraunhofer via fh_study, MAFAULDA via attempts / faults) and the PCA
projection and blocks through baselines_shm.py. Writes Project/severitydata.js (window.SEVERITY). Changes no existing
script and no existing *data.js. Notes: Reference/notes/project-exp-severity-shift.md.

PRE-REGISTRATION (written 2026-11-14, before any test row was scored by this script. Nothing below is tuned on a test
split. Every threshold comes from healthy run-up rows or from training rows only.)

  Question. Labs train on large, obvious faults; a deployed detector has to catch small, early ones, and a detector
  trained on early faults must still catch big ones. Train healthy-vs-faulty with faults of one size, test with faults
  of another size. (1) Does detection hold? (2) Which sizes are missed? (3) Does the healthy run-up help?

  Fault sizes (each rig's own levels; where a level sits between the groups it is in neither, so they never touch).
    MAFAULDA imbalance                small = 6, 10, 15 g          large = 25, 30, 35 g          (20 g in neither)
    MAFAULDA horizontal misalignment  small = 0.5, 1.0 mm          large = 1.5, 2.0 mm
    MAFAULDA vertical misalignment    small = 0.51, 0.63 mm        large = 1.78, 1.90 mm         (1.27, 1.40 in neither)
    Fraunhofer unbalance              small = configs 1, 2 (45.9, 60.7 g mm)   large = configs 3, 4 (75.5, 152.1 g mm)
    Imbalance on both rigs is the headline task; misalignment is secondary.
    Not run: MAFAULDA's bearing folders (0 / 6 / 20 / 35 g) are imbalance masses added on one defective bearing, not
    defect sizes; Ottawa has no size levels.
  Training groups G: small, large, all (every size of the task), and each single size (supplementary transfer matrix).
  Directions. large -> small: train G = large, test T = small. small -> large: train G = small, test T = large.
    Matched control: train G = T with the same healthy training rows, fold / session and speeds. Shifted and matched
    are scored on identical test rows, so their difference is paired and isolates which fault sizes were in training.
  Regimes. Healthy test runs are never in training in any regime.
    MAFAULDA, new runs, same speeds (headline). The scored runs (attempts.USE: every run except the 25-run healthy
      run-up) go into two folds by run: inside each folder (the healthy folder and each fault-size folder) the runs,
      sorted by speed, alternate fold 0, 1. Train on fold 1 - f, test on fold f; both folds pooled, so every scored run
      is tested once (12 + 12 healthy runs).
    MAFAULDA, held-out speed (secondary). attempts.SPLITS, slow -> fast and fast -> slow at 2,165 RPM, USE rows.
    Fraunhofer, new session, same speeds (headline). fh_study "dev -> eval": train on the development rows except the
      run-up (healthy = configuration 0, pass 2), test on every evaluation row (a separate recording per configuration).
    Fraunhofer, new session, held-out speed (secondary). fh_study "dev slow -> eval fast", "dev fast -> eval slow".
  Recipes (base = hertz bands: 60 features on Fraunhofer, 120 on MAFAULDA). Classifiers z-score with training rows.
    raw       hertz bands.
    runup     minus the healthy run-up (fh_study / attempts healthy curve: Gaussian local line in log10 speed,
              bandwidth 0.04 decades, through the run-up rows).
    pca       PCA projection on the run-up (baselines_shm.pca_project: run-up standardization, the top principal
              directions reaching 90% of the run-up's variance removed). Needs no speed reading.
    coral     per-domain z-score, then CORAL (baselines.coral, + I). Transductive: the target batch is the cell's scored
              test rows (healthy test rows + the test-size faults), features only, no labels.
    novelty   healthy-only detector, no fault labels at all: score = mean over features of (r / sd)^2, r = the run-up
              residual, sd = the run-up rows' leave-one-out residual spread; "faulty" when the score is above the 95th
              percentile of the run-up rows' own leave-one-out scores (cross_machine.py's rule). One detector, not
              seven. It never sees a fault, so it is the same for every training group.
    novelty, no speed curve (control)  the same with r = x - the run-up's mean (leave-one-out for run-up rows).
  Models: each rig's seven from-scratch models as in baselines.py (MAFAULDA two-class: zoo.MODELS; Fraunhofer:
    fh_study.MODELS), settings unchanged.
  Metrics. Balanced accuracy = (healthy recall + fault recall) / 2, chance 0.50: median of the seven models, with min
    and max. Healthy recall and fault recall, median of the seven. Per-size recall: the share of test rows of each size
    called faulty, median of the seven, for every size including those in neither group. Threshold-free diagnostic:
    AUROC of logistic regression's linear score, healthy test rows vs each size's test rows (MAFAULDA same speeds: the
    mean of the two folds' AUROCs, since each fold has its own model). The novelty score's AUROC per size.
  Bootstrap. 2,000 draws per cell (rig, task, regime, test group), shared by every recipe and training group, so every
    difference is paired. Clusters resampled with replacement within class. MAFAULDA: runs (each run is its own 4.9 s
    recording). Fraunhofer: 5 consecutive speed steps of one configuration recording, both passes
    (baselines_shm.blocks_for); there is one recording per configuration and session, so whole recordings cannot be
    resampled. Secondary interval: MAFAULDA 5-run blocks (baselines_shm.blocks_for). 95% percentile intervals.
    Two-sided p from inverting the paired interval (baselines_shm.boot_p). Seeds default_rng([6630, cell]).
  Headline family, Holm at 0.05, 32 comparisons. In the 4 headline cells (imbalance, same speeds; 2 rigs x 2
    directions): (a) shifted minus matched for raw, runup, pca, coral; (b) runup, pca, coral and novelty minus raw,
    under the shifted training group.
  Predictions (fixed before scoring; reported whether or not they hold).
    P1  large -> small costs accuracy: shifted < matched for raw, runup and pca on both rigs, through lost fault recall
        that is concentrated on the smallest size (6 g; configuration 1).
    P2  small -> large holds: shifted within 0.05 of matched for every recipe.
    P3  the healthy reference helps under large -> small: runup and pca >= raw; and the novelty detector's recall on
        the smallest size >= that of the large-trained runup classifiers.
    P4  crossed with held-out speed, raw loses more to the size shift (shifted minus matched) than runup does.

Derivation (why size should matter to a classifier and not to the novelty detector).
  Classifier. Training rows: healthy around 0 and faults of the training sizes around mu_G (in the recipe's z units).
  Any of the seven models puts its boundary somewhere between the two training clouds; for a linear model it is the
  hyperplane w . x + b = 0 fit to those two clouds only. A test fault of another size sits at mu_T. If the fault moves
  the features along roughly one direction that grows with size (imbalance force ~ m r omega^2, so the 1x band rises
  with mass), then mu_T ~ c mu_G with c < 1 for smaller faults: the row is caught only if w . (c mu_G) + b > 0, i.e. if
  the boundary sits closer to healthy than c of the way to mu_G. Nothing in the training data says where in the gap
  the boundary goes, so small faults can be missed even when they separate perfectly (AUROC 1 with a wrong
  threshold). small -> large: c > 1 puts the test faults further out on the fault side, unless a model bounds the
  fault region from outside (trees, kNN) or the size changes the direction, not just the length.
  Novelty. s(x) = (1/d) sum_j (r_j / sd_j)^2 with r = x - g(speed) the run-up residual, sd_j the run-up rows'
  leave-one-out residual spread; threshold tau = 95th percentile of s over the run-up rows (leave-one-out). Neither
  depends on any fault row, so its verdict on a fault of size m depends only on how far m moves the residual out of
  the healthy cloud. False alarms are about 5% if test healthy rows look like the run-up rows (exchangeable), more if
  the session or speed moves them.
  No gradient is derived here: the seven models are the Assignments/_shared ones with their existing gradient checks
  and sklearn oracle tests; the novelty score and the per-size metrics are closed form.

Checks (stored under "checks"; run first): the leave-one-out smoother equals fh_study.healthy_curve on Fraunhofer's
  non-run-up rows and attempts.healthy_curve on MAFAULDA; the novelty AUROCs reproduce attemptdata.js's healthy-only
  detector ("ref" and "plain", hertz bands); on toy Gaussian data the 95th-percentile rule gives about 5% false alarms;
  balanced accuracy and AUROC match sklearn.metrics (reference oracle ONLY); the folds hold every scored MAFAULDA run
  once and span the speed range; no job's test rows touch its training rows; every scored row is in one bootstrap
  cluster. Reproduction: training on every size and testing on every size reproduces fhdata.js (detect, hertz bands and
  hertz bands - run-up, the three evaluation splits) and baselinedata.js / attemptdata.js (MAFAULDA imbalance, raw and
  minus run-up, both speed splits) model by model.
"""

import os

import blas_threads                          # noqa: E402,F401  before numpy: fixed BLAS thread count (see blas_threads.py)

import json                                                       # noqa: E402
import sys                                                        # noqa: E402
import time                                                       # noqa: E402
from multiprocessing import Pool                                  # noqa: E402
from pathlib import Path                                          # noqa: E402

import numpy as np                                                # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import baselines as BL         # noqa: E402  rigs, run-up residuals, coral, zself, kernel_curve
import baselines_shm as SH     # noqa: E402  pca_project, blocks_for, boot_p, holm

AT, FH, ZO, FZ = BL.AT, BL.FH, BL.ZO, BL.AT.FZ
logreg = ZO.logreg                                                # Assignments/_shared/logreg.py

SEED = 6630
N_BOOT = 2000
NOVELTY_Q = 0.95
WORKERS = 4                                                       # other experiments share this PC
RECIPES = {"raw": "Raw hertz bands", "runup": "Minus healthy run-up", "pca": "PCA projection on run-up",
           "coral": "CORAL (unlabeled test batch)", "novelty": "Healthy-only novelty detector (no fault labels)",
           "novelty_plain": "Novelty, no speed curve (control)"}
CLASSIFIERS = ["raw", "runup", "pca", "coral"]
GROUPS = ["small", "large", "all"]
REGIMES = ["same speeds", "slow -> fast", "fast -> slow"]
REGIME_LABEL = {"MAFAULDA": {"same speeds": "new runs, same speeds", "slow -> fast": "held-out speed, slow -> fast",
                             "fast -> slow": "held-out speed, fast -> slow"},
                "Fraunhofer": {"same speeds": "new session, same speeds",
                               "slow -> fast": "new session + held-out speed, slow -> fast",
                               "fast -> slow": "new session + held-out speed, fast -> slow"}}
HEADLINE = [("MAFAULDA", "imbalance"), ("Fraunhofer", "unbalance")]


# ----------------------------------------------------------------------------- rigs: rows, sizes, regimes, recipes

def _mf():
    n = AT.n
    y = AT.y                                                      # (n,) 0..5, faults.CLASSES order
    sev = FZ.D["severity"].astype(float)                          # (n,) g or mm; 0 for healthy
    folder = np.array([os.path.dirname(p) for p in FZ.D["path"]])
    fold = np.full(n, -1)
    for fo in np.unique(folder):                                  # alternate runs by speed inside each folder
        m = np.flatnonzero((folder == fo) & AT.USE)
        m = m[np.argsort(AT.hz[m], kind="stable")]
        fold[m] = np.arange(len(m)) % 2
    base = AT.RECIPES["hertz bands"]                              # (n, 120)
    tasks = {}
    for name, c, small, large, unit in (("imbalance", 1, (6., 10., 15.), (25., 30., 35.), "g"),
                                        ("horizontal misalignment", 2, (0.5, 1.0), (1.5, 2.0), "mm"),
                                        ("vertical misalignment", 3, (0.51, 0.63), (1.78, 1.9), "mm")):
        rows = (y == 0) | (y == c)
        tasks[name] = {"rows": rows, "label": (y == c).astype(int), "size": np.where(y == c, sev, 0.0),
                       "small": small, "large": large, "sizes": tuple(float(v) for v in np.unique(sev[y == c])),
                       "unit": unit}
    regimes = {"same speeds": [(AT.USE & (fold == 1 - f), AT.USE & (fold == f)) for f in (0, 1)],
               "slow -> fast": [(a & AT.USE, b & AT.USE) for a, b in [AT.SPLITS["slow to fast"]]],
               "fast -> slow": [(a & AT.USE, b & AT.USE) for a, b in [AT.SPLITS["fast to slow"]]]}
    resid = BL.RIGS["MAFAULDA"]["resid"]                          # attempts.healthy_curve, leave-one-out on the run-up
    return {"n": n, "s": AT.LS, "ref": AT.REF, "healthy": y == 0, "fold": fold, "folder": folder,
            "rpm": 60 * AT.hz, "models": ZO.MODELS, "tasks": tasks, "regimes": regimes, "base": base,
            "X": {"raw": base, "runup": resid, "pca": SH.pca_project(base, AT.REF)[0], "coral": base},
            "resid_loo": resid}


FH_GMM = [0.0, 45.9, 60.7, 75.5, 152.1]                           # fhdata.js unbalance_gmm, configurations 0-4


def _fh():
    n = FH.n
    gmm = np.array(FH_GMM)[FH.cls]                                # (n,) g mm; 0 for healthy
    base = FH.RAW["hertz bands"]                                  # (n, 60)
    tasks = {"unbalance": {"rows": np.ones(n, bool), "label": (FH.cls > 0).astype(int), "size": gmm,
                           "small": (45.9, 60.7), "large": (75.5, 152.1), "sizes": (45.9, 60.7, 75.5, 152.1),
                           "unit": "g mm"}}
    regimes = {"same speeds": [FH.SPLITS["dev -> eval"]], "slow -> fast": [FH.SPLITS["dev slow -> eval fast"]],
               "fast -> slow": [FH.SPLITS["dev fast -> eval slow"]]}
    resid_loo = base - BL.kernel_curve(base, FH.LS, FH.REF, loo=True)   # equals fh_study's off the run-up
    return {"n": n, "s": FH.LS, "ref": FH.REF, "healthy": FH.cls == 0, "rpm": FH.rpm, "models": FH.MODELS,
            "tasks": tasks, "regimes": regimes, "base": base,
            "X": {"raw": base, "runup": FH.RECIPES["hertz bands - run-up"], "pca": SH.pca_project(base, FH.REF)[0],
                  "coral": base},
            "resid_loo": resid_loo}


RIGS = {"MAFAULDA": _mf(), "Fraunhofer": _fh()}


def members(T, G):
    """Sizes in training / test group G of task spec T."""
    if G in ("small", "large"):
        return T[G]
    if G == "all":
        return T["sizes"]
    return (float(G[1:]),)                                        # "=6" -> (6.0,)


def in_group(size, grp):
    return np.isclose(size[:, None], np.asarray(grp, float)[None, :]).any(1)


def rows_for(rig, task, regime, fold, G, T=None):
    """Training mask a and test mask b (n,) for one fold-unit. T=None: every candidate test row (all sizes)."""
    R = RIGS[rig]
    S = R["tasks"][task]
    a0, b0 = R["regimes"][regime][fold]
    a = a0 & S["rows"] & (R["healthy"] | in_group(S["size"], members(S, G)))
    b = b0 & S["rows"]
    if T is not None:
        b = b & (R["healthy"] | in_group(S["size"], members(S, T)))
    return a, b


# ----------------------------------------------------------------------------- the novelty detector (from scratch)

def novelty(R):
    """Healthy-only detectors. -> {"novelty": (score (n,), threshold), "novelty_plain": (...)}"""
    out = {}
    ref = R["ref"]
    Xb = R["base"]                                                # (n, d)
    m = int(ref.sum())
    mu = Xb[ref].mean(0)                                          # (d,)
    plain = Xb - mu                                               # (n, d)
    plain[ref] = (Xb[ref] - mu) * m / (m - 1)                     # leave-one-out: x_i - mean of the other m - 1
    for name, r in (("novelty", R["resid_loo"]), ("novelty_plain", plain)):
        sd = r[ref].std(0) + 1e-9                                 # (d,) the run-up's own residual spread
        score = ((r / sd) ** 2).mean(1)                           # (n,)
        out[name] = (score, float(np.quantile(score[ref], NOVELTY_Q)))
    return out


NOV = {rig: novelty(R) for rig, R in RIGS.items()}


# ----------------------------------------------------------------------------- one job: seven models on one fold-unit

def bias(X):
    return np.c_[np.ones(len(X)), X]


def job(key):
    """key = (rig, task, regime, fold, G, recipe, T) -> (key, P (7, |b|), b indices, logistic score (|b|,) or None)."""
    rig, task, regime, fold, G, recipe, T = key
    R = RIGS[rig]
    a, b = rows_for(rig, task, regime, fold, G, T or None)
    assert not (a & b).any(), key                                 # no test row is a training row
    assert not (b & R["ref"]).any(), key                          # run-up rows are never scored
    lab = R["tasks"][task]["label"]
    X = R["X"][recipe]
    if recipe == "coral":
        A, B = BL.zself(X[a]), BL.zself(X[b])                     # (|a|, d) (|b|, d) each domain on its own
        A = BL.coral(A, B)
    else:
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-12                # training rows only
        A, B = (X[a] - mu) / sd, (X[b] - mu) / sd
    P = np.stack([np.asarray(m(A, lab[a], B)).astype(int) for m in R["models"].values()])   # (7, |b|)
    lr = None
    if recipe != "coral":
        lr = bias(B) @ logreg.fit_newton(bias(A), lab[a], ridge=1e-3)                       # (|b|,) linear score
    return key, P, np.flatnonzero(b), lr


def all_keys():
    keys = []
    for rig, R in RIGS.items():
        for task, S in R["tasks"].items():
            singles = [f"={v:g}" for v in S["sizes"]]
            for regime, units in R["regimes"].items():
                for f in range(len(units)):
                    for G in GROUPS + singles:
                        for rc in ("raw", "runup", "pca"):
                            keys.append((rig, task, regime, f, G, rc, ""))
                    for G in GROUPS:
                        for T in ("small", "large"):
                            keys.append((rig, task, regime, f, G, "coral", T))
    return keys


# ----------------------------------------------------------------------------- scoring

def bal(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def auroc(s0, s1):
    """P(a fault row scores above a healthy row), ties half (attempts.auc)."""
    d = np.asarray(s1)[:, None] - np.asarray(s0)[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def clusters(rig, idx, kind):
    if rig == "MAFAULDA" and kind == "run":
        return np.arange(len(idx))                                # each run is its own recording
    return SH.blocks_for(rig, idx)


def boot_design(t, clus, rng):
    """Per class: multinomial counts over its clusters (N_BOOT, nb_c) and the (nb_c, m_c) membership matrix."""
    out = []
    for c in np.unique(t):
        ix = np.flatnonzero(t == c)
        bl = np.unique(clus[ix], return_inverse=True)[1]
        nb = bl.max() + 1
        Mem = np.zeros((nb, len(ix)))
        Mem[bl, np.arange(len(ix))] = 1
        W = rng.multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT).astype(float)   # (B, nb)
        out.append((ix, W, Mem))
    return out


def boot_recalls(hit, design):
    """(B, n_class, k) per-class recall of each model on each draw. hit (m, k)."""
    return np.stack([(W @ (Mem @ hit[ix])) / (W @ Mem.sum(1))[:, None] for ix, W, Mem in design], 1)


def ci(v):
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


class Store:
    """Predictions of every job, merged into full-length (k, n) arrays per (rig, task, regime, G, recipe, T)."""

    def __init__(self, results):
        self.P, self.L = {}, {}
        for key, P, idx, lr in results:
            rig, task, regime, f, G, recipe, T = key
            k = (rig, task, regime, G, recipe, T)
            if k not in self.P:
                self.P[k] = np.full((P.shape[0], RIGS[rig]["n"]), -1)
            assert (self.P[k][:, idx] == -1).all(), key           # every row scored by one fold only
            self.P[k][:, idx] = P
            if lr is not None:
                self.L.setdefault(k, {})[f] = (idx, lr)

    def pred(self, rig, task, regime, G, recipe, T=""):
        if recipe in ("novelty", "novelty_plain"):
            sc, thr = NOV[rig][recipe]
            return (sc > thr).astype(int)[None, :]                # (1, n): one detector, same for every G
        return self.P[(rig, task, regime, G, recipe, T if recipe == "coral" else "")]


def per_size_recall(P, size, sizes, b):
    """{size: median over models of the share called faulty} on test rows b, plus healthy recall."""
    out = {f"{v:g}": round(float(np.median((P[:, b & np.isclose(size, v)] == 1).mean(1))), 4) for v in sizes
           if (b & np.isclose(size, v)).any()}
    return out


def score_cells(st):
    """Every (rig, task, regime, test group) cell: balanced accuracy and recalls for every recipe x training group,
    bootstrap intervals, paired differences."""
    cells, seed = {}, 0
    for rig, R in RIGS.items():
        for task, S in R["tasks"].items():
            lab, size = S["label"], S["size"]
            for regime, units in R["regimes"].items():
                b_all = np.zeros(R["n"], bool)
                for f in range(len(units)):
                    b_all |= rows_for(rig, task, regime, f, "all")[1]
                for T in ("small", "large"):
                    seed += 1
                    b = b_all & (R["healthy"] | in_group(size, members(S, T)))
                    idx = np.flatnonzero(b)
                    t, sz = lab[idx], size[idx]
                    rng = np.random.default_rng([SEED, seed])
                    clus = clusters(rig, idx, "run")
                    des = boot_design(t, clus, rng)
                    des_blk = boot_design(t, clusters(rig, idx, "block"), rng) if rig == "MAFAULDA" else None
                    size_des = {}                                 # per-size recall draws: clusters within the size
                    for v in members(S, T):
                        m = np.flatnonzero(np.isclose(sz, v))
                        size_des[v] = (m, boot_design(np.zeros(len(m), int), clus[m], rng)[0])
                    out = {"n_healthy": int((t == 0).sum()), "n_fault": int((t == 1).sum()),
                           "n_clusters": [int(len(np.unique(clus[t == c]))) for c in (0, 1)],
                           "test_sizes": list(members(S, T)), "by": {}}
                    draws = {}
                    for rc in RECIPES:
                        out["by"][rc] = {}
                        for G in GROUPS:
                            P = st.pred(rig, task, regime, G, rc, T)[:, idx]          # (k, m)
                            assert (P >= 0).all()
                            hit = (P == t[None, :]).T.astype(float)                   # (m, k)
                            rec = boot_recalls(hit, des)                              # (B, 2, k)
                            med = np.median(rec.mean(1), 1)                           # (B,) median-of-k balanced acc
                            draws[(rc, G)] = med
                            accs = [bal(p, t) for p in P]
                            c = {"acc": [round(v, 4) for v in accs], "median": round(float(np.median(accs)), 4),
                                 "min": round(min(accs), 4), "max": round(max(accs), 4), "ci": ci(med),
                                 "healthy_recall": round(float(np.median((P[:, t == 0] == 0).mean(1))), 4),
                                 "fault_recall": round(float(np.median((P[:, t == 1] == 1).mean(1))), 4),
                                 "size_recall": {}}
                            if des_blk is not None:
                                c["ci_block"] = ci(np.median(boot_recalls(hit, des_blk).mean(1), 1))
                            for v, (m, (ix, W, Mem)) in size_des.items():
                                hv = (P[:, m] == 1).T.astype(float)                   # (m_v, k)
                                rv = np.median((W @ (Mem @ hv)) / (W @ Mem.sum(1))[:, None], 1)
                                c["size_recall"][f"{v:g}"] = {
                                    "median": round(float(np.median(hv.mean(0))), 4), "ci": ci(rv)}
                            out["by"][rc][G] = c
                    matched = T                                    # G = T is the matched control
                    shifted = "large" if T == "small" else "small"
                    for rc in RECIPES:
                        for G in GROUPS:
                            c = out["by"][rc][G]
                            if G != matched and rc not in ("novelty", "novelty_plain"):
                                d = draws[(rc, G)] - draws[(rc, matched)]
                                c["minus_matched"] = {"diff": round(c["median"] - out["by"][rc][matched]["median"], 4),
                                                      "ci": ci(d), "p": SH.boot_p(d)}
                            if rc != "raw":
                                d = draws[(rc, G)] - draws[("raw", G)]
                                c["minus_raw"] = {"diff": round(c["median"] - out["by"]["raw"][G]["median"], 4),
                                                  "ci": ci(d), "p": SH.boot_p(d)}
                            if rc == "novelty":
                                for r2 in ("runup", "pca"):
                                    d = draws[("novelty", G)] - draws[(r2, G)]
                                    c[f"minus_{r2}"] = {"diff": round(c["median"] - out["by"][r2][G]["median"], 4),
                                                        "ci": ci(d), "p": SH.boot_p(d)}
                    out["matched"], out["shifted"] = matched, shifted
                    out["direction"] = f"{shifted} -> {T}"
                    cells[f"{rig}|{task}|{regime}|{T}"] = out
    return cells


def size_tables(st):
    """Per-size recall on every candidate test row (all sizes, including those in neither group) for every training
    group, the single-size transfer matrix, and the logistic-score AUROC per size."""
    out = {}
    for rig, R in RIGS.items():
        for task, S in R["tasks"].items():
            lab, size = S["label"], S["size"]
            for regime, units in R["regimes"].items():
                b_all = np.zeros(R["n"], bool)
                for f in range(len(units)):
                    b_all |= rows_for(rig, task, regime, f, "all")[1]
                h = b_all & R["healthy"]
                singles = [f"={v:g}" for v in S["sizes"]]
                tab = {"sizes": list(S["sizes"]), "recall": {}, "healthy_recall": {}, "lr_auroc": {},
                       "novelty_auroc": {}, "matrix": {}}
                for rc in ("raw", "runup", "pca", "novelty", "novelty_plain"):
                    tab["recall"][rc], tab["healthy_recall"][rc] = {}, {}
                    for G in (GROUPS + singles if rc in ("raw", "runup", "pca") else ["all"]):
                        P = st.pred(rig, task, regime, G, rc)
                        tab["recall"][rc][G] = per_size_recall(P, size, S["sizes"], b_all)
                        tab["healthy_recall"][rc][G] = round(float(np.median((P[:, h] == 0).mean(1))), 4)
                    if rc in ("raw", "runup", "pca"):
                        tab["matrix"][rc] = [[tab["recall"][rc][f"={u:g}"].get(f"{v:g}") for v in S["sizes"]]
                                             for u in S["sizes"]]
                        tab["lr_auroc"][rc] = {}
                        for G in GROUPS:
                            per = {}
                            for f, (idx, sc) in st.L[(rig, task, regime, G, rc, "")].items():
                                full = np.full(R["n"], np.nan)
                                full[idx] = sc
                                bf = np.zeros(R["n"], bool)
                                bf[idx] = True
                                for v in S["sizes"]:
                                    mv = bf & np.isclose(size, v)
                                    if mv.any():
                                        per.setdefault(f"{v:g}", []).append(auroc(full[bf & R["healthy"]], full[mv]))
                            tab["lr_auroc"][rc][G] = {k: round(float(np.mean(v)), 4) for k, v in per.items()}
                for rc in ("novelty", "novelty_plain"):
                    sc = NOV[rig][rc][0]
                    tab["novelty_auroc"][rc] = {f"{v:g}": round(auroc(sc[h], sc[b_all & np.isclose(size, v)]), 4)
                                                for v in S["sizes"] if (b_all & np.isclose(size, v)).any()}
                tab["n_healthy"] = int(h.sum())
                tab["n_by_size"] = {f"{v:g}": int((b_all & np.isclose(size, v)).sum()) for v in S["sizes"]}
                out[f"{rig}|{task}|{regime}"] = tab
    return out


# ----------------------------------------------------------------------------- checks

def _js(name):
    return json.loads((HERE.parent / name).read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))


def checks():
    out = {}
    mf, fh = RIGS["MAFAULDA"], RIGS["Fraunhofer"]
    # 1. the leave-one-out smoother is the published one
    off = ~FH.REF
    out["fh_curve_vs_fh_study"] = float(np.abs(fh["resid_loo"][off] - FH.RECIPES["hertz bands - run-up"][off]).max())
    out["mf_curve_vs_attempts"] = float(np.abs(
        (mf["base"] - BL.kernel_curve(mf["base"], AT.LS, AT.REF, loo=True)) - mf["resid_loo"]).max())
    # 2. the novelty detector reproduces attempts.py's healthy-only detector AUROCs (hertz bands)
    pub = _js("attemptdata.js")["detector"]["hertz bands"]
    mine = {}
    for rc, pk in (("novelty", "ref"), ("novelty_plain", "plain")):
        sc = NOV["MAFAULDA"][rc][0]
        mine[pk] = [round(auroc(sc[AT.USE & (AT.y == 0)], sc[AT.USE & (AT.y == c)]), 4) for c in range(1, 6)]
    out["novelty_auroc_vs_attempts"] = {"mine": mine, "published": pub,
                                        "max_abs_diff": max(abs(a - b) for k in mine for a, b in zip(mine[k], pub[k]))}
    # 3. toy: the 95th-percentile rule on Gaussian healthy rows gives about 5% false alarms on fresh healthy rows
    rng = np.random.default_rng(SEED)
    fa = {}
    for m in (25, 161, 2000):
        rates = []
        for _ in range(400 if m < 2000 else 20):
            Xr, Xt = rng.normal(size=(m, 20)), rng.normal(size=(500, 20))       # (m, 20) (500, 20)
            sd = Xr.std(0)
            s_r, s_t = ((Xr / sd) ** 2).mean(1), ((Xt / sd) ** 2).mean(1)
            rates.append(float((s_t > np.quantile(s_r, NOVELTY_Q)).mean()))
        fa[str(m)] = round(float(np.mean(rates)), 4)
    out["toy_false_alarm_rate"] = fa
    # toy with a known answer for the size effect: 1-D, healthy N(0,1), faults N(mu,1). A logistic regression trained on
    # healthy vs mu = 6 puts its boundary near 3 (the midpoint, equal priors and variances); a fault at mu = 1.5 is then
    # caught with probability P(N(1.5,1) > ~3) ~ 0.07, against ~0.77 for one trained on mu = 1.5 itself (boundary 0.75).
    xh, xl, xs = rng.normal(0, 1, 2000), rng.normal(6, 1, 2000), rng.normal(1.5, 1, 2000)
    A = np.r_[xh, xl][:, None]
    w = logreg.fit_newton(bias(A), np.r_[np.zeros(2000), np.ones(2000)].astype(int), ridge=1e-3)
    w2 = logreg.fit_newton(bias(np.r_[xh, xs][:, None]), np.r_[np.zeros(2000), np.ones(2000)].astype(int), ridge=1e-3)
    out["toy_size_shift"] = {"boundary_trained_large": round(float(-w[0] / w[1]), 3),
                             "recall_small_trained_large": round(float((bias(xs[:, None]) @ w > 0).mean()), 3),
                             "boundary_trained_small": round(float(-w2[0] / w2[1]), 3),
                             "recall_small_trained_small": round(float((bias(xs[:, None]) @ w2 > 0).mean()), 3)}
    # 4. sklearn as a reference oracle ONLY: balanced accuracy and AUROC
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    p, t = rng.integers(0, 2, 300), rng.integers(0, 2, 300)
    s0, s1 = rng.normal(size=80), rng.normal(0.7, 1, size=50)
    s1[:5] = s0[:5]                                               # ties
    out["oracle_bal_acc"] = abs(bal(p, t) - balanced_accuracy_score(t, p))
    out["oracle_auroc"] = abs(auroc(s0, s1) - roc_auc_score(np.r_[np.zeros(80), np.ones(50)], np.r_[s0, s1]))
    # 5. folds: every scored MAFAULDA run in exactly one fold; per folder the folds differ by at most one run and both
    #    span the folder's speed range
    fo = mf["fold"]
    out["folds_cover_use_once"] = bool(((fo >= 0) == AT.USE).all())
    worst_n, worst_span = 0, 0.0
    for fd in np.unique(mf["folder"][AT.y <= 3]):                 # the folders used here: healthy, imbalance, misalignment
        m = (mf["folder"] == fd) & AT.USE
        c0, c1 = m & (fo == 0), m & (fo == 1)
        worst_n = max(worst_n, abs(int(c0.sum()) - int(c1.sum())))
        for c in (c0, c1):
            worst_span = max(worst_span, float(abs(mf["rpm"][c].min() - mf["rpm"][m].min())),
                             float(abs(mf["rpm"][c].max() - mf["rpm"][m].max())))
    out["fold_size_gap_max"] = worst_n
    out["fold_speed_range_gap_max_rpm"] = round(worst_span, 1)
    # 6. no unit's test rows touch its training rows (also asserted in every job), and healthy test runs are never
    #    training runs under any training group
    leak = 0
    for rig, R in RIGS.items():
        for task in R["tasks"]:
            for regime, units in R["regimes"].items():
                for f in range(len(units)):
                    for G in GROUPS:
                        a, b = rows_for(rig, task, regime, f, G)
                        leak += int((a & b).sum()) + int((b & R["ref"]).sum())
    out["train_test_overlap_rows"] = leak
    # 7. clusters: every scored row in exactly one cluster (the cluster id is a function of the row)
    idx = np.flatnonzero(rows_for("Fraunhofer", "unbalance", "same speeds", 0, "all")[1])
    blk = SH.blocks_for("Fraunhofer", idx)
    out["fh_blocks"] = {"rows": int(len(idx)), "blocks": int(len(np.unique(blk))),
                        "max_rows_per_block": int(np.bincount(blk).max())}
    return out


def reproduce(st):
    """Train on every size, test on every size: the published raw and minus-run-up cells, model by model."""
    rows = []
    F = _js("fhdata.js")["results"]["detect"]
    fh_split = {"same speeds": "dev -> eval", "slow -> fast": "dev slow -> eval fast",
                "fast -> slow": "dev fast -> eval slow"}
    lab = RIGS["Fraunhofer"]["tasks"]["unbalance"]["label"]
    for regime, sp in fh_split.items():
        b = rows_for("Fraunhofer", "unbalance", regime, 0, "all")[1]
        for rc, pub in (("raw", "hertz bands"), ("runup", "hertz bands - run-up")):
            P = st.pred("Fraunhofer", "unbalance", regime, "all", rc)[:, b]
            rows.append({"rig": "Fraunhofer", "regime": regime, "recipe": rc, "against": "fhdata.js",
                         "mine": [round(bal(p, lab[b]), 4) for p in P], "published": list(F[pub][sp]["acc"].values())})
    B = _js("baselinedata.js")["results"]["MAFAULDA"]["imbalance"]
    A3 = _js("attemptdata.js")["attempt3"]["imbalance"]["hertz bands"]
    lab = RIGS["MAFAULDA"]["tasks"]["imbalance"]["label"]
    for regime, asp in (("slow -> fast", "slow to fast"), ("fast -> slow", "fast to slow")):
        b = rows_for("MAFAULDA", "imbalance", regime, 0, "all")[1]
        for rc, bk, ak in (("raw", "raw", "raw"), ("runup", "runup", "ref")):
            P = st.pred("MAFAULDA", "imbalance", regime, "all", rc)[:, b]
            mine = [round(bal(p, lab[b]), 4) for p in P]
            rows.append({"rig": "MAFAULDA", "regime": regime, "recipe": rc, "against": "baselinedata.js",
                         "mine": mine, "published": B[regime][bk]["acc"]})
            rows.append({"rig": "MAFAULDA", "regime": regime, "recipe": rc, "against": "attemptdata.js",
                         "mine": mine, "published": list(A3[asp][ak].values())})
    for r in rows:
        r["max_abs_diff"] = round(float(np.abs(np.array(r["mine"]) - np.array(r["published"])).max()), 4)
    return rows


def holm_family(cells):
    fam = []
    for rig, task in HEADLINE:
        for T in ("small", "large"):
            c = cells[f"{rig}|{task}|same speeds|{T}"]
            sh = c["shifted"]
            for rc in ("raw", "runup", "pca", "coral"):
                fam.append((f"{rig}|{task}|{c['direction']}|{rc}: shifted - matched", c["by"][rc][sh]["minus_matched"]))
            for rc in ("runup", "pca", "coral", "novelty"):
                fam.append((f"{rig}|{task}|{c['direction']}|{rc} - raw (shifted)", c["by"][rc][sh]["minus_raw"]))
    adj = SH.holm([d["p"] for _, d in fam])
    return [{"comparison": nm, "diff": d["diff"], "ci": d["ci"], "p": round(d["p"], 5), "p_holm": round(float(q), 5),
             "significant": bool(q < 0.05)} for (nm, d), q in zip(fam, adj)]


# ----------------------------------------------------------------------------- main

def main():
    t0 = time.time()
    ck = checks()
    print(f"{time.time() - t0:5.0f}s  checks {json.dumps(ck)}", flush=True)
    keys = all_keys()
    results = []
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(job, keys, chunksize=4), 1):
            results.append(res)
            if i % 100 == 0 or i == len(keys):
                print(f"{time.time() - t0:5.0f}s  {i}/{len(keys)} jobs", flush=True)
    t_fit = time.time() - t0
    st = Store(results)
    rep = reproduce(st)
    cells = score_cells(st)
    sizes = size_tables(st)
    holm = holm_family(cells)
    out = {"recipes": RECIPES, "groups": GROUPS, "regimes": REGIMES, "regime_label": REGIME_LABEL,
           "headline": [list(h) for h in HEADLINE], "models": {"MAFAULDA": list(ZO.MODELS), "Fraunhofer": list(FH.MODELS)},
           "tasks": {rig: {task: {"small": list(S["small"]), "large": list(S["large"]), "sizes": list(S["sizes"]),
                                  "unit": S["unit"]} for task, S in R["tasks"].items()} for rig, R in RIGS.items()},
           "novelty": {rig: {rc: {"threshold": round(v[1], 4),
                                  "runup_rows_flagged": round(float((v[0][RIGS[rig]["ref"]] > v[1]).mean()), 4)}
                             for rc, v in NOV[rig].items()} for rig in RIGS},
           "pca_k": {rig: SH.pca_project(R["base"], R["ref"])[1] for rig, R in RIGS.items()},
           "n_boot": N_BOOT, "cells": cells, "sizes": sizes, "holm": holm, "checks": ck, "reproduce": rep,
           "n_jobs": len(keys), "seconds_fit": round(t_fit), "seconds": round(time.time() - t0)}
    (HERE.parent / "severitydata.js").write_text("window.SEVERITY = " + json.dumps(out) + ";\n", encoding="utf-8")

    print("\nreproduction (train every size, test every size), max |mine - published| over the seven models:")
    for r in rep:
        print(f"  {r['rig']:10} {r['regime']:13} {r['recipe']:6} vs {r['against']:16} {r['max_abs_diff']:.4f}")
    for key, c in cells.items():
        print(f"\n== {key}  ({c['direction']}; test {c['n_healthy']} healthy, {c['n_fault']} faulty)"
              f"   bal acc median [95% CI] (min-max) | healthy rec, fault rec")
        for rc in RECIPES:
            line = f"  {rc:14}"
            for G in GROUPS:
                v = c["by"][rc][G]
                tag = "M" if G == c["matched"] else "S" if G == c["shifted"] else "A"
                line += (f"  {tag} {v['median']:.2f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}] ({v['min']:.2f}-{v['max']:.2f})"
                         f" h{v['healthy_recall']:.2f} f{v['fault_recall']:.2f}")
                if rc in ("novelty", "novelty_plain"):
                    break
            print(line)
        print("  per-size fault recall (shifted / matched):  " + "  ".join(
            f"{rc}: " + " ".join(f"{s} {c['by'][rc][c['shifted']]['size_recall'][s]['median']:.2f}/"
                                 f"{c['by'][rc][c['matched']]['size_recall'][s]['median']:.2f}"
                                 for s in c["by"][rc][c["matched"]]["size_recall"])
            for rc in ("raw", "runup", "pca", "novelty")))
    print("\nHolm family:")
    for h in holm:
        print(f"  {h['comparison']:70} {h['diff']:+.3f} [{h['ci'][0]:+.3f},{h['ci'][1]:+.3f}] p {h['p']:.4f}"
              f" holm {h['p_holm']:.4f} {'*' if h['significant'] else ''}")
    print(f"\nwrote severitydata.js in {time.time() - t0:.0f}s ({len(keys)} jobs, model fitting {t_fit:.0f}s)")


if __name__ == "__main__":
    main()
