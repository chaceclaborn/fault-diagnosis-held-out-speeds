"""Open-set check: when a fault type that was never in training shows up, does the classifier say "something new",
or does it confidently call it one of the known classes? And does the speed shortcut make that worse?

Run:  .venv/Scripts/python.exe Project/vibration/openset_study.py
Reads Project/data/features_all.npz (through faults / attempts) and Project/data/ottawa_features.npz (through
ottawa_study); the PCA projection and the MAFAULDA blocks come from baselines_shm. Writes Project/opensetdata.js
(window.OPENSET). Changes no existing script and no existing *data.js.

PRE-REGISTRATION (written 2026-11-14, before any test row was scored by this script. Nothing below is tuned on a test
split. Every threshold comes from training-domain rows only.)

  Question. The talk's opening question includes "fault types it never saw in training". Every earlier experiment
  scored closed-set classification. Here one fault type is withheld from training at a time, and four novelty scores
  are asked to separate it from the known classes, with raw and healthy-run-up-referenced features, at the same
  speeds and at held-out speeds.

  Leave one fault type out.
    MAFAULDA (faults.py's six conditions: healthy, imbalance, horizontal misalignment, vertical misalignment,
    underhang bearing, overhang bearing). Hold out each of the five fault types in turn. Healthy is never held out:
    it is the reference.
    Ottawa (H, I inner race, O outer race, B ball, C combined). Hold out I, O, B, C in turn.
    The classifier trains on healthy plus the remaining fault types. The held-out type's training-side rows are
    dropped. Test rows = every test row of the split: the known classes (healthy included) and the held-out type.
  Regimes.
    MAFAULDA same speeds         stratified 70/30 shuffle by run over the runs that are not the run-up
                                 (attempts.USE), per class, seed 6630 (faults.splits' rule, restricted to USE).
    MAFAULDA slow -> fast,       attempts.SPLITS at the median speed (2,165 RPM), USE rows only.
             fast -> slow
    Ottawa same speeds           ottawa_study's "held-out trial": train on two trials, test on the third, all speeds,
                                 3 folds pooled. Same speed range, new recordings.
    Ottawa slow -> fast,         ottawa_study's held-out-trial speed splits at 20.3 Hz, 3 folds pooled.
           fast -> slow
    The MAFAULDA run-up is attempts.REF (every other healthy run by speed, 25 runs). Each Ottawa fold's run-up is that
    fold's own (ottawa_study.FOLDS, from the training trials). Run-up rows are never scored.
  Recipes (base = hertz bands: 120 on MAFAULDA, 30 on Ottawa).
    raw          hertz bands.
    runup        minus healthy run-up (attempts.healthy_curve / ottawa_study.healthy_curve, 0.04 decades).
    pca          PCA projection on the run-up (baselines_shm.pca_project: run-up standardization, top PCs to 90% of
                 the run-up's variance removed). Needs no speed reading.
    raw+runup    control: raw, with the run-up rows added to training as healthy (the same data, no subtraction).
    dc           control: accelerometer DC offsets (MAFAULDA 6 channels as attempts.py, Ottawa 1). No vibration, so
                 whatever it flags as new is the recording session, not the fault.
    Every recipe is z-scored with the statistics of the rows its model is fit on.
  Classifier: multinomial logistic regression (softmax), from scratch. L2 lambda = 1e-3 on the weights (the project's
    logistic ridge) and 1e-8 on the biases (makes the Hessian positive definite; negligible). Newton's method with
    backtracking, to a gradient max-norm below 1e-8.
  Novelty scores (higher = more novel).
    msp    1 - max softmax probability, ranked through log(1 - p_max) = logsumexp(other logits) - logsumexp(all
           logits): the same order, without ties at saturation.
    maha   min over the known classes of the squared Mahalanobis distance to the class mean. Shared within-class
           covariance with baselines_shm's ridge rule: Sigma + 0.1 (tr Sigma / d) I.
    hdist  the healthy reference's z^2 score: mean over features of (r / sd)^2, as the attempts.py / ottawa_study
           detectors. runup: r = the run-up residual, sd from the run-up rows' residuals. pca: r = the projection
           residual, sd from the run-up rows'. raw, raw+runup, dc: r = x - the mean of the healthy rows the model is
           fit on, sd from the same rows. Uses no fault labels.
    conf   class-conditional (Mondrian-by-class) conformal. Nonconformity of x for class k = its squared Mahalanobis
           distance to class k's mean (as maha). p_k(x) from class k's calibration rows. Score = 1 - max_k p_k(x).
           Flag "unknown" when no known class has p_k(x) > alpha.
  Calibration: 5-fold cross-conformal on the TRAINING rows only (Vovk 2015). Training rows go into 5 folds,
    stratified by class: by run on MAFAULDA (each run is its own 4.9 s recording), by whole recording on Ottawa.
    For fold f, every score is refit on the other four folds and evaluated on fold f's rows (calibration) and on the
    test rows. Marginal p-value of a scalar score s:
        p(x) = (#{i: s_f(i)(x_i) > s_f(i)(x)} + u (#{i: s_f(i)(x_i) = s_f(i)(x)} + 1)) / (n + 1),
    i over every training row, f(i) its fold, u ~ U(0, 1) seeded. Class-conditional: the same over class k's rows
    (n -> n_k). These smoothed p-values (Vovk, Gammerman & Shafer 2005) are exactly valid under exchangeability and
    are not floored at 1/(n_k + 1). MAFAULDA has 12-17 healthy training runs, below the 19 a deterministic p-value
    needs to reach 0.05, so the deterministic version (#{>=} + 1) / (n_k + 1) could never flag there; it is stored as
    a check. Flag "unknown" at alpha = 0.05: msp, maha, hdist when p(x) <= alpha; conf when max_k p_k(x) <= alpha.
    AUROC uses the scores of the model fit on all training rows (msp, maha, hdist) and the smoothed cross-conformal
    p-values (conf).
  Metrics per (rig, regime, recipe, held-out type, score).
    auroc     known test rows (every known class, healthy included) vs unknown test rows. Ottawa: the mean of the
              three folds' AUROCs (each fold has its own models, so scores are compared within a fold only).
    auroc_h   healthy test rows vs unknown test rows: would the new fault at least not pass as healthy.
    det       share of unknown test rows flagged at alpha = 0.05.
    fu        share of known test rows flagged ("false unknown"). Nominal 5% only if test rows are exchangeable with
              training rows, which held-out speed breaks on purpose.
    Classifier (softmax fit on all training rows): where the unknown rows go (share per known class); share with
    p_max > 0.9 ("confident"); median p_max on unknown and on known rows; silent misses = unknown rows called healthy
    and not flagged, per score; balanced accuracy on known test rows; conformal miscoverage on known rows (share
    whose own class's p-value is <= alpha).
  Summaries: mean over held-out types per (rig, regime, recipe, score). "Held-out speed" = the mean of the two
    directions. Paired differences runup - raw and pca - raw on the same draws.
  Bootstrap: 2,000 draws per (rig, regime), shared by every recipe, score and held-out type, so differences are
    paired. Clusters are resampled with replacement within (class, fold): MAFAULDA = runs, Ottawa = whole
    recordings. MAFAULDA secondary: blocks of 5 consecutive-speed runs of one fault-severity folder
    (baselines_shm.blocks_for). 95% percentile intervals. Seeds: default_rng([6630, rig, regime]).
  Hypotheses, written before scoring: (H1) under held-out speed, runup and pca give a higher mean AUROC than raw for
    maha and conf; (H2) the runup - raw gap is larger under held-out speed than under same speeds; (H3) msp is the
    weakest score. Nothing is dropped if they fail.
  Reporting added after the first run (2026-11-14; no choice changed, every per-cell number identical): the summary
    block also averages auroc_h, silent misses and the classifier-confidence metrics over held-out types, and keeps
    per-type AUROCs for the same-speed view as well as the held-out-speed view (for the figure).
  Not run: the GP-reference z score (calibration.py found the GP no better than the kernel line on MAFAULDA and its
    sigma useless as a threshold), and the seven-model ensemble (only a probabilistic classifier gives an MSP).

Derivation (softmax regression). X1 (n, D) = [1, z], W (D, K), F = X1 W (n, K), P = softmax(F) row-wise,
  Y (n, K) one-hot.
  Loss  L(W) = -(1/n) sum_i log P[i, y_i] + (lam/2) ||W[1:]||^2 + (lam_b/2) ||W[0]||^2
  Grad  dL/dF[i,k] = (P[i,k] - Y[i,k]) / n  ->  dL/dW = X1^T (P - Y) / n + lam W[1:] (rows 1:) + lam_b W[0] (row 0)
  Hess  d2L/dW[a,k]dW[b,l] = (1/n) sum_i X1[i,a] X1[i,b] P[i,k] (delta_kl - P[i,l]) + reg[a] delta_ab delta_kl
  Newton: theta = vec(W^T) (class-major, index k D + a), step = H^-1 g, backtracking (Armijo, 1e-4).

Checks (stored under "checks"): softmax gradient and Hessian against central finite differences on a toy problem;
Newton's loss decreases monotonically; 20 points overfit; probabilities against sklearn LogisticRegression on a real
cell (sklearn as a reference oracle ONLY); Mahalanobis against an explicit inverse and scipy.spatial.distance (oracle
only); weighted AUROC against a brute-force pairwise count and sklearn.metrics.roc_auc_score (oracle only);
cross-conformal p-values against a brute-force loop; smoothed conformal p-values uniform on exchangeable toy data with
12 calibration rows, deterministic ones floored; the runup hdist reproduces the attemptdata.js / ottawadata.js
detector AUROCs.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json                                                       # noqa: E402
import sys                                                        # noqa: E402
import time                                                       # noqa: E402
from multiprocessing import Pool                                  # noqa: E402
from pathlib import Path                                          # noqa: E402

import numpy as np                                                # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import attempts as AT          # noqa: E402  MAFAULDA rows, run-up (REF), USE, speed splits, healthy_curve
import baselines_shm as SH     # noqa: E402  pca_project, blocks_for
import faults as FZ            # noqa: E402  class names, DC offsets
import ottawa_study as OT      # noqa: E402  Ottawa rows, folds, healthy_curve

SEED = 6630
ALPHA = 0.05
LAM, LAM_B = 1e-3, 1e-8
RIDGE = 0.10
N_FOLD = 5
N_BOOT = 2000
CONFIDENT = 0.9
WORKERS = 4                                                       # other experiments share this PC
SCORES = ["msp", "maha", "hdist", "conf"]
SCORE_NAMES = {"msp": "Max softmax probability", "maha": "Mahalanobis to nearest class",
               "hdist": "Healthy-reference distance", "conf": "Class-conditional conformal"}
RECIPES = ["raw", "runup", "pca", "raw+runup", "dc"]
RECIPE_NAMES = {"raw": "Raw hertz bands", "runup": "Minus healthy run-up", "pca": "PCA projection, run-up",
                "raw+runup": "Raw + run-up as training (control)", "dc": "DC offsets (session control)"}
REGIMES = ["same speeds", "slow -> fast", "fast -> slow"]


# ----------------------------------------------------------------------------- softmax regression (from scratch)

def bias(Z):
    return np.c_[np.ones(len(Z)), Z]                              # (n, D)


def lse(F):
    """Row-wise log-sum-exp, max subtracted first. F (n, K) -> (n,)."""
    m = F.max(1, keepdims=True)
    return m[:, 0] + np.log(np.exp(F - m).sum(1))


def softmax(F):
    E = np.exp(F - F.max(1, keepdims=True))                       # (n, K)
    return E / E.sum(1, keepdims=True)


def sm_loss(W, X1, Y, lam=LAM, lam_b=LAM_B):
    F = X1 @ W                                                    # (n, K)
    nll = float((lse(F) - (F * Y).sum(1)).mean())
    return nll + 0.5 * lam * float((W[1:] ** 2).sum()) + 0.5 * lam_b * float((W[0] ** 2).sum())


def sm_grad(W, X1, Y, lam=LAM, lam_b=LAM_B):
    G = X1.T @ (softmax(X1 @ W) - Y) / len(X1)                    # (D, K) = (D, n) @ (n, K)
    G[1:] += lam * W[1:]
    G[0] += lam_b * W[0]
    return G


def sm_hess(W, X1, lam=LAM, lam_b=LAM_B):
    """(K D, K D) Hessian in theta = vec(W^T) order (class-major)."""
    P = softmax(X1 @ W)                                           # (n, K)
    n, D = X1.shape
    K = P.shape[1]
    H = np.empty((K * D, K * D))
    for k in range(K):
        for l in range(k, K):
            w = P[:, k] * (float(k == l) - P[:, l]) / n           # (n,)
            B = (X1 * w[:, None]).T @ X1                          # (D, D)
            H[k * D:(k + 1) * D, l * D:(l + 1) * D] = B
            H[l * D:(l + 1) * D, k * D:(k + 1) * D] = B.T
    reg = np.full(D, lam)
    reg[0] = lam_b
    H[np.diag_indices(K * D)] += np.tile(reg, K)
    return H


def sm_fit(X1, y, K, W0=None, lam=LAM, lam_b=LAM_B, iters=200, tol=1e-8, record=False):
    """Newton with Armijo backtracking. X1 (n, D), y (n,) in 0..K-1 -> W (D, K)."""
    D = X1.shape[1]
    Y = np.eye(K)[y]                                              # (n, K)
    W = np.zeros((D, K)) if W0 is None else W0.copy()
    L = sm_loss(W, X1, Y, lam, lam_b)
    hist = [L]
    for _ in range(iters):
        G = sm_grad(W, X1, Y, lam, lam_b)                         # (D, K)
        if np.abs(G).max() < tol:
            break
        step = np.linalg.solve(sm_hess(W, X1, lam, lam_b), G.T.ravel()).reshape(K, D).T   # (D, K)
        dec, t = float((G * step).sum()), 1.0
        while True:
            Wn = W - t * step
            Ln = sm_loss(Wn, X1, Y, lam, lam_b)
            if Ln <= L - 1e-4 * t * dec or t < 1e-12:
                break
            t /= 2
        if Ln > L:                                                # no descent possible: at the optimum to precision
            break
        W, L = Wn, Ln
        hist.append(L)
    return (W, np.array(hist)) if record else W


# ----------------------------------------------------------------------------- Mahalanobis (from scratch)

def maha_fit(Z, y, K):
    """Class means (K, d) and L^-1 (d, d) with (Sigma + ridge)^-1 = L^-T L^-1, Sigma the pooled within-class
    covariance of Z (n, d)."""
    mu = np.stack([Z[y == k].mean(0) for k in range(K)])          # (K, d)
    R = Z - mu[y]                                                 # (n, d)
    S = R.T @ R / len(Z)                                          # (d, d)
    d = len(S)
    Sl = S + RIDGE * np.trace(S) / d * np.eye(d)
    return mu, np.linalg.inv(np.linalg.cholesky(Sl))              # (K, d), (d, d)


def maha_d2(model, Z):
    """(m, K) squared Mahalanobis distance of every row of Z (m, d) to every class mean."""
    mu, Li = model
    U = (Z[:, None, :] - mu[None, :, :]) @ Li.T                   # (m, K, d)
    return (U ** 2).sum(-1)


# ----------------------------------------------------------------------------- AUROC and conformal (from scratch)

def wauc(s_neg, s_pos, Wn, Wp):
    """Weighted AUROC, P(positive scores above negative), ties half. s_neg (m0,), s_pos (m1,), Wn (B, m0),
    Wp (B, m1) row weights -> (B,). Sort the negatives once; for each positive, the weight of negatives below it
    and tied with it comes from a cumulative sum."""
    o = np.argsort(s_neg, kind="stable")
    sn, Wn = s_neg[o], Wn[:, o]
    C = np.concatenate([np.zeros((len(Wn), 1)), np.cumsum(Wn, 1, dtype=np.float64)], 1)   # (B, m0 + 1)
    lo, hi = np.searchsorted(sn, s_pos, "left"), np.searchsorted(sn, s_pos, "right")       # (m1,)
    below, tie = C[:, lo], C[:, hi] - C[:, lo]                    # (B, m1)
    num = (Wp * (below + 0.5 * tie)).sum(1)
    return num / (Wn.sum(1, dtype=np.float64) * Wp.sum(1, dtype=np.float64))


def cc_counts(cal, test):
    """Cross-conformal counts. cal: list over folds of (n_f,) calibration scores under fold f's model; test: list
    over folds of (m,) test scores under fold f's model. -> (#greater, #equal), each (m,), summed over folds."""
    gt, eq = 0, 0
    for c, t in zip(cal, test):
        c = np.sort(c)
        lo, hi = np.searchsorted(c, t, "left"), np.searchsorted(c, t, "right")
        gt, eq = gt + (len(c) - hi), eq + (hi - lo)
    return np.asarray(gt), np.asarray(eq)


def pvals(gt, eq, n, u):
    """Smoothed and deterministic conformal p-values from cross-conformal counts."""
    return (gt + u * (eq + 1)) / (n + 1), (gt + eq + 1) / (n + 1)


# ----------------------------------------------------------------------------- the two rigs

def _mf():
    n, y = AT.n, AT.y
    rng = np.random.default_rng(SEED)
    tr = np.zeros(n, bool)
    for c in range(6):                                            # faults.splits' rule, restricted to USE
        idx = rng.permutation(np.flatnonzero(AT.USE & (y == c)))
        tr[idx[: int(round(0.7 * len(idx)))]] = True
    reg = {"same speeds": [(tr, AT.USE & ~tr, AT.REF)]}
    for k, (a, b) in AT.SPLITS.items():
        reg[k.replace(" to ", " -> ")] = [(a & AT.USE, b & AT.USE, AT.REF)]
    return {"n": n, "y": y, "classes": list(range(6)), "names": FZ.NAMES,
            "short": ["healthy", "imbalance", "horiz. misalign.", "vert. misalign.", "underhang brg.", "overhang brg."],
            "heldout": [1, 2, 3, 4, 5], "base": AT.RECIPES["hertz bands"], "dc": FZ.D["dc"][:, 1:7],
            "curve": AT.healthy_curve, "regimes": reg, "cluster": np.arange(n).astype(str),
            "rpm": 60 * AT.hz}


def _ot():
    reg = {"same speeds": OT.FOLDS["held-out trial"], "slow -> fast": OT.FOLDS["held-out trial, slow -> fast"],
           "fast -> slow": OT.FOLDS["held-out trial, fast -> slow"]}
    reg = {k: [(tr, te, OT.name == ru) for tr, te, ru in v] for k, v in reg.items()}
    return {"n": OT.n, "y": OT.cls, "classes": list(range(5)),
            "names": ["healthy", "inner race", "outer race", "ball", "combined"],
            "short": ["healthy (H)", "inner (I)", "outer (O)", "ball (B)", "combined (C)"],
            "heldout": [1, 2, 3, 4], "base": OT.FAMILIES["hertz bands"], "dc": OT.D["dc"][:, None].astype(float),
            "curve": OT.healthy_curve, "regimes": reg, "cluster": OT.name, "rpm": 60 * OT.speed,
            "runups": {k: [str(ru) for _, _, ru in OT.FOLDS[s]] for k, s in
                       (("same speeds", "held-out trial"), ("slow -> fast", "held-out trial, slow -> fast"),
                        ("fast -> slow", "held-out trial, fast -> slow"))}}


RIGS = {"MAFAULDA": _mf(), "Ottawa": _ot()}


def cv_folds(rig, regime):
    """(n,) cross-conformal fold of every training row and run-up row (-1 elsewhere), per regime fold. MAFAULDA: by
    run, stratified by class. Ottawa: by whole recording, stratified by class; the run-up recording is one unit."""
    R = RIGS[rig]
    y, out = R["y"], []
    for j, (tr, te, ref) in enumerate(R["regimes"][regime]):
        rng = np.random.default_rng([SEED, list(RIGS).index(rig), REGIMES.index(regime), j])
        fold = np.full(R["n"], -1)
        for c in R["classes"]:
            if rig == "MAFAULDA":
                idx = rng.permutation(np.flatnonzero(tr & (y == c)))
                fold[idx] = np.arange(len(idx)) % N_FOLD
            else:
                recs = rng.permutation(np.unique(OT.name[tr & (y == c)]))
                for i, r in enumerate(recs):
                    fold[tr & (OT.name == r)] = i % N_FOLD
        if rig == "MAFAULDA":
            idx = rng.permutation(np.flatnonzero(ref))
            fold[idx] = np.arange(len(idx)) % N_FOLD
        else:
            fold[ref] = rng.integers(N_FOLD)
        out.append(fold)
    return out


CV = {(rig, reg): cv_folds(rig, reg) for rig in RIGS for reg in REGIMES}
_FEAT = {}


def features(rig, regime, j, recipe):
    """(n, d) features of one recipe; cached per process. Run-up recipes depend on the fold's run-up."""
    key = (rig, regime, j, recipe)
    if key not in _FEAT:
        R = RIGS[rig]
        ref = R["regimes"][regime][j][2]
        X = R["base"]
        if recipe in ("raw", "raw+runup"):
            F = X
        elif recipe == "runup":
            F = X - R["curve"](X, ref)
        elif recipe == "pca":
            F = SH.pca_project(X, ref)[0]
        else:
            F = R["dc"]
        _FEAT[key] = np.asarray(F, float)
    return _FEAT[key]


def hdist_fn(recipe, F, ref, fit_rows, y):
    """Healthy-reference z^2 score: run-up recipes as attempts / ottawa_study's detector; the rest from the healthy
    rows the model is fit on."""
    if recipe in ("runup", "pca"):
        sd = F[ref].std(0) + 1e-9                                 # (d,)
        return lambda Fx: ((Fx / sd) ** 2).mean(1)
    h = fit_rows & (y == 0)
    m, sd = F[h].mean(0), F[h].std(0) + 1e-9
    return lambda Fx: (((Fx - m) / sd) ** 2).mean(1)


def fit_scorer(F, lab, rows, K, recipe, ref, y, W0=None):
    """Fit everything on rows; return (W, scorer). scorer(mask) -> dict of per-row outputs for F[mask]."""
    mu, sd = F[rows].mean(0), F[rows].std(0) + 1e-12              # training-row statistics only
    Zr = (F[rows] - mu) / sd                                      # (n_r, d)
    W = sm_fit(bias(Zr), lab[rows], K, W0)
    mm = maha_fit(Zr, lab[rows], K)
    hd = hdist_fn(recipe, F, ref, rows, y)

    def scorer(mask):
        Z = (F[mask] - mu) / sd                                   # (m, d)
        Fl = bias(Z) @ W                                          # (m, K) logits
        top = Fl.argmax(1)
        other = Fl.copy()
        other[np.arange(len(Fl)), top] = -np.inf
        d2 = maha_d2(mm, Z)                                       # (m, K)
        return {"msp": lse(other) - lse(Fl),                      # log(1 - p_max), monotone in 1 - p_max
                "pmax": softmax(Fl).max(1), "pred": top, "d2": d2, "maha": d2.min(1), "pred_maha": d2.argmin(1),
                "hdist": hd(F[mask])}
    return W, scorer


def job(key):
    """key = (rig, regime, j, recipe, heldout) -> (key, per-test-row outputs, seconds)."""
    rig, regime, j, recipe, ho = key
    t0 = time.time()
    R = RIGS[rig]
    y = R["y"]
    tr, te, ref = R["regimes"][regime][j]
    fold = CV[(rig, regime)][j]
    F = features(rig, regime, j, recipe)
    known = [c for c in R["classes"] if c != ho]
    K = len(known)
    lab = np.full(R["n"], -1)
    lab[np.isin(y, known)] = np.searchsorted(known, y[np.isin(y, known)])
    a = tr & (y != ho)
    if recipe == "raw+runup":
        a = a | ref                                               # run-up rows are healthy (label 0)
    W, full = fit_scorer(F, lab, a, K, recipe, ref, y)
    T = full(te)                                                  # test rows, full model
    cal = {s: [] for s in ("msp", "maha", "hdist")}
    tst = {s: [] for s in ("msp", "maha", "hdist")}
    calk = [[] for _ in range(K)]
    tstk = [[] for _ in range(K)]
    for f in range(N_FOLD):
        fit_rows, cal_rows = a & (fold != f), a & (fold == f)
        if not cal_rows.any():
            continue
        _, sc = fit_scorer(F, lab, fit_rows, K, recipe, ref, y, W0=W)   # warm start from the full fit
        C, Tt = sc(cal_rows), sc(te)
        for s in cal:
            cal[s].append(C[s])
            tst[s].append(Tt[s])
        lc = lab[cal_rows]
        for k in range(K):
            calk[k].append(C["d2"][lc == k, k])
            tstk[k].append(Tt["d2"][:, k])
    m = int(te.sum())
    rng = np.random.default_rng([SEED, list(RIGS).index(rig), REGIMES.index(regime), j, RECIPES.index(recipe), ho])
    n_a = int(a.sum())
    out = {"idx": np.flatnonzero(te), "pred": np.array(known)[T["pred"]], "pred_maha": np.array(known)[T["pred_maha"]],
           "pmax": T["pmax"], "score": {s: T[s] for s in ("msp", "maha", "hdist")}, "p": {}, "p_det": {}}
    for s in cal:
        gt, eq = cc_counts(cal[s], tst[s])
        out["p"][s], out["p_det"][s] = pvals(gt, eq, n_a, rng.random(m))
    PK, PKd = np.empty((m, K)), np.empty((m, K))
    n_k = [int((lab[a] == k).sum()) for k in range(K)]
    for k in range(K):
        gt, eq = cc_counts(calk[k], tstk[k])
        PK[:, k], PKd[:, k] = pvals(gt, eq, n_k[k], rng.random(m))
    out["p"]["conf"], out["p_det"]["conf"] = PK.max(1), PKd.max(1)
    out["score"]["conf"] = 1.0 - PK.max(1)
    yt = y[te]
    kn = yt != ho
    pt = np.full(m, np.nan)
    pt[kn] = PK[np.flatnonzero(kn), lab[te][kn]]                  # own-class p-value of known rows
    out["p_true"] = pt
    out["n_cal"] = dict(zip([int(c) for c in known], n_k))
    return key, out, time.time() - t0


# ----------------------------------------------------------------------------- bootstrap and metrics

def draw_weights(clusters, strata, seed, B=N_BOOT):
    """(B, m) row weights: clusters resampled with replacement within each stratum."""
    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(clusters)), np.float32)
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        cu, inv = np.unique(clusters[ix], return_inverse=True)
        cnt = rng.multinomial(len(cu), np.full(len(cu), 1 / len(cu)), size=B)   # (B, n_clusters)
        W[:, ix] = cnt[:, inv]
    return W


def ci(v):
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


def share(mask, Wb, rows):
    """Weighted share of rows (bool (m,)) that are in mask; point estimate and (B,) draws."""
    pt = float(mask[rows].mean()) if rows.any() else float("nan")
    num = Wb[:, rows] @ mask[rows].astype(np.float32)
    den = Wb[:, rows].sum(1)
    return pt, np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


def auroc_folds(s, neg, pos, foldid, Wb):
    """Mean over folds of the AUROC of pos vs neg rows; point and (B,) draws."""
    pts, drs = [], []
    ones = np.ones((1, len(s)), np.float32)
    for f in np.unique(foldid):
        n_, p_ = neg & (foldid == f), pos & (foldid == f)
        if not n_.any() or not p_.any():
            continue
        pts.append(float(wauc(s[n_], s[p_], ones[:, n_], ones[:, p_])[0]))
        drs.append(wauc(s[n_], s[p_], Wb[:, n_], Wb[:, p_]))
    return float(np.mean(pts)), np.nanmean(np.stack(drs), 0)


def bal_acc(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


# ----------------------------------------------------------------------------- checks

def grad_check(f, theta, analytic, eps=1e-5):
    g = analytic(theta)
    num = np.zeros_like(theta)
    it = np.nditer(theta, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        old = theta[i]
        theta[i] = old + eps
        hi = f(theta)
        theta[i] = old - eps
        lo = f(theta)
        theta[i] = old
        num[i] = (hi - lo) / (2 * eps)
        it.iternext()
    return float((np.abs(g - num) / np.maximum(1e-8, np.abs(g) + np.abs(num))).max())


def checks():
    out = {}
    rng = np.random.default_rng(SEED)
    # 1. softmax gradient and Hessian against central differences (float64, toy: n 30, d 4, K 3)
    X1 = bias(rng.normal(size=(30, 4)))                           # (30, 5)
    y = rng.integers(0, 3, 30)
    Y = np.eye(3)[y]
    W = rng.normal(size=(5, 3))
    lam, lam_b = 0.05, 0.01                                       # nonzero so the penalty terms are checked too
    out["softmax_grad_rel_err"] = grad_check(lambda w: sm_loss(w, X1, Y, lam, lam_b), W.copy(),
                                             lambda w: sm_grad(w, X1, Y, lam, lam_b))
    H = sm_hess(W, X1, lam, lam_b)
    Hn = np.zeros_like(H)
    th = W.T.ravel().copy()
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-5
        gp = sm_grad((th + e).reshape(3, 5).T, X1, Y, lam, lam_b).T.ravel()
        gm = sm_grad((th - e).reshape(3, 5).T, X1, Y, lam, lam_b).T.ravel()
        Hn[:, i] = (gp - gm) / 2e-5
    out["softmax_hess_rel_err"] = float((np.abs(H - Hn) / np.maximum(1e-8, np.abs(H) + np.abs(Hn))).max())
    # 2. Newton decreases the loss monotonically and converges
    Wf, hist = sm_fit(X1, y, 3, record=True)
    out["newton_monotone"] = bool((np.diff(hist) <= 1e-12).all())
    out["newton_grad_max"] = float(np.abs(sm_grad(Wf, X1, Y)).max())
    # 3. degenerate case and overfitting 20 points
    W2 = sm_fit(bias(np.array([[-1.0], [1.0]])), np.array([0, 1]), 2)
    out["two_points_p_correct"] = [round(float(v), 4) for v in softmax(bias(np.array([[-1.0], [1.0]])) @ W2)[[0, 1], [0, 1]]]
    X20 = rng.normal(size=(20, 10))
    y20 = np.arange(20) % 3
    W20 = sm_fit(bias(X20), y20, 3, lam=1e-6)
    out["overfit_20_train_acc"] = float(((bias(X20) @ W20).argmax(1) == y20).mean())
    # 4. probabilities against sklearn on a real cell (sklearn used ONLY as a reference oracle)
    from sklearn.linear_model import LogisticRegression
    tr = OT.FOLDS["held-out trial"][0][0]
    Xr = OT.FAMILIES["hertz bands"][tr]
    Zr = (Xr - Xr.mean(0)) / Xr.std(0)
    yr = OT.cls[tr]
    Wm = sm_fit(bias(Zr), yr, 5)
    ref = LogisticRegression(C=1.0 / (len(Zr) * LAM), tol=1e-12, max_iter=50_000).fit(Zr, yr)
    out["softmax_vs_sklearn_oracle_max_abs_prob"] = float(np.abs(softmax(bias(Zr) @ Wm) - ref.predict_proba(Zr)).max())
    # 5. Mahalanobis against an explicit inverse and scipy (oracle only)
    from scipy.spatial.distance import mahalanobis
    Zt = rng.normal(size=(200, 6)) @ rng.normal(size=(6, 6))
    yt = rng.integers(0, 3, 200)
    mu, Li = maha_fit(Zt, yt, 3)
    R_ = Zt - mu[yt]
    S = R_.T @ R_ / 200
    Si = np.linalg.inv(S + RIDGE * np.trace(S) / 6 * np.eye(6))
    d2 = maha_d2((mu, Li), Zt[:10])
    out["maha_vs_inverse"] = float(np.abs(d2 - np.einsum("ikd,de,ike->ik", Zt[:10, None] - mu, Si, Zt[:10, None] - mu)).max())
    out["maha_vs_scipy_oracle"] = float(max(abs(d2[i, k] - mahalanobis(Zt[i], mu[k], Si) ** 2)
                                            for i in range(10) for k in range(3)))
    # 6. weighted AUROC against brute force (ties, integer weights) and sklearn (oracle only)
    from sklearn.metrics import roc_auc_score
    s0, s1 = rng.integers(0, 8, 40).astype(float), rng.integers(2, 10, 25).astype(float)
    w0, w1 = rng.integers(0, 4, (3, 40)).astype(np.float32), rng.integers(0, 4, (3, 25)).astype(np.float32)
    mine = wauc(s0, s1, w0, w1)
    brute = [float(sum(w1[b, i] * w0[b, j] * ((s1[i] > s0[j]) + 0.5 * (s1[i] == s0[j])) for i in range(25) for j in range(40))
                   / (w0[b].sum() * w1[b].sum())) for b in range(3)]
    out["wauc_vs_brute"] = float(np.abs(mine - brute).max())
    yy = np.r_[np.zeros(40), np.ones(25)]
    out["wauc_vs_sklearn_oracle"] = float(max(abs(mine[b] - roc_auc_score(yy, np.r_[s0, s1], sample_weight=np.r_[w0[b], w1[b]]))
                                              for b in range(3)))
    # 7. cross-conformal counts against a loop
    cal = [rng.integers(0, 6, 7).astype(float) for _ in range(3)]
    tst = [rng.integers(0, 6, 5).astype(float) for _ in range(3)]
    gt, eq = cc_counts(cal, tst)
    gl = [sum(int((c > t[i]).sum()) for c, t in zip(cal, tst)) for i in range(5)]
    el = [sum(int((c == t[i]).sum()) for c, t in zip(cal, tst)) for i in range(5)]
    out["cc_counts_vs_loop"] = bool(np.array_equal(gt, gl) and np.array_equal(eq, el))
    # 8. smoothed p-values are uniform on exchangeable data with 12 calibration rows; deterministic are floored
    hits_s, hits_d = [], []
    for _ in range(20_000):
        c = rng.normal(size=12)
        t = rng.normal(size=1)
        g_, e_ = cc_counts([c], [t])
        ps, pd = pvals(g_, e_, 12, rng.random(1))
        hits_s.append(ps[0] <= ALPHA)
        hits_d.append(pd[0] <= ALPHA)
    out["smoothed_p_le_alpha_n12"] = round(float(np.mean(hits_s)), 4)
    out["deterministic_p_le_alpha_n12"] = round(float(np.mean(hits_d)), 4)
    # 9. the runup hdist reproduces the published detector AUROCs (healthy vs each fault)
    base = AT.RECIPES["hertz bands"]
    Rz = base - AT.healthy_curve(base, AT.REF)
    sc = hdist_fn("runup", Rz, AT.REF, None, AT.y)(Rz)
    one = lambda m_: np.ones((1, int(m_.sum())), np.float32)
    mine = [float(wauc(sc[AT.USE & (AT.y == 0)], sc[AT.USE & (AT.y == c)], one(AT.USE & (AT.y == 0)),
                       one(AT.USE & (AT.y == c)))[0]) for c in range(1, 6)]
    pub = SH._js("attemptdata.js").get("detector", {}).get("hertz bands", {}).get("ref")
    out["hdist_mafaulda_mine"], out["hdist_mafaulda_published"] = [round(v, 4) for v in mine], pub
    ru = OT.pick_runup(OT.TRIALS)
    ref, use = OT.name == ru, OT.SCORED & (OT.name != ru)
    X = OT.FAMILIES["hertz bands"]
    Ro = X - OT.healthy_curve(X, ref)
    so = hdist_fn("runup", Ro, ref, None, OT.cls)(Ro)
    mine_o = {OT.STATES[c]: round(float(wauc(so[use & (OT.cls == 0)], so[use & (OT.cls == c)], one(use & (OT.cls == 0)),
                                              one(use & (OT.cls == c)))[0]), 4) for c in range(1, 5)}
    out["hdist_ottawa_mine"] = mine_o
    out["hdist_ottawa_published"] = SH._js("ottawadata.js").get("detector", {}).get("hertz bands", {}).get("minus run-up")
    return out


# ----------------------------------------------------------------------------- main

def main():
    t0 = time.time()
    ck = checks()
    print(f"{time.time() - t0:5.0f}s  checks {json.dumps(ck)}", flush=True)
    keys = [(rig, reg, j, rec, ho) for rig, R in RIGS.items() for reg in REGIMES
            for j in range(len(R["regimes"][reg])) for rec in RECIPES for ho in R["heldout"]]
    keys.sort(key=lambda k: (k[3] == "dc", k[0] == "Ottawa"))     # heavy MAFAULDA jobs first
    res, secs = {}, {}
    with Pool(WORKERS) as pool:
        for i, (key, out, dt) in enumerate(pool.imap_unordered(job, keys), 1):
            res[key], secs[key] = out, dt
            if i % 25 == 0 or i == len(keys):
                print(f"{time.time() - t0:5.0f}s  {i}/{len(keys)} jobs (last {key}, {dt:.1f}s)", flush=True)
    t_fit = time.time() - t0

    results, summary, draws = {}, {}, {}
    rig_info = {}
    for ri, (rig, R) in enumerate(RIGS.items()):
        y = R["y"]
        rig_info[rig] = {"names": R["names"], "short": R["short"], "heldout": R["heldout"], "regimes": {}}
        for gi, reg in enumerate(REGIMES):
            folds = R["regimes"][reg]
            idx = np.concatenate([np.flatnonzero(te) for _, te, _ in folds])           # (m,) test rows, fold order
            foldid = np.concatenate([np.full(int(te.sum()), j) for j, (_, te, _) in enumerate(folds)])
            yt = y[idx]
            strata = yt * 10 + foldid
            Wb = draw_weights(R["cluster"][idx], strata, [SEED, ri, gi])                # (B, m)
            Wblk = None
            if rig == "MAFAULDA":
                Wblk = draw_weights(SH.blocks_for("MAFAULDA", idx).astype(str), strata, [SEED, ri, gi, 1])
            rig_info[rig]["regimes"][reg] = {
                "n_test": {R["short"][c]: int((yt == c).sum()) for c in R["classes"]},
                "n_clusters": {R["short"][c]: int(len(np.unique(R["cluster"][idx][yt == c]))) for c in R["classes"]},
                "n_train": [{R["short"][c]: int((tr & (y == c)).sum()) for c in R["classes"]} for tr, _, _ in folds],
                "rpm_test": [round(float(R["rpm"][idx].min())), round(float(R["rpm"][idx].max()))]}
            for rec in RECIPES:
                for ho in R["heldout"]:
                    outs = [res[(rig, reg, j, rec, ho)] for j in range(len(folds))]
                    cat = lambda f: np.concatenate([f(o) for o in outs])
                    assert np.array_equal(cat(lambda o: o["idx"]), idx)
                    unk, kn, heal = yt == ho, yt != ho, yt == 0
                    pred, pmax = cat(lambda o: o["pred"]), cat(lambda o: o["pmax"])
                    cell = {"n_unknown": int(unk.sum()), "n_known": int(kn.sum()),
                            "n_cal": [o["n_cal"] for o in outs]}
                    for s in SCORES:
                        sc = cat(lambda o: o["score"][s])
                        flag = cat(lambda o: o["p"][s]) <= ALPHA
                        flag_d = cat(lambda o: o["p_det"][s]) <= ALPHA
                        au, au_d = auroc_folds(sc, kn, unk, foldid, Wb)
                        ah, ah_d = auroc_folds(sc, heal, unk, foldid, Wb)
                        det, det_d = share(flag, Wb, unk)
                        fu, fu_d = share(flag, Wb, kn)
                        miss, miss_d = share(flag | (pred != 0), Wb, unk)          # 1 - silent-miss share
                        c_ = {"auroc": round(au, 4), "auroc_ci": ci(au_d), "auroc_h": round(ah, 4), "auroc_h_ci": ci(ah_d),
                              "det": round(det, 4), "det_ci": ci(det_d), "fu": round(fu, 4), "fu_ci": ci(fu_d),
                              "det_deterministic": round(float(flag_d[unk].mean()), 4),
                              "fu_deterministic": round(float(flag_d[kn].mean()), 4),
                              "silent_miss": round(1 - miss, 4)}
                        if Wblk is not None:
                            blk = auroc_folds(sc, kn, unk, foldid, Wblk)[1]
                            c_["auroc_ci_block"] = ci(blk)
                            draws[(rig, reg, rec, s, "auroc_blk", ho)] = blk
                        cell[s] = c_
                        draws[(rig, reg, rec, s, "auroc", ho)] = au_d
                        draws[(rig, reg, rec, s, "auroc_h", ho)] = ah_d
                        draws[(rig, reg, rec, s, "det", ho)] = det_d
                        draws[(rig, reg, rec, s, "fu", ho)] = fu_d
                    known = [c for c in R["classes"] if c != ho]
                    pt = cat(lambda o: o["p_true"])
                    cell["assign"] = {R["short"][c]: round(float((pred[unk] == c).mean()), 4) for c in known}
                    cell["assign_maha"] = {R["short"][c]: round(float((cat(lambda o: o["pred_maha"])[unk] == c).mean()), 4)
                                           for c in known}
                    cell["confident_unknown"] = round(float((pmax[unk] > CONFIDENT).mean()), 4)
                    cell["confident_known"] = round(float((pmax[kn] > CONFIDENT).mean()), 4)
                    cell["pmax_median_unknown"] = round(float(np.median(pmax[unk])), 4)
                    cell["pmax_median_known"] = round(float(np.median(pmax[kn])), 4)
                    cell["closed_bal_acc_known"] = round(bal_acc(pred[kn], yt[kn]), 4)
                    cell["conformal_miscoverage_known"] = round(float((pt[kn] <= ALPHA).mean()), 4)
                    cell["conformal_miscoverage_by_class"] = {R["short"][c]: round(float((pt[yt == c] <= ALPHA).mean()), 4)
                                                              for c in known}
                    results.setdefault(rig, {}).setdefault(reg, {}).setdefault(rec, {})[R["short"][ho]] = cell

    # summaries: mean over held-out types; held-out speed = mean of the two directions; paired differences
    def mean_draws(rig, regs, rec, s, metric):
        R = RIGS[rig]
        return np.mean([np.mean([draws[(rig, g, rec, s, metric, ho)] for ho in R["heldout"]], 0) for g in regs], 0)

    def mean_point(rig, regs, rec, s, metric):
        R = RIGS[rig]
        return float(np.mean([results[rig][g][rec][R["short"][ho]][s][metric] for g in regs for ho in R["heldout"]]))

    views = {"same speeds": ["same speeds"], "slow -> fast": ["slow -> fast"], "fast -> slow": ["fast -> slow"],
             "held-out speed": ["slow -> fast", "fast -> slow"]}
    for rig, R in RIGS.items():
        for v, regs in views.items():
            for rec in RECIPES:
                for s in SCORES:
                    row = {}
                    for metric in ("auroc", "auroc_h", "det", "fu"):
                        row[metric] = round(mean_point(rig, regs, rec, s, metric), 4)
                        row[metric + "_ci"] = ci(mean_draws(rig, regs, rec, s, metric))
                    row["silent_miss"] = round(mean_point(rig, regs, rec, s, "silent_miss"), 4)
                    if rig == "MAFAULDA":
                        row["auroc_ci_block"] = ci(mean_draws(rig, regs, rec, s, "auroc_blk"))
                    if rec in ("runup", "pca", "raw+runup", "dc"):
                        for metric in ("auroc", "auroc_h", "det", "fu"):
                            dd = mean_draws(rig, regs, rec, s, metric) - mean_draws(rig, regs, "raw", s, metric)
                            row[f"{metric}_minus_raw"] = round(row[metric] - mean_point(rig, regs, "raw", s, metric), 4)
                            row[f"{metric}_minus_raw_ci"] = ci(dd)
                            row[f"{metric}_minus_raw_share_le0"] = round(float((dd <= 0).mean()), 4)
                    summary.setdefault(rig, {}).setdefault(v, {}).setdefault(rec, {})[s] = row
                # the classifier itself, mean over held-out types (point estimates)
                cl = [results[rig][g][rec][R["short"][ho]] for g in regs for ho in R["heldout"]]
                summary[rig][v][rec]["classifier"] = {
                    k: round(float(np.mean([c[k] for c in cl])), 4)
                    for k in ("confident_unknown", "confident_known", "pmax_median_unknown", "pmax_median_known",
                              "closed_bal_acc_known", "conformal_miscoverage_known")}
                summary[rig][v][rec]["classifier"]["assigned_healthy"] = round(float(np.mean(
                    [c["assign"][R["short"][0]] for c in cl])), 4)
            # per held-out type, same-speed and held-out-speed views (for the figure)
            if v in ("same speeds", "held-out speed"):
                for rec in RECIPES:
                    for s in SCORES:
                        for ho in R["heldout"]:
                            d = np.mean([draws[(rig, g, rec, s, "auroc", ho)] for g in regs], 0)
                            pt = float(np.mean([results[rig][g][rec][R["short"][ho]][s]["auroc"] for g in regs]))
                            summary[rig][v][rec][s].setdefault("by_heldout", {})[R["short"][ho]] = {
                                "auroc": round(pt, 4), "auroc_ci": ci(d)}
    # H2: the runup - raw gap, held-out speed minus same speeds (independent draws across regimes)
    h2 = {}
    for rig in RIGS:
        for rec in ("runup", "pca"):
            for s in SCORES:
                gap = lambda regs: mean_draws(rig, regs, rec, s, "auroc") - mean_draws(rig, regs, "raw", s, "auroc")
                dd = gap(views["held-out speed"]) - gap(views["same speeds"])
                pt = (summary[rig]["held-out speed"][rec][s]["auroc_minus_raw"]
                      - summary[rig]["same speeds"][rec][s]["auroc_minus_raw"])
                h2.setdefault(rig, {}).setdefault(rec, {})[s] = {"diff": round(pt, 4), "ci": ci(dd),
                                                                  "share_le0": round(float((dd <= 0).mean()), 4)}

    out = {"question": "Leave one fault type out: is the new fault flagged as new, or assigned a known class? "
                       "Raw vs healthy-run-up-referenced features, same speeds vs held-out speed.",
           "alpha": ALPHA, "lam": LAM, "ridge": RIDGE, "n_fold": N_FOLD, "n_boot": N_BOOT, "confident": CONFIDENT,
           "scores": SCORE_NAMES, "recipes": RECIPE_NAMES, "regimes": REGIMES, "views": list(views),
           "rigs": rig_info, "results": results, "summary": summary, "h2": h2, "checks": ck,
           "pca_k": {rig: {reg: [SH.pca_project(R["base"], ref)[1] for _, _, ref in R["regimes"][reg]] for reg in REGIMES}
                     for rig, R in RIGS.items()},
           "seconds": {"total": round(time.time() - t0), "fitting": round(t_fit), "slowest_job": round(max(secs.values()), 1)}}
    (HERE.parent / "opensetdata.js").write_text("window.OPENSET = " + json.dumps(out) + ";\n", encoding="utf-8")

    for rig, R in RIGS.items():
        for v in views:
            print(f"\n== {rig}, {v}: mean over held-out types, AUROC [95% CI] / det / false-unknown")
            for rec in RECIPES:
                print(f"  {RECIPE_NAMES[rec]:36}" + "".join(
                    f"  {s}: {summary[rig][v][rec][s]['auroc']:.3f} [{summary[rig][v][rec][s]['auroc_ci'][0]:.2f},"
                    f"{summary[rig][v][rec][s]['auroc_ci'][1]:.2f}] {summary[rig][v][rec][s]['det']:.2f}/{summary[rig][v][rec][s]['fu']:.2f}"
                    for s in SCORES))
        for reg in REGIMES:
            print(f"\n-- {rig}, {reg}: per held-out type (raw -> runup), AUROC msp / maha / hdist / conf; softmax assignment")
            for ho in R["heldout"]:
                h = R["short"][ho]
                a_, b_ = results[rig][reg]["raw"][h], results[rig][reg]["runup"][h]
                print(f"  {h:18}" + "  ".join(f"{s} {a_[s]['auroc']:.2f}->{b_[s]['auroc']:.2f}" for s in SCORES)
                      + f"   det maha {a_['maha']['det']:.2f}->{b_['maha']['det']:.2f}"
                      + f"   conf.unk {a_['confident_unknown']:.2f}->{b_['confident_unknown']:.2f}"
                      + f"   assign raw {max(a_['assign'], key=a_['assign'].get)} {max(a_['assign'].values()):.2f}"
                      + f" runup {max(b_['assign'], key=b_['assign'].get)} {max(b_['assign'].values()):.2f}")
    print("\nH2 (runup - raw gap, held-out speed minus same speeds):", json.dumps(h2))
    print(f"\nwrote opensetdata.js in {time.time() - t0:.0f}s (fitting {t_fit:.0f}s)")


if __name__ == "__main__":
    main()
