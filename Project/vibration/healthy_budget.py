"""How much healthy recording does the fix take? Budget, coverage and session of the healthy run-up, on three rigs.

Run:  .venv/Scripts/python.exe Project/vibration/healthy_budget.py            (full run, writes Project/budgetdata.js)
      .venv/Scripts/python.exe Project/vibration/healthy_budget.py --checks   (checks + reproduction only, no file)
      add  --cache <file.pkl>  to save the model predictions after fitting (or reuse them if the file exists)
Reads the same features as baselines.py / baselines_shm.py / ottawa_study.py (through them). Writes
Project/budgetdata.js (window.BUDGET). Changes no existing script and no existing *data.js.

Question. The fix that holds across speed, session, fault-mix and new-machine shifts is a healthy run-up: a healthy
recording across the speed range, each feature's curve against log10 speed, every row described by its residual
(or the run-up's principal subspace projected out). The published run-ups are dense (161 steps on Fraunhofer, 25 runs
on MAFAULDA, 43-50 windows on Ottawa) and cover the test speeds. A plant needs a rule: how many healthy points, over
how much of the speed range, recorded when?

PRE-REGISTRATION (written 2026-11-14 before any row was scored by this script; nothing below is tuned on a test
split; the only runs before the full run are --checks, which print reproduction differences, not new results)

  Rigs, tasks, splits, rows, models: unchanged from the published studies, so the full-run-up cells reproduce them.
    Fraunhofer  fh_study: detect (chance 0.50) and five-way (0.20); "slow -> fast" = dev <= 1,479 RPM -> eval above,
                "fast -> slow" the reverse; run-up = healthy dev pass 1 (161 steps, the TRAINING session); scored rows
                = fh_study's test rows. Models fh_study.MODELS.
    MAFAULDA    attempts: imbalance (rows y <= 1, zoo's two-class models, chance 0.50) and six-way (faults' models,
                chance 1/6); slow / fast halves at the median speed; run-up = every other healthy run by speed (25);
                scored = the other runs of the test half.
    Ottawa      ottawa_study: detect (0.50) and five-way (0.20); "held-out trial, slow -> fast / fast -> slow" at
                20.3 Hz, 3 folds pooled; run-up = that fold's widest healthy A/B sweep from the training trials (all of
                its 43-50 overlapping windows); scored = ottawa_study's test windows.
    Base features: hertz bands (60 / 120 / 30). Every arm ends in the training-row z-score and the seven models.
    Headline cells: 3 rigs x 2 tasks x 2 directions = 12.

  1. BUDGET. k healthy run-up points, k in {1, 2, 3, 5, 8, 13, all}.
    Placement: systematic sampling with a random start, evenly spaced in log speed over the run-up's own range
      [lo, hi], L = hi - lo: targets lo + (j + u) L / k, j = 0..k-1, u ~ U(0, 1); each target snapped to the nearest
      run-up row not already taken. N_PLACE = 12 placements per k; u from np.random.default_rng([6630, rig, split,
      fold, k]) (rig 0 Fraunhofer / 1 MAFAULDA / 2 Ottawa; split 0 slow->fast / 1 fast->slow; fold 0-2, 0 if one).
      Ottawa placements are drawn per fold; placement p of a cell = placement p in each fold, pooled.
      Supplementary deterministic placement "end": fh_study.sparse_ref's rule (k rows evenly spaced by rank in the
      speed-sorted run-up, both ends included).
    Arms (decided before scoring, including the small-k rule):
      R    minus run-up, rule R.  k = 1: a constant (the one row's features). 2 <= k <= 4: a straight line per
           feature in log10 speed, least squares through the k rows (exact through both at k = 2), read at every
           speed, extrapolating as a line. k >= 5: the published Gaussian local line, bandwidth
           h = max(0.04, median gap between adjacent chosen points in log speed), ridge 1e-6 as published.
           At k = all, h = 0.04 on all three rigs (checked), so it IS the published curve.
      PCA  run-up PCA projection (baselines_shm.pca_project's rule: the k rows' mean and sd (ddof 1), correlation
           PCA, remove the top components reaching 90% of the k rows' variance). k = 1: undefined (no spread), so
           nothing is projected.
      KH   sensitivity: the published smoother unchanged (h = 0.04) at every k >= 2, first 4 placements of R
           (the same u, so paired) plus "end". This is what reusing the dense-run-up code on sparse points does.
      At k = 1, R and PCA both reduce EXACTLY to the raw recipe: one constant subtracted from every row is undone
      by the training-row z-score (checked numerically). So k = 1 is scored once, as raw.
    Summaries per cell and k: median over placements of the median-of-7 balanced accuracy; placement spread
      (min, 10th, 90th percentile, max); 95% block-bootstrap interval of the median over placements; paired
      difference from k = all with its interval.
    Rule of thumb (fixed now): k is ENOUGH in a cell at tolerance tol if, for that k and every larger k in the list,
      median over placements >= all - tol AND 10th percentile over placements >= all - 2 tol. tol = 0.02 (primary)
      and 0.05. Reported per cell, per rig (max over its 4 cells) and overall (max over 12).

  2. COVERAGE. The full-density run-up, cut so that it covers all of the training side and a fraction c of the
    TEST speed range in log speed, c in {0, 0.25, 0.5, 0.75, 1.0}:
      slow -> fast  keep run-up rows with s <= e + c (t_hi - e), e = highest training speed, t_hi = highest test
      fast -> slow  keep run-up rows with s >= e - c (e - t_lo), e = lowest training speed,  t_lo = lowest test
      (per fold on Ottawa). c = 1.0 drops run-up rows beyond the test range; the k = all cell is the uncut run-up.
      Achieved coverage = share of test rows inside [min, max] of the kept rows (Ottawa's run-ups do not reach
      every test speed even uncut, so achieved < c there).
    Arms:  kernel  the published local line (h 0.04) everywhere, extrapolating however it does (the cliff)
           extend  the same inside [min, max] of the kept rows; outside, g(edge) + b (s - edge), b = slope of the
                   least-squares line through all kept rows (continuous at the edge; checked)
           flat    the same inside; outside, g(edge)
           line    one least-squares line in log speed through the kept rows, everywhere
           pca     PCA projection on the kept rows (needs no speed)
    Primary comparison (fixed): cliff = kernel(c = 1) - kernel(c = 0); softening = extend - kernel at c = 0,
      paired block-bootstrap interval. flat, line and pca are secondary.
    Distance rule: every scored row of every coverage cell gets its distance beyond the kept run-up's speed range,
      in % of speed: 100 (10^d - 1). Bins: inside, (0, 5], (5, 10], (10, 20], (20, 40], > 40%. Per rig-task, both
      directions and every c pooled, median-of-7 balanced accuracy per bin (needs >= 2 classes with >= 5 rows).
      Safe distance = the largest bin edge up to which every bin is within 0.05 of the inside bin.

  3. SESSION OF THE REFERENCE (Fraunhofer only; the published run-up is the TRAINING session's: fh_study.REF =
    dev, configuration 0, pass 1). Test-session run-up = evaluation configuration 0, pass 1 (42 steps,
    1,054-1,933 RPM). To compare sessions at equal speed coverage, every arm uses only training rows and run-up rows
    inside that range, and scores the test rows minus evaluation configuration-0 pass 1 (never scored by any arm).
      train   the training session's run-up (dev pass 1, cut to the range)
      test    the test session's run-up (eval pass 1) for every row
      both    both run-ups pooled into one curve
      own     each row against its own session's run-up (dev rows: dev curve; eval rows: eval curve)
      train_full  the published, uncut dev run-up and unrestricted training rows, on the same scored rows (context)
    Arms R (k = all, h 0.04) and PCA. Paired differences from "train" with block-bootstrap intervals.
    Budget at the new session: k test-session healthy steps, k in {1, 2, 3, 5, 8} (+ all 42 for shift), 12 placements
    (same systematic rule over eval pass 1; seed [6630, 9, split, 0, k]):
      shift   training session's curve shape, moved by the mean offset of the k test-session steps from it
              (test rows: x - g_dev(s) - mean_i (x_i - g_dev(s_i)); training rows: x - g_dev(s))
      ownR    the test-session curve from the k steps alone, rule R

  4. TWO-STAGE ALARM (healthy check, then classifier). Full run-up, rule R = published curve.
    Stage 1: r = x - g(s); score = mean_j (r_j / sd_j)^2, sd_j over the HEALTHY TRAINING rows' residuals (labelled
      healthy rows at the training speeds; on Fraunhofer the dev pass-2 steps, a different pass from the run-up);
      threshold = their 95th percentile (nominal 5% false alarms at the training speeds). Per fold on Ottawa.
    Stage 2: the seven classifiers on the minus-run-up features (the k = all predictions).
    Alarm = classifier says a fault OR stage 1 flags. Reported (median of 7): missed faults (fault rows not
      alarmed), false alarms (healthy rows alarmed), for the classifier alone, stage 1 alone and the two-stage.
    Closed set: every headline cell. Open set: the multi-class tasks with one fault class left out of training
      (Fraunhofer configurations 1-4, MAFAULDA classes 1-5, Ottawa states 1-4), missed = left-out rows not alarmed.

  Bootstrap: block bootstrap resampling blocks within each class (baselines_shm.blocks_for: Fraunhofer 5 consecutive
    steps of one recording, both passes; MAFAULDA 5 consecutive-speed runs of one folder; Ottawa one whole
    recording), N_BOOT = 2,000, seed [6630, cell number]. Every arm in a cell uses the same draws (paired).

  Hypotheses written down before scoring: H1 rule R is within 0.02 of the full run-up by k = 5 in most cells;
    H2 the fixed-bandwidth kernel fails at k <= 3 (the published 2-step 0.53); H3 a cliff at c = 0 with the kernel,
    softened by the straight-line extension; H4 a test-session reference is no worse than the training-session one.

Checks (stored under "checks"; run before scoring): the vectorised local line equals fh_study / ottawa_study /
attempts healthy_curve; rule R uses h = 0.04 at k = all on every rig; x - x_1 z-scored equals raw z-scored; a
2-point line reproduces a synthetic power law exactly, also outside its points; the kernel with h = 0.04 on two
points far from a query collapses (shown, not asserted); placements are unique and of size k; "extend" is
continuous at the edge; the PCA residual is orthogonal to the removed axes; every scored row is in one block.
Reproduction: rule R at k = all and raw against fhdata.js / attemptdata.js / ottawadata.js / baselinedata.js model by
model, and PCA at k = all against shmdata.js on MAFAULDA (the same scored rows there).
No new learning algorithm: the seven models are the Assignments/_shared ones with their own gradient and oracle
tests, and every new step here is closed-form (least squares, local lines, eigendecomposition).
"""

import os

import blas_threads                          # noqa: E402,F401  before numpy: fixed BLAS thread count (see blas_threads.py)

import json                                  # noqa: E402
import pickle                                # noqa: E402
import sys                                   # noqa: E402
import time                                  # noqa: E402
from multiprocessing import Pool             # noqa: E402
from pathlib import Path                     # noqa: E402

import numpy as np                           # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import baselines as BL                       # noqa: E402  Fraunhofer + MAFAULDA rows, splits, models
import baselines_shm as SHM                  # noqa: E402  PCA basis, k rule, blocks
import ottawa_study as OT                    # noqa: E402  Ottawa rows, folds, healthy_curve

FH, AT, FZ, ZO = BL.FH, BL.AT, BL.FZ, BL.ZO

SEED = 6630
BW = 0.04
RIDGE = 1e-6
K_LIST = [1, 2, 3, 5, 8, 13]
K_SPARSE = [2, 3, 5, 8, 13]
K_LINE_MAX = 4
N_PLACE = 12
N_PLACE_KH = 4
C_LIST = [0.0, 0.25, 0.5, 0.75, 1.0]
COV_RULES = ["kernel", "extend", "flat", "line", "pca"]
SESS_REFS = ["train", "test", "both", "own", "train_full"]
SESS_K = [1, 2, 3, 5, 8]
TOLS = (0.02, 0.05)
DIST_EDGES = [0, 5, 10, 20, 40]
DIST_LABELS = ["inside", "0-5%", "5-10%", "10-20%", "20-40%", ">40%"]
FA_Q = 95
N_BOOT = 2000
WORKERS = 6
SPLITS = ["slow -> fast", "fast -> slow"]
RIG_ID = {"Fraunhofer": 0, "MAFAULDA": 1, "Ottawa": 2}
CHANCE = {"detect": 0.5, "five-way": 0.2, "imbalance": 0.5, "six-way": 1 / 6}


# ----------------------------------------------------------------------------- rigs, one interface

def _rigs():
    fh_sp = {"slow -> fast": FH.SPLITS["dev slow -> eval fast"], "fast -> slow": FH.SPLITS["dev fast -> eval slow"]}
    allfh = np.ones(FH.n, bool)
    mf_sp = {"slow -> fast": AT.SPLITS["slow to fast"], "fast -> slow": AT.SPLITS["fast to slow"]}
    allmf = np.ones(AT.n, bool)
    allot = np.ones(OT.n, bool)
    return {
        "Fraunhofer": {"X": FH.RAW["hertz bands"], "s": FH.LS, "group": FH.cls,
                       "folds": {k: [(a, b, FH.REF)] for k, (a, b) in fh_sp.items()},
                       "tasks": {"detect": (FH.TASKS["detect"], allfh), "five-way": (FH.TASKS["five-way"], allfh)},
                       "multi": "five-way"},
        "MAFAULDA": {"X": AT.RECIPES["hertz bands"], "s": AT.LS, "group": AT.y,
                     "folds": {k: [(a & AT.USE, b & AT.USE, AT.REF)] for k, (a, b) in mf_sp.items()},
                     "tasks": {"imbalance": (AT.y, AT.y <= 1), "six-way": (AT.y, allmf)},
                     "multi": "six-way"},
        "Ottawa": {"X": OT.FAMILIES["hertz bands"], "s": OT.LS, "group": OT.cls,
                   "folds": {k: [(tr, te, OT.name == ru) for tr, te, ru in OT.FOLDS[f"held-out trial, {k}"]]
                             for k in SPLITS},
                   "tasks": {"detect": (OT.TASKS["detect"], allot), "five-way": (OT.TASKS["five-way"], allot)},
                   "multi": "five-way"},
    }


RIGS = _rigs()


def models(rig, task):
    if rig == "MAFAULDA":
        return ZO.MODELS if task == "imbalance" else FZ.MODELS
    return FH.MODELS


# ----------------------------------------------------------------------------- reference curves (from scratch)

def local_line(Xr, sr, sq, h=BW, ridge=RIDGE):
    """(q, d) Gaussian-weighted local line through (sr (m,), Xr (m, d)) read at sq (q,). Per query, the 2x2 normal
    equations [[S0 + r, S1], [S1, S2 + r]] [a, b] = [T0, T1], S_p = sum w d^p, T_p = sum w d^p x, d = sr - sq;
    the value is the intercept a. Same as fh_study / attempts / ottawa_study healthy_curve (checked)."""
    dl = sr[None, :] - sq[:, None]                                # (q, m)
    W = np.exp(-0.5 * (dl / h) ** 2)                              # (q, m)
    s0, s1, s2 = W.sum(1) + ridge, (W * dl).sum(1), (W * dl ** 2).sum(1) + ridge   # (q,)
    t0, t1 = W @ Xr, (W * dl) @ Xr                                # (q, d)
    return (s2[:, None] * t0 - s1[:, None] * t1) / (s0 * s2 - s1 ** 2)[:, None]


def line_coef(Xr, sr):
    """(2, d) least-squares line per feature in log speed: min ||[1, sr] c - Xr||^2 (np.linalg.lstsq)."""
    P = np.c_[np.ones(len(sr)), sr]                               # (m, 2)
    return np.linalg.lstsq(P, Xr, rcond=None)[0]                  # (2, d)


def h_rule(sr):
    """Rule R bandwidth: max(0.04, median adjacent gap of the chosen log speeds)."""
    return max(BW, float(np.median(np.diff(np.sort(sr)))))


def curve_R(Xr, sr, sq):
    """(q, d) rule R: constant at k = 1, a line for 2 <= k <= 4, a local line with h_rule for k >= 5."""
    m = len(sr)
    if m == 1:
        return np.repeat(Xr[:1], len(sq), 0)
    if m <= K_LINE_MAX:
        c = line_coef(Xr, sr)
        return c[0][None, :] + np.outer(sq, c[1])
    return local_line(Xr, sr, sq, h_rule(sr))


def curve_cov(Xr, sr, sq, rule):
    """(q, d) coverage arms: kernel / extend / flat / line."""
    if rule == "kernel":
        return local_line(Xr, sr, sq)
    if rule == "line":
        c = line_coef(Xr, sr)
        return c[0][None, :] + np.outer(sq, c[1])
    lo, hi = sr.min(), sr.max()
    qc = np.clip(sq, lo, hi)                                      # (q,) speed clipped to the kept range
    g = local_line(Xr, sr, qc)                                    # flat beyond the edge
    if rule == "flat":
        return g
    if rule == "extend":
        return g + np.outer(sq - qc, line_coef(Xr, sr)[1])        # + slope of the global line beyond the edge
    raise KeyError(rule)


def pca_resid(X, Xr):
    """(n, d) residual after removing the reference rows' top principal components (baselines_shm rule), and k.
    One reference row has no spread: nothing is projected (raw)."""
    if len(Xr) < 2:
        return X.copy(), 0
    mu, sd, V, lam = SHM.pca_basis(Xr)
    kk = SHM.k_rule(lam)
    Z = (X - mu) / sd                                             # (n, d)
    Vk = V[:, :kk]                                                # (d, kk)
    return Z - (Z @ Vk) @ Vk.T, kk


# ----------------------------------------------------------------------------- placements

def systematic(sr, k, u):
    """Indices (into sr) of k rows: targets lo + (j + u) L / k, each snapped to the nearest row not yet taken."""
    lo, hi = sr.min(), sr.max()
    used = np.zeros(len(sr), bool)
    out = []
    for t in lo + (np.arange(k) + u) * (hi - lo) / k:
        o = np.argsort(np.abs(sr - t), kind="stable")
        j = o[~used[o]][0]
        used[j] = True
        out.append(j)
    return np.sort(np.array(out))


def endpoint(sr, k):
    """fh_study.sparse_ref / baselines.spread_pick: k rows evenly spaced by rank in speed order, both ends."""
    o = np.argsort(sr, kind="stable")
    return np.sort(o[np.unique(np.round(np.linspace(0, len(sr) - 1, k)).astype(int))])


def u_draws(seed_key, k):
    return np.random.default_rng([SEED, *seed_key, k]).uniform(size=N_PLACE)


def choose(ref, s, k, p, seed_key):
    """(n,) mask of the chosen run-up rows."""
    idx = np.flatnonzero(ref)
    sr = s[idx]
    if k == "all" or k >= len(idx):
        pick = np.arange(len(idx))
    elif p == "end":
        pick = endpoint(sr, k)
    else:
        pick = systematic(sr, k, u_draws(seed_key, k)[p])
    m = np.zeros(len(s), bool)
    m[idx[pick]] = True
    return m


# ----------------------------------------------------------------------------- Fraunhofer session study rows

E1 = FH.ev & (FH.cls == 0) & (FH.D["pass"] == 1)                 # test-session run-up, 42 steps
LO_E, HI_E = float(FH.LS[E1].min()), float(FH.LS[E1].max())
IN_E = (FH.LS >= LO_E) & (FH.LS <= HI_E)
D1 = FH.REF & IN_E                                               # training-session run-up, cut to the same range


def sess_rows(split):
    a, b, _ = RIGS["Fraunhofer"]["folds"][split][0]
    return a & IN_E, b & ~E1


# ----------------------------------------------------------------------------- one design per config

def cover_keep(s, a, b, ref, split, c):
    if split == "slow -> fast":
        e, t = s[a].max(), s[b].max()
        return ref & (s <= e + c * (t - e) + 1e-12)
    e, t = s[a].min(), s[b].min()
    return ref & (s >= e - c * (e - t) - 1e-12)


def design_X(cfg, rig, split, f):
    """-> (X' (n, d'), training rows (n,), scored rows (n,)) for one config, rig, split and fold."""
    R = RIGS[rig]
    X, s = R["X"], R["s"]
    a, b, ref = R["folds"][split][f]
    kind = cfg[0]
    seed_key = (RIG_ID[rig], SPLITS.index(split), f)
    if kind == "raw":
        return X, a, b
    if kind in ("R", "PCA", "KH", "open"):
        k, p = ("all", 0) if kind == "open" else (cfg[1], cfg[2])
        m = choose(ref, s, k, p, seed_key)
        if kind == "PCA":
            return pca_resid(X, X[m])[0], a, b
        if kind == "KH":
            return X - local_line(X[m], s[m], s), a, b
        return X - curve_R(X[m], s[m], s), a, b
    if kind == "cov":
        rule, c = cfg[1], cfg[2]
        keep = cover_keep(s, a, b, ref, split, c)
        if rule == "pca":
            return pca_resid(X, X[keep])[0], a, b
        return X - curve_cov(X[keep], s[keep], s, rule), a, b
    if kind == "sess":                                            # Fraunhofer only
        refname, arm = cfg[1], cfg[2]
        a2, b2 = sess_rows(split)
        if refname == "train_full":
            a2 = a
        if refname == "own":
            out = np.empty(X.shape)
            for rows, rr in ((FH.dev, D1), (FH.ev, E1)):
                Y = pca_resid(X, X[rr])[0] if arm == "PCA" else X - local_line(X[rr], s[rr], s)
                out[rows] = Y[rows]
            return out, a2, b2
        rr = {"train": D1, "test": E1, "both": D1 | E1, "train_full": FH.REF}[refname]
        return (pca_resid(X, X[rr])[0] if arm == "PCA" else X - local_line(X[rr], s[rr], s)), a2, b2
    if kind == "sessk":                                           # Fraunhofer only
        mode, k, p = cfg[1], cfg[2], cfg[3]
        a2, b2 = sess_rows(split)
        mE = choose(E1, s, k, p, (9, SPLITS.index(split), 0))
        gD = local_line(X[D1], s[D1], s)                          # (n, d) training session's curve
        out = X - gD
        if mode == "shift":
            gE = gD + (X[mE] - gD[mE]).mean(0)
        else:                                                     # ownR
            gE = curve_R(X[mE], s[mE], s)
        out[FH.ev] = (X - gE)[FH.ev]
        return out, a2, b2
    raise KeyError(cfg)


def job(key):
    """key = (cfg, rig, split, fold) -> (key, {task: (P (7, m) int8, scored idx (m,))}, seconds)."""
    cfg, rig, split, f = key
    t0 = time.time()
    R = RIGS[rig]
    X, a0, b0 = design_X(cfg, rig, split, f)
    out = {}
    for task in ([R["multi"]] if cfg[0] == "open" else R["tasks"]):
        y, rows = R["tasks"][task]
        a, b = a0 & rows, b0 & rows
        if cfg[0] == "open":
            a = a & (y != cfg[1])
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-12               # training rows only
        A, B = (X[a] - mu) / sd, (X[b] - mu) / sd
        P = np.stack([np.asarray(m(A, y[a], B)).astype(int) for m in models(rig, task).values()]).astype(np.int8)
        out[task] = (P, np.flatnonzero(b))
    return key, out, time.time() - t0


# ----------------------------------------------------------------------------- the config list

def budget_cfgs():
    c = [("raw",), ("R", "all", 0), ("PCA", "all", 0)]
    c += [("R", k, p) for k in K_SPARSE for p in range(N_PLACE)] + [("R", k, "end") for k in K_SPARSE]
    c += [("PCA", k, p) for k in K_SPARSE for p in range(N_PLACE)]
    c += [("KH", k, p) for k in K_SPARSE for p in range(N_PLACE_KH)] + [("KH", k, "end") for k in K_SPARSE]
    return c


def cov_cfgs():
    return [("cov", r, c) for r in COV_RULES for c in C_LIST]


def sess_cfgs():
    c = [("sess", r, arm) for r in SESS_REFS for arm in ("R", "PCA")]
    c += [("sessk", mode, k, p) for mode in ("shift", "ownR") for k in SESS_K for p in range(N_PLACE)]
    return c + [("sessk", "shift", "all", 0)]


def all_keys():
    keys = []
    for cfg in budget_cfgs() + cov_cfgs():
        for rig, R in RIGS.items():
            for sp in SPLITS:
                keys += [(cfg, rig, sp, f) for f in range(len(R["folds"][sp]))]
    keys += [(cfg, "Fraunhofer", sp, 0) for cfg in sess_cfgs() for sp in SPLITS]
    for rig, R in RIGS.items():
        y = R["tasks"][R["multi"]][0]
        for X in range(1, int(y.max()) + 1):
            for sp in SPLITS:
                keys += [(("open", X), rig, sp, f) for f in range(len(R["folds"][sp]))]
    cost = {"MAFAULDA": 3, "Fraunhofer": 2, "Ottawa": 1}
    return sorted(keys, key=lambda k: -cost[k[1]])                # slowest first, for load balance


# ----------------------------------------------------------------------------- scoring

def bal(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def med7(P, t):
    return float(np.median([bal(p, t) for p in P]))


def row_weights(rig, idx, t, seed):
    """(N_BOOT, m) bootstrap weight of every scored row: blocks resampled with replacement within each class,
    number of blocks per class fixed."""
    blk = SHM.blocks_for(rig, idx)                                # (m,)
    rng = np.random.default_rng(seed)
    w = np.zeros((N_BOOT, len(idx)))
    for c in np.unique(t):
        ix = np.flatnonzero(t == c)
        bl = np.unique(blk[ix], return_inverse=True)[1]           # (m_c,)
        nb = int(bl.max()) + 1
        cnt = rng.multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT)   # (B, nb) times each block is drawn
        w[:, ix] = cnt[:, bl]
    return w


def boot_med7(P, t, w):
    """(B,) median over the seven models of balanced accuracy on each bootstrap draw."""
    hit = (P.T == t[:, None]).astype(float)                       # (m, 7)
    acc = np.mean([(w[:, t == c] @ hit[t == c]) / w[:, t == c].sum(1)[:, None] for c in np.unique(t)], 0)
    return np.median(acc, 1)


def rate_boot(E, S, w):
    """(B, 7) bootstrap rate of event E (m, 7) over rows S (m,) bool."""
    return (w[:, S] @ E[S].astype(float)) / w[:, S].sum(1)[:, None]


def pct(v, q):
    return [round(float(x), 4) for x in np.percentile(v, q)]


def family_summary(preds, t, w, ref=None):
    """preds: list of P (7, m) over placements. -> point (median over placements of median-of-7), spread over
    placements, block interval of the median over placements, and the paired difference from ref = (point, (B,))."""
    pts = np.array([med7(P, t) for P in preds])
    bm = np.median(np.stack([boot_med7(P, t, w) for P in preds]), 0)    # (B,)
    out = {"median": round(float(np.median(pts)), 4), "ci": pct(bm, [2.5, 97.5]), "n_place": len(preds),
           "place_min": round(float(pts.min()), 4), "place_p10": round(float(np.percentile(pts, 10)), 4),
           "place_p90": round(float(np.percentile(pts, 90)), 4), "place_max": round(float(pts.max()), 4),
           "per_place": [round(float(v), 4) for v in pts]}
    if len(preds) == 1:
        accs = [bal(p, t) for p in preds[0]]
        out.update({"acc": [round(v, 4) for v in accs], "min": round(min(accs), 4), "max": round(max(accs), 4)})
    if ref is not None:
        d = bm - ref[1]
        out["vs_all"] = {"diff": round(out["median"] - ref[0], 4), "ci": pct(d, [2.5, 97.5])}
    return out, bm


def enough_k(rows, tol):
    """Smallest k in K_LIST from which on (every larger k too) median >= all - tol and p10 >= all - 2 tol."""
    ok = [r["median"] >= r["all"] - tol and r["p10"] >= r["all"] - 2 * tol for r in rows]
    for i in range(len(rows)):
        if all(ok[i:]):
            return rows[i]["k"]
    return "all"


# ----------------------------------------------------------------------------- checks

def _js(name):
    try:
        return json.loads((HERE.parent / name).read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))
    except Exception as e:                                        # another job may be rewriting it
        return {"_error": repr(e)}


def checks():
    out = {}
    fh, mf, ot = RIGS["Fraunhofer"], RIGS["MAFAULDA"], RIGS["Ottawa"]
    # 1. the vectorised local line is the published smoother on all three rigs
    out["curve_vs_fh_study"] = float(np.abs(fh["X"] - local_line(fh["X"][FH.REF], FH.LS[FH.REF], FH.LS)
                                            - FH.RECIPES["hertz bands - run-up"]).max())
    ref = mf["folds"]["slow -> fast"][0][2]
    g = local_line(mf["X"][ref], AT.LS[ref], AT.LS)
    out["curve_vs_attempts_nonref"] = float(np.abs(g - AT.healthy_curve(mf["X"], ref))[~ref].max())
    r_ot = ot["folds"]["slow -> fast"][0][2]
    out["curve_vs_ottawa"] = float(np.abs(local_line(ot["X"][r_ot], OT.LS[r_ot], OT.LS) - OT.healthy_curve(ot["X"], r_ot)).max())
    # 2. rule R at k = all uses h = 0.04 everywhere
    out["h_rule_at_all"] = {rig: [h_rule(R["s"][fo[2]]) for sp in SPLITS for fo in R["folds"][sp]] for rig, R in RIGS.items()}
    assert all(v == BW for vs in out["h_rule_at_all"].values() for v in vs)
    # 3. k = 1 is raw: one constant subtracted from every row is undone by the training-row z-score
    a, b, _ = fh["folds"]["slow -> fast"][0]
    X1 = fh["X"] - fh["X"][np.flatnonzero(FH.REF)[17]]
    za = lambda Z: np.r_[(Z[a] - Z[a].mean(0)) / Z[a].std(0), (Z[b] - Z[a].mean(0)) / Z[a].std(0)]
    out["k1_equals_raw"] = float(np.abs(za(X1) - za(fh["X"])).max())
    # 4. toy: a true power law, x = 2 s + 1 + 0.5 [fault]; a 2-point line recovers it exactly, also far outside
    rng = np.random.default_rng(SEED)
    s_t = rng.uniform(1.0, 1.6, 400)                              # (400,) log10 speed
    fault = rng.random(400) < 0.5
    x_t = (2 * s_t + 1 + 0.5 * fault)[:, None]                    # (400, 1)
    s_r, x_r = np.array([1.10, 1.20]), (2 * np.array([1.10, 1.20]) + 1)[:, None]
    res = x_t - curve_R(x_r, s_r, s_t)
    out["toy_line_resid_healthy_max"] = float(np.abs(res[~fault]).max())
    out["toy_line_resid_fault"] = [float(res[fault].min()), float(res[fault].max())]
    g_kh = local_line(x_r, s_r, np.array([1.15, 1.30, 1.45, 1.60]))[:, 0]
    out["toy_kernel_h004_two_points_at_1.15_1.30_1.45_1.60_true"] = [round(float(v), 4) for v in g_kh] + \
        [round(float(2 * q + 1), 4) for q in (1.15, 1.30, 1.45, 1.60)]
    # 5. placements: unique, size k; with u = 0.5 the targets are evenly spaced
    sr = FH.LS[FH.REF]
    out["placement_ok"] = all(len(np.unique(systematic(sr, k, u))) == k for k in K_SPARSE for u in (0.0, 0.37, 0.99))
    pk = sr[systematic(sr, 5, 0.5)]
    out["placement_gaps_k5_u0.5"] = [round(float(v), 4) for v in np.diff(np.sort(pk))]
    # 6. extend is continuous at the edge and equals the kernel inside
    keep = cover_keep(FH.LS, a, b, FH.REF, "slow -> fast", 0.0)
    e = FH.LS[keep].max()
    q = np.array([e - 0.05, e, e + 1e-9])
    ge, gk = curve_cov(fh["X"][keep], FH.LS[keep], q, "extend"), local_line(fh["X"][keep], FH.LS[keep], q)
    out["extend_minus_kernel_inside_and_edge"] = float(np.abs(ge - gk).max())
    # 7. PCA residual orthogonal to the removed axes (k = 5 rows)
    m5 = choose(FH.REF, FH.LS, 5, 0, (0, 0, 0))
    Rz, kk = pca_resid(fh["X"], fh["X"][m5])
    mu, sd, V, lam = SHM.pca_basis(fh["X"][m5])
    out["pca_k5_components"] = kk
    out["pca_resid_orthogonal"] = float(np.abs(Rz @ V[:, :kk]).max())
    # 8. every scored row in exactly one block; blocks never span recordings
    nb = {}
    for rig, R in RIGS.items():
        for sp in SPLITS:
            idx = np.concatenate([np.flatnonzero(fo[1]) for fo in R["folds"][sp]])
            blk = SHM.blocks_for(rig, idx)
            nb[f"{rig} {sp}"] = [len(idx), int(len(np.unique(blk)))]
    out["scored_rows_blocks"] = nb
    out["session_ranges"] = {"eval_pass1_rpm": [round(float(10 ** LO_E)), round(float(10 ** HI_E))],
                             "n_E1": int(E1.sum()), "n_D1_cut": int(D1.sum()),
                             "train_rows_cut": {sp: int(sess_rows(sp)[0].sum()) for sp in SPLITS},
                             "scored_rows": {sp: int(sess_rows(sp)[1].sum()) for sp in SPLITS}}
    return out


def published():
    """Model-by-model published accuracies for raw and minus run-up (and PCA on MAFAULDA)."""
    F, A, O, B, S = _js("fhdata.js"), _js("attemptdata.js"), _js("ottawadata.js"), _js("baselinedata.js"), _js("shmdata.js")
    fhn = {"slow -> fast": "dev slow -> eval fast", "fast -> slow": "dev fast -> eval slow"}
    mfn = {"slow -> fast": "slow to fast", "fast -> slow": "fast to slow"}
    pub = {}
    for sp in SPLITS:
        for t in ("detect", "five-way"):
            pub[("Fraunhofer", t, sp, "R")] = list(F["results"][t]["hertz bands - run-up"][fhn[sp]]["acc"].values())
            pub[("Fraunhofer", t, sp, "raw")] = list(F["results"][t]["hertz bands"][fhn[sp]]["acc"].values())
            pub[("Ottawa", t, sp, "R")] = list(O["results"][t]["hertz bands - run-up"][f"held-out trial, {sp}"]["acc"].values())
            pub[("Ottawa", t, sp, "raw")] = list(O["results"][t]["hertz bands"][f"held-out trial, {sp}"]["acc"].values())
        for t in ("imbalance", "six-way"):
            try:
                pub[("MAFAULDA", t, sp, "R")] = list(A["attempt3"][t]["hertz bands"][mfn[sp]]["ref"].values())
                pub[("MAFAULDA", t, sp, "raw")] = list(A["attempt3"][t]["hertz bands"][mfn[sp]]["raw"].values())
            except Exception:
                pass
            try:
                pub[("MAFAULDA", t, sp, "R (baselinedata)")] = B["results"]["MAFAULDA"][t][sp]["runup"]["acc"]
                acc = S["results"]["MAFAULDA"][t][sp]["pca_runup"]["acc"]
                pub[("MAFAULDA", t, sp, "PCA (shmdata)")] = list(acc.values()) if isinstance(acc, dict) else acc
            except Exception:
                pass
    return pub


def reproduce(preds):
    pub = published()
    cfg_of = {"R": ("R", "all", 0), "raw": ("raw",), "R (baselinedata)": ("R", "all", 0), "PCA (shmdata)": ("PCA", "all", 0)}
    out = []
    for (rig, task, sp, which), acc in pub.items():
        P, idx = cell_pred(preds, cfg_of[which], rig, task, sp)
        t = RIGS[rig]["tasks"][task][0][idx]
        mine = [round(bal(p, t), 4) for p in P]
        out.append({"rig": rig, "task": task, "split": sp, "what": which, "mine": mine, "published": acc,
                    "max_abs_diff": round(float(np.abs(np.array(mine) - np.array(acc)).max()), 4)})
    return out


def cell_pred(preds, cfg, rig, task, sp):
    """Pool folds -> P (7, m), idx (m,)."""
    parts = [preds[(cfg, rig, sp, f)][task] for f in range(len(RIGS[rig]["folds"][sp]))]
    return np.concatenate([p for p, _ in parts], 1), np.concatenate([i for _, i in parts])


# ----------------------------------------------------------------------------- analyses

def analyse_budget(preds, W):
    out, rule = {}, {}
    for rig, R in RIGS.items():
        for task in R["tasks"]:
            for sp in SPLITS:
                P_all, idx = cell_pred(preds, ("R", "all", 0), rig, task, sp)
                t = R["tasks"][task][0][idx]
                w = W[(rig, task, sp)]
                cell = {"chance": CHANCE[task], "n_test": int(len(idx))}
                for arm in ("R", "PCA", "KH"):
                    allc = ("R" if arm == "KH" else arm, "all", 0)
                    a_sum, a_bm = family_summary([cell_pred(preds, allc, rig, task, sp)[0]], t, w)
                    ref = (a_sum["median"], a_bm)
                    rows = {}
                    r_sum, _ = family_summary([cell_pred(preds, ("raw",), rig, task, sp)[0]], t, w, ref)
                    rows["1"] = r_sum
                    nP = N_PLACE_KH if arm == "KH" else N_PLACE
                    for k in K_SPARSE:
                        ps = [cell_pred(preds, (arm, k, p), rig, task, sp)[0] for p in range(nP)]
                        rows[str(k)], _ = family_summary(ps, t, w, ref)
                        if arm in ("R", "KH"):
                            rows[f"{k} end"], _ = family_summary([cell_pred(preds, (arm, k, "end"), rig, task, sp)[0]], t, w, ref)
                    rows["all"] = a_sum
                    cell[arm] = rows
                    if arm != "KH":
                        seq = [{"k": k, "median": rows[str(k)]["median"], "p10": rows[str(k)]["place_p10"],
                                "all": a_sum["median"]} for k in K_LIST]
                        for tol in TOLS:
                            rule.setdefault(arm, {}).setdefault(f"{tol}", {})[f"{rig} | {task} | {sp}"] = enough_k(seq, tol)
                out.setdefault(rig, {}).setdefault(task, {})[sp] = cell
    # per rig and overall: the largest enough-k over the cells (k = "all" counts as larger than 13)
    order = {k: i for i, k in enumerate(K_LIST + ["all"])}
    summ = {}
    for arm in rule:
        for tol, cells in rule[arm].items():
            by = {}
            for key, k in cells.items():
                by.setdefault(key.split(" | ")[0], []).append(k)
            summ.setdefault(arm, {})[tol] = {**{rig: max(v, key=order.get) for rig, v in by.items()},
                                             "all rigs": max(cells.values(), key=order.get)}
    return out, {"cells": rule, "summary": summ}


def cov_info(rig, sp, c, rows):
    """Achieved coverage (share of the task's scored rows inside the kept run-up's range) and each scored row's
    distance beyond it (% of speed), folds pooled in the order of cell_pred."""
    R = RIGS[rig]
    s = R["s"]
    ins, dist = [], []
    for a, b, ref in R["folds"][sp]:
        keep = cover_keep(s, a, b, ref, sp, c)                    # cut on the fold's own rows, as design_X does
        lo, hi = s[keep].min(), s[keep].max()
        sb = s[np.flatnonzero(b & rows)]
        d = np.maximum(0, np.maximum(lo - sb, sb - hi))           # (m_f,) decades beyond the kept range
        ins.append(d == 0)
        dist.append(100 * (10 ** d - 1))
    return np.concatenate(ins), np.concatenate(dist)


def analyse_coverage(preds, W):
    out, bins = {}, {}
    for rig, R in RIGS.items():
        for task in R["tasks"]:
            y = R["tasks"][task][0]
            pooled = {rule: [] for rule in COV_RULES}             # (correct (m, 7), t (m,), dist (m,)) per c, split
            for sp in SPLITS:
                P_all, idx = cell_pred(preds, ("R", "all", 0), rig, task, sp)
                t = y[idx]
                w = W[(rig, task, sp)]
                a_sum, a_bm = family_summary([P_all], t, w)
                cell = {"all": a_sum, "chance": CHANCE[task]}
                bms = {}
                for rule in COV_RULES:
                    for c in C_LIST:
                        P, idx2 = cell_pred(preds, ("cov", rule, c), rig, task, sp)
                        assert np.array_equal(idx, idx2)
                        sm, bm = family_summary([P], t, w, (a_sum["median"], a_bm))
                        inside, dist = cov_info(rig, sp, c, R["tasks"][task][1])
                        sm["achieved"] = round(float(inside.mean()), 4)
                        cell.setdefault(rule, {})[str(c)] = sm
                        bms[(rule, c)] = bm
                        pooled[rule].append(((P.T == t[:, None]), t, dist))
                # primary: softening at c = 0, and the cliff
                d = bms[("extend", 0.0)] - bms[("kernel", 0.0)]
                cell["softening_extend_minus_kernel_c0"] = {
                    "diff": round(cell["extend"]["0.0"]["median"] - cell["kernel"]["0.0"]["median"], 4), "ci": pct(d, [2.5, 97.5])}
                for rule in ("flat", "line", "pca"):
                    d = bms[(rule, 0.0)] - bms[("kernel", 0.0)]
                    cell[f"{rule}_minus_kernel_c0"] = {
                        "diff": round(cell[rule]["0.0"]["median"] - cell["kernel"]["0.0"]["median"], 4), "ci": pct(d, [2.5, 97.5])}
                d = bms[("kernel", 1.0)] - bms[("kernel", 0.0)]
                cell["cliff_kernel_c1_minus_c0"] = {
                    "diff": round(cell["kernel"]["1.0"]["median"] - cell["kernel"]["0.0"]["median"], 4), "ci": pct(d, [2.5, 97.5])}
                out.setdefault(rig, {}).setdefault(task, {})[sp] = cell
            # distance bins, both directions and every c pooled
            for rule in COV_RULES:
                H = np.concatenate([h for h, _, _ in pooled[rule]])   # (M, 7)
                T = np.concatenate([tt for _, tt, _ in pooled[rule]])
                Dd = np.concatenate([dd for _, _, dd in pooled[rule]])
                lab = np.where(Dd == 0, 0, np.digitize(Dd, DIST_EDGES[1:], right=True) + 1)   # 0 inside, 1..5
                row = {}
                for bi, name in enumerate(DIST_LABELS):
                    m = lab == bi
                    cls, cnt = np.unique(T[m], return_counts=True)
                    if (cnt >= 5).sum() < 2:
                        row[name] = None
                        continue
                    good = cls[cnt >= 5]
                    acc = np.mean([H[m & (T == c)].mean(0) for c in good], 0)   # (7,)
                    row[name] = {"acc": round(float(np.median(acc)), 4), "n": int(m.sum())}
                inside = row["inside"]["acc"] if row["inside"] else None
                safe = "none"
                if inside is not None:
                    for name, edge in zip(DIST_LABELS[1:], ["5%", "10%", "20%", "40%", "any"]):
                        if row[name] is None:
                            continue
                        if row[name]["acc"] >= inside - 0.05:
                            safe = edge
                        else:
                            break
                row["safe_within_0.05"] = safe
                bins.setdefault(rig, {}).setdefault(task, {})[rule] = row
    return out, bins


def analyse_session(preds, Wsess):
    out = {}
    for task in ("detect", "five-way"):
        y = FH.TASKS[task]
        for sp in SPLITS:
            P0, idx = cell_pred(preds, ("sess", "train", "R"), "Fraunhofer", task, sp)
            t = y[idx]
            w = Wsess[(task, sp)]
            cell = {"n_test": int(len(idx)), "chance": CHANCE[task]}
            for arm in ("R", "PCA"):
                base, bbm = family_summary([cell_pred(preds, ("sess", "train", arm), "Fraunhofer", task, sp)[0]], t, w)
                ref = (base["median"], bbm)
                cell[arm] = {r: family_summary([cell_pred(preds, ("sess", r, arm), "Fraunhofer", task, sp)[0]], t, w,
                                               None if r == "train" else ref)[0] for r in SESS_REFS}
            ref = (cell["R"]["train"]["median"], family_summary([P0], t, w)[1])
            for mode in ("shift", "ownR"):
                rows = {}
                for k in SESS_K:
                    ps = [cell_pred(preds, ("sessk", mode, k, p), "Fraunhofer", task, sp)[0] for p in range(N_PLACE)]
                    rows[str(k)] = family_summary(ps, t, w, ref)[0]
                if mode == "shift":
                    rows["all"] = family_summary([cell_pred(preds, ("sessk", "shift", "all", 0), "Fraunhofer", task, sp)[0]],
                                                 t, w, ref)[0]
                cell[f"k_{mode}"] = rows
            out.setdefault(task, {})[sp] = cell
    return out


def stage1_flags(rig, sp):
    """Scored rows (folds pooled, cell_pred order) -> (flag (m,), score (m,), threshold per fold)."""
    R = RIGS[rig]
    X, s, g = R["X"], R["s"], R["group"]
    flags, scores, thr = [], [], []
    for a, b, ref in R["folds"][sp]:
        r = X - local_line(X[ref], s[ref], s)                     # (n, d) published curve
        h = a & (g == 0)                                          # healthy training rows
        sd = r[h].std(0) + 1e-12
        sc = ((r / sd) ** 2).mean(1)                              # (n,)
        tau = float(np.percentile(sc[h], FA_Q))
        bi = np.flatnonzero(b)
        flags.append(sc[bi] > tau)
        scores.append(sc[bi])
        thr.append(round(tau, 4))
    return np.concatenate(flags), np.concatenate(scores), thr


def two_stage_rates(P, t, flag, w, fault_rows=None):
    """Median of 7: missed faults and false alarms for the classifier, stage 1 and the two-stage alarm, and block
    intervals of (two-stage - classifier)."""
    F = (t > 0) if fault_rows is None else fault_rows
    Hh = t == 0
    clf_alarm = (P != 0).T                                        # (m, 7)
    two = clf_alarm | flag[:, None]
    s1 = np.repeat(flag[:, None], P.shape[0], 1)
    out = {}
    for name, E in (("classifier", clf_alarm), ("stage1", s1), ("two_stage", two)):
        out[name] = {"missed": round(float(np.median((~E[F]).mean(0))), 4),
                     "false_alarm": round(float(np.median(E[Hh].mean(0))), 4)}
    dm = np.median(rate_boot(~two, F, w), 1) - np.median(rate_boot(~clf_alarm, F, w), 1)
    df = np.median(rate_boot(two, Hh, w), 1) - np.median(rate_boot(clf_alarm, Hh, w), 1)
    out["two_minus_clf"] = {"missed": {"diff": round(out["two_stage"]["missed"] - out["classifier"]["missed"], 4),
                                       "ci": pct(dm, [2.5, 97.5])},
                            "false_alarm": {"diff": round(out["two_stage"]["false_alarm"] - out["classifier"]["false_alarm"], 4),
                                            "ci": pct(df, [2.5, 97.5])}}
    out["n_fault_rows"], out["n_healthy_rows"] = int(F.sum()), int(Hh.sum())
    return out


def analyse_two_stage(preds, W):
    closed, opened = {}, {}
    for rig, R in RIGS.items():
        for sp in SPLITS:
            flag, score, thr = stage1_flags(rig, sp)
            for task in R["tasks"]:
                P, idx = cell_pred(preds, ("R", "all", 0), rig, task, sp)
                full_idx = np.concatenate([np.flatnonzero(fo[1]) for fo in R["folds"][sp]])
                keep = np.isin(full_idx, idx)                     # task rows (MAFAULDA imbalance: y <= 1)
                t = R["tasks"][task][0][idx]
                c = two_stage_rates(P, t, flag[keep], W[(rig, task, sp)])
                c["threshold"] = thr
                closed.setdefault(rig, {}).setdefault(task, {})[sp] = c
            task = R["multi"]
            y = R["tasks"][task][0]
            per = {}
            Ms, Mc, Fs, Fc = [], [], [], []
            for X in range(1, int(y.max()) + 1):
                P, idx = cell_pred(preds, ("open", X), rig, task, sp)
                t = y[idx]
                r = two_stage_rates(P, t, flag, W[(rig, task, sp)], fault_rows=(t == X))
                per[str(X)] = {k: r[k] for k in ("classifier", "stage1", "two_stage", "two_minus_clf", "n_fault_rows")}
                # pooled over left-out classes: each left-out row once, scored by the model trained without it
                clf = (P != 0).T
                Ms.append((~(clf | flag[:, None]))[t == X])
                Mc.append((~clf)[t == X])
                Fs.append((clf | flag[:, None])[t == 0])
                Fc.append(clf[t == 0])
            pooled = {"missed_classifier": round(float(np.median(np.concatenate(Mc).mean(0))), 4),
                      "missed_two_stage": round(float(np.median(np.concatenate(Ms).mean(0))), 4),
                      "false_alarm_classifier": round(float(np.median(np.mean([f.mean(0) for f in Fc], 0))), 4),
                      "false_alarm_two_stage": round(float(np.median(np.mean([f.mean(0) for f in Fs], 0))), 4)}
            opened.setdefault(rig, {})[sp] = {"task": task, "per_left_out": per, "pooled": pooled}
    return closed, opened


# ----------------------------------------------------------------------------- main

def run(keys, workers=WORKERS):
    preds, secs = {}, {}
    t0 = time.time()
    with Pool(workers) as pool:
        for i, (key, out, dt) in enumerate(pool.imap_unordered(job, keys, chunksize=1), 1):
            preds[key], secs[key] = out, dt
            if i % 50 == 0 or i == len(keys):
                print(f"{time.time() - t0:6.0f}s  {i}/{len(keys)} jobs", flush=True)
    return preds, secs


def weights_all():
    W = {}
    n = 0
    for rig, R in RIGS.items():
        for task in R["tasks"]:
            for sp in SPLITS:
                y, rows = R["tasks"][task]
                idx = np.concatenate([np.flatnonzero(fo[1] & rows) for fo in R["folds"][sp]])
                W[(rig, task, sp)] = row_weights(rig, idx, y[idx], [SEED, n])
                n += 1
    Ws = {}
    for task in ("detect", "five-way"):
        for sp in SPLITS:
            idx = np.flatnonzero(sess_rows(sp)[1])
            Ws[(task, sp)] = row_weights("Fraunhofer", idx, FH.TASKS[task][idx], [SEED, n])
            n += 1
    return W, Ws


def main():
    t0 = time.time()
    ck = checks()
    print(f"{time.time() - t0:5.0f}s checks", json.dumps(ck), flush=True)
    if "--checks" in sys.argv:
        keys = [(cfg, rig, sp, f) for cfg in (("raw",), ("R", "all", 0), ("PCA", "all", 0)) for rig, R in RIGS.items()
                for sp in SPLITS for f in range(len(R["folds"][sp]))]
        preds, _ = run(keys)
        for row in reproduce(preds):
            print(f"  {row['rig']:10} {row['task']:9} {row['split']:12} {row['what']:18} max |mine - published| "
                  f"{row['max_abs_diff']:.4f}")
        return
    keys = all_keys()
    cache = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else None
    if cache and Path(cache).exists():                            # predictions from an earlier identical run
        with open(cache, "rb") as fh_:
            preds, secs, t_fit = pickle.load(fh_)
        print(f"loaded {len(preds)} job predictions from {cache}", flush=True)
    else:
        print(f"{len(keys)} jobs, {WORKERS} workers", flush=True)
        preds, secs = run(keys)
        t_fit = time.time() - t0
        if cache:
            with open(cache, "wb") as fh_:
                pickle.dump((preds, secs, t_fit), fh_)
    out = analyse(preds, secs, keys, t_fit, ck, t0)
    (HERE.parent / "budgetdata.js").write_text("window.BUDGET = " + json.dumps(out) + ";\n", encoding="utf-8")
    report(out)


def analyse(preds, secs, keys, t_fit, ck, t0):
    rep = reproduce(preds)
    W, Ws = weights_all()
    budget, rule = analyse_budget(preds, W)
    cov, bins = analyse_coverage(preds, W)
    sess = analyse_session(preds, Ws)
    closed, opened = analyse_two_stage(preds, W)
    out = {"prereg": {"k_list": K_LIST, "k_line_max": K_LINE_MAX, "bw": BW, "n_place": N_PLACE, "n_place_kh": N_PLACE_KH,
                      "c_list": C_LIST, "cov_rules": COV_RULES, "sess_refs": SESS_REFS, "sess_k": SESS_K, "tols": TOLS,
                      "dist_labels": DIST_LABELS, "fa_q": FA_Q, "n_boot": N_BOOT, "seed": SEED},
           "models": {rig: {t: list(models(rig, t)) for t in R["tasks"]} for rig, R in RIGS.items()},
           "run_up_sizes": {rig: [int(fo[2].sum()) for sp in SPLITS for fo in R["folds"][sp]] for rig, R in RIGS.items()},
           "checks": ck, "reproduce": rep, "budget": budget, "rule": rule, "coverage": cov, "distance": bins,
           "session": sess, "two_stage_closed": closed, "two_stage_open": opened,
           "seconds_fit": round(t_fit), "cpu_seconds": round(sum(secs.values())), "n_jobs": len(keys),
           "seconds": round(time.time() - t0)}
    return out


def report(o):
    print("\nreproduction, max |mine - published| per model:")
    for r in o["reproduce"]:
        print(f"  {r['rig']:10} {r['task']:9} {r['split']:12} {r['what']:18} {r['max_abs_diff']:.4f}")
    for arm in ("R", "PCA", "KH"):
        print(f"\n== budget, arm {arm}: median over placements [10th-90th placement] (k = all)")
        for rig, T in o["budget"].items():
            for task, S in T.items():
                for sp, c in S.items():
                    rows = c[arm]
                    print(f"  {rig:10} {task:9} {sp:12}" + "".join(
                        f" k{k}:{rows[k]['median']:.2f}[{rows[k]['place_p10']:.2f}-{rows[k]['place_p90']:.2f}]"
                        for k in ["1", *map(str, K_SPARSE), "all"] if k in rows) +
                        ("  end:" + " ".join(f"{rows[f'{k} end']['median']:.2f}" for k in K_SPARSE) if f"2 end" in rows else ""))
    print("\nrule of thumb (smallest enough k):", json.dumps(o["rule"]["summary"]))
    print("\n== coverage: median-of-7 at c = 0 / 0.25 / 0.5 / 0.75 / 1.0  (achieved coverage at c)")
    for rig, T in o["coverage"].items():
        for task, S in T.items():
            for sp, c in S.items():
                for rule in COV_RULES:
                    print(f"  {rig:10} {task:9} {sp:12} {rule:7}" + "".join(
                        f" {c[rule][str(x)]['median']:.2f}({c[rule][str(x)]['achieved']:.2f})" for x in C_LIST) +
                        f"   all {c['all']['median']:.2f}")
                print(f"      softening extend-kernel c0 {c['softening_extend_minus_kernel_c0']}  cliff {c['cliff_kernel_c1_minus_c0']}")
    print("\n== distance beyond the healthy reference (both directions, every c):")
    for rig, T in o["distance"].items():
        for task, D in T.items():
            for rule, row in D.items():
                print(f"  {rig:10} {task:9} {rule:7}" + "".join(
                    f" {nm}:{row[nm]['acc']:.2f}" if row[nm] else f" {nm}:-" for nm in DIST_LABELS) + f"  safe {row['safe_within_0.05']}")
    print("\n== session of the reference (Fraunhofer, matched speed range)")
    for task, S in o["session"].items():
        for sp, c in S.items():
            for arm in ("R", "PCA"):
                print(f"  {task:9} {sp:12} {arm:3}" + "".join(f" {r}:{c[arm][r]['median']:.2f}" for r in SESS_REFS))
            for mode in ("shift", "ownR"):
                print(f"  {task:9} {sp:12} k_{mode}" + "".join(f" k{k}:{v['median']:.2f}[{v['place_p10']:.2f}]" for k, v in c[f"k_{mode}"].items()))
    print("\n== two-stage, closed set (median of 7): missed / false alarm")
    for rig, T in o["two_stage_closed"].items():
        for task, S in T.items():
            for sp, c in S.items():
                print(f"  {rig:10} {task:9} {sp:12}" + "".join(f" {n}:{c[n]['missed']:.2f}/{c[n]['false_alarm']:.2f}"
                                                              for n in ("classifier", "stage1", "two_stage")))
    print("\n== two-stage, open set (left-out fault rows missed / healthy false alarms)")
    for rig, S in o["two_stage_open"].items():
        for sp, c in S.items():
            print(f"  {rig:10} {sp:12} {json.dumps(c['pooled'])}")
            for X, r in c["per_left_out"].items():
                print(f"      left out {X}: clf {r['classifier']['missed']:.2f}  two-stage {r['two_stage']['missed']:.2f}  "
                      f"stage1 {r['stage1']['missed']:.2f}")
    print(f"\n{o['n_jobs']} jobs, {o['cpu_seconds']} CPU s, {o['seconds']} s wall")


if __name__ == "__main__":
    main()
