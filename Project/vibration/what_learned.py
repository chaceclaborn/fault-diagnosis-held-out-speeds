"""What did the models actually learn? Grouped permutation importance on three rigs, every feature labelled by how much
it tracks speed, how well it separates the classes at a fixed speed, and whether it sits at the fault's own frequency.

Run:  .venv/Scripts/python.exe Project/vibration/what_learned.py      (about 3 minutes: 312 jobs, 4 workers x 2 threads)
Reads the same features as baselines.py / baselines_shm.py (fh_features.npz, features_all.npz, ottawa_features.npz)
through their modules; rows, run-ups, splits, scored rows and the seven models are imported, not copied.
Writes Project/learndata.js (window.LEARN). Changes no existing script, *data.js or notebook.

Question. The project's frame is "does a fault detector learn the fault, or quirks of its training data?". Accuracy
says how much a model loses under a held-out speed or session; it doesn't say what the model was using. This measures
it directly: which feature groups each trained model relies on, and whether those are speed-tracking (shortcut)
features or fault-physics features, for the raw recipe and for the healthy-run-up recipes.

PRE-REGISTRATION (written 2026-11-14 before any importance was computed; nothing is tuned on a test split; every
setting below was fixed before the first run and none was changed after it)

  Cells (training rows -> held-out-speed test rows), all detection tasks:
    MAFAULDA   healthy vs imbalance. baselines.RIGS: the runs that are not run-up runs (attempts.USE), slow half ->
               fast half and the reverse at the median speed. zoo's seven binary models.
    Fraunhofer detect (healthy vs unbalanced). baselines.RIGS: development steps of one speed half (1,479 RPM cut) ->
               evaluation steps of the other half (new session and new speeds). fh_study's seven models. Scored rows
               = baselines' (its 5 healthy anchor steps dropped), so held-out accuracies equal shmdata.js.
    Ottawa     detect (healthy vs any bearing fault). baselines_shm.ott_fold: held-out trial, speed halves at
               20.3 Hz, 3 outer folds pooled, each fold's run-up from its training trials. fh_study's seven models.
               Scored rows = baselines_shm's.
    Session    Fraunhofer detect, every development step (all speeds) -> every evaluation step ("same speeds").
               The only shift is the recording session. Used for the DC-offset question, not for H1-H3.
  Recipes (the base features are hertz bands, the recipe behind every headline):
    raw        hertz bands (MAFAULDA 6 ch x 20 bands, 0-1,000 Hz; Fraunhofer 3 x 20; Ottawa 1 x 30 log bands)
    runup      minus healthy run-up: the published residual (attempts / fh_study / ottawa_study healthy_curve)
    pca        PCA projection on the run-up (baselines_shm.pca_project: run-up z-score, top-k PCs at 90% removed)
    env, env_runup (Ottawa only)  envelope orders raw and minus run-up: the recipe whose features physics names
               (peaks at FTF, BSF, 2BSF, BPFO, 2BPFO, BPFI, 2BPFI and 1x, plus envelope RMS, in 3 envelope bands)
    raw_dc, runup_dc (session cell only)  the same plus the 3 accelerometer DC offsets (channel means)
    raw_col, runup_col, pca_col (MAFAULDA only)  the same features, every column its own group (robustness)
  Every recipe: z-score with the fitting rows' mean and spread, then the seven models with their published settings.

  Importance (primary): grouped permutation importance on held-out rows from the TRAINING distribution.
    5-fold cross-fitting inside the cell's training rows. Whole units are dealt to folds within each class /
    configuration (MAFAULDA: one run; Fraunhofer: 5 consecutive set points of one configuration's recording, both
    passes; Ottawa: one recording). Fit on 4 folds, predict the 5th, then predict it again with one group's columns
    permuted (one row permutation shared by every column of the group), R = 10 permutations per group.
    importance_g = BA(pooled out-of-fold predictions) - mean_r BA(pooled predictions with group g permuted, repeat r)
    BA = balanced accuracy. Ottawa pools the out-of-fold rows of its 3 outer folds.
  Grouping rule: one group = one frequency band across every accelerometer channel (MAFAULDA 20 groups, Fraunhofer
    20, Ottawa 30); envelope orders: one group = one envelope line across the 3 envelope bands (9 groups); the DC
    offsets are one group. Reason: the same band on different channels carries the same physics and is strongly
    correlated, so permuting one channel alone would understate it (checked: grouping_check).
  Secondary importances
    cond    speed-conditional permutation (Strobl et al. 2008 style): permute only within 5 equal-count log-speed bins
            of the held-out fold, so a feature's link to speed survives and only its link to the label beyond speed
            is broken.
    shift   importance under the shift: the full-training-set model (= the published model) permuted on the
            held-out-speed test rows. Negative = the model's use of that group hurts it at the new speeds.
    weights logistic regression and linear SVM (the class-1 model), fit on the training rows' z-scored features, so
            |w| is a standardized coefficient. Group share = sum |w_j| over the group / sum |w|.
  Labels per group, computed on the recipe's features as the model sees them (column mean over the group):
    speed-ness   s_g = |Pearson r(feature, log10 speed)| on healthy rows that are not run-up rows, over the whole
                 speed range (MAFAULDA: the 24 healthy non-run-up runs; Fraunhofer: the 161 development pass-2 healthy
                 steps; Ottawa: the training trials' healthy windows outside the run-up recording). Healthy rows only;
                 no fault label of a test half is used. Variant speed_train: the training half's healthy rows only.
    band speed-ness  s_g of the RAW band, attached to the same group in every recipe: which bands, not what the
                 recipe did to them.
    fault-ness   f_g = |d|, d the speed-adjusted standardized mean difference, fault minus healthy, on the cell's
                 training rows: 5 equal-count log-speed bins; d = sum_b h_b (m1_b - m0_b) / sum_b h_b / s_pool,
                 h_b = n0 n1 / (n0 + n1), s_pool the pooled within-(bin, class) SD; a bin with < 2 rows of either class
                 is skipped.
    physics      p_g = share of the training rows whose fault frequency lies in the group's band. Unbalance: the 1x
                 or 2x shaft line. Bearings (ER16K, ottawa_features.DEFECT): BSF, BPFO, BPFI or their 2x. Envelope
                 orders: 1 for the six defect lines, 0 for FTF, 1x and envelope RMS. DC: 0.
  Summary scores per model: w_g = max(imp_g, 0) / sum max(imp, 0); undefined (left out of medians and counted) when
    no group has positive importance.
      shortcut score S = sum w_g s_g        shortcut share = sum w_g [s_g >= 0.5]
      fault score    F = sum w_g f_g        physics share  P = sum w_g p_g        band shortcut S_band = sum w_g s_band_g
    each beside its pool value (the plain mean over groups: what spreading importance evenly would give).
  Intervals: 1,000 bootstrap draws of the held-out units within class (the fold units above), shared by every recipe
    and model of a cell, so recipe differences are paired; labels held fixed; the median of the seven models per draw.
  Hypotheses (directions fixed now)
    H1  raw hertz bands rely mostly on speed-tracking features: median-model shortcut share > 0.5 in each of the 6
        held-out-speed training sets.
    H2  the run-up moves importance toward fault physics: physics share P(minus run-up) > P(raw), median model, paired
        interval above 0, per cell. S(minus run-up) < S(raw) is expected by construction (the residual has its healthy
        speed trend removed); it is reported as a sanity check, not as evidence. S_band is exploratory, no direction.
    H3  the shortcut score predicts the held-out-speed drop: Spearman rho(S, drop) > 0 over the 126 model x recipe x
        cell points (6 cells x raw / runup / pca x 7 models), p < 0.05 from 10,000 permutations of S within each cell.
        drop = in-distribution BA (pooled out-of-fold) - held-out-speed BA (full-training-set model, scored test rows;
        equals shmdata.js). Secondary: within cell x recipe (only the 7 models vary), raw only, with the Ottawa envelope
        recipes added, and with training-half speed-ness.
    H4  session shortcut: within the development session, the DC group takes more than its even share (1/21) of the
        importance for the median model under raw + DC. Reported with the evaluation-session accuracy with and
        without DC.
  Fixed: K = 5 inner folds, R = 10, 5 speed bins, threshold 0.5, 1,000 draws, 10,000 permutations, seed 6630.

  Added after a smoke test (R = 2, 50 draws, 3 cells), before the full run, and labelled as such: the grouping check
  found MAFAULDA's channels only weakly correlated at the same band (median |r| 0.24, against 0.95 on Fraunhofer), so
  the MAFAULDA cells also get an UNGROUPED variant (raw_col, runup_col, pca_col: one column per group, marginal
  permutation only) as a robustness check on H1 / H2. The grouped results stay the pre-registered ones. Also added:
  the mean within-stratum Spearman rho next to each H3 test (the pooled rho and its permutation p are unchanged).

Checks (stored under "checks"): held-out accuracies per model equal shmdata.js (raw, runup, pca on the scored rows),
ottawadata.js (hertz and envelope recipes on the original test rows) and fhdata.js (Fraunhofer raw / minus run-up on
the original rows); a permutation that leaves every row in place gives zero importance; the bootstrap weights
reproduce the point estimate when every unit is drawn once; Spearman against scipy.stats.spearmanr (scipy as a
reference oracle only). No new learning algorithm and no new gradient: the seven models are the Assignments/_shared
ones with their existing gradient and oracle tests.
"""

import os

import blas_threads                          # noqa: E402,F401  before numpy: fixed BLAS thread count (see blas_threads.py)

import json                                  # noqa: E402
import sys                                   # noqa: E402
import time                                  # noqa: E402
from multiprocessing import Pool             # noqa: E402
from pathlib import Path                     # noqa: E402

import numpy as np                           # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
import baselines as BL                       # noqa: E402  MAFAULDA + Fraunhofer rigs (rows, run-up, splits, models)
import baselines_shm as SHM                  # noqa: E402  pca_project, Ottawa folds
import ottawa_study as OT                    # noqa: E402  Ottawa rows, healthy_curve
import logreg                                # noqa: E402
import svm                                   # noqa: E402

FH, AT, ZO = BL.FH, BL.AT, BL.ZO

QUICK = os.environ.get("WL_QUICK") == "1"     # smoke test only: fewer repeats and draws, never written to learndata.js
SEED = 6630
K_IN = 5
R = 2 if QUICK else 10
NBINS = 5
THR = 0.5
N_BOOT = 50 if QUICK else 1000
N_PERM = 200 if QUICK else 10_000
CHUNK = 20_000
WORKERS = 4
CHUNKED = ("k-nearest neighbours", "naive Bayes")   # cheap to refit, memory-hungry to predict: predicted in chunks

RECIPES = {"raw": "Raw hertz bands", "runup": "Hertz bands minus healthy run-up",
           "pca": "Hertz bands, run-up PCA projection", "env": "Raw envelope orders",
           "env_runup": "Envelope orders minus healthy run-up", "raw_dc": "Raw hertz bands + DC offsets",
           "runup_dc": "Minus run-up + DC offsets", "raw_col": "Raw hertz bands, ungrouped",
           "runup_col": "Minus run-up, ungrouped", "pca_col": "Run-up PCA projection, ungrouped"}
DEF = dict(zip(OT.D["defect_names"].astype(str), OT.D["defect_orders"].astype(float)))
BEARING = ["BSF", "2BSF", "BPFO", "2BPFO", "BPFI", "2BPFI"]
ENV_NAMES = [*OT.D["defect_names"].astype(str), "1x", "envelope RMS"]       # 9 lines per envelope band
assert len(ENV_NAMES) == 9 and OT.D["env"].shape[1] == 27


# ----------------------------------------------------------------------------- cells

def _fh_units():
    """(n,) int unit: 5 consecutive set points of one configuration's recording, both passes together."""
    step = np.zeros(FH.n, int)
    for nm in np.unique(FH.D["name"]):
        for ps in np.unique(FH.D["pass"]):
            m = np.flatnonzero((FH.D["name"] == nm) & (FH.D["pass"] == ps))
            step[m[np.argsort(FH.rpm[m], kind="stable")]] = np.arange(len(m))
    return np.unique([f"{nm}|{st // 5}" for nm, st in zip(FH.D["name"], step)], return_inverse=True)[1]


def inner_folds(rows, unit, strat, seed):
    """(n,) fold 0..K_IN-1 on rows, -1 elsewhere. Whole units, shuffled and dealt round-robin within each stratum."""
    fold = np.full(len(rows), -1)
    rng = np.random.default_rng(seed)
    for c in np.unique(strat[rows]):
        us = np.unique(unit[rows & (strat == c)])
        for i, u in enumerate(us[rng.permutation(len(us))]):
            fold[rows & (unit == u)] = i % K_IN
    return fold


def _cells():
    C = {}
    mf = BL.RIGS["MAFAULDA"]
    y, rows = mf["tasks"]["imbalance"]
    for sp in ("slow -> fast", "fast -> slow"):
        a, b = mf["splits"][sp][0] & rows, mf["scored"][sp] & rows
        C[f"MAFAULDA {sp}"] = dict(
            rig="MAFAULDA", split=sp, y=y.astype(int), strat=y.astype(int), unit=np.arange(AT.n), s=AT.LS, f_hz=AT.hz,
            models=ZO.MODELS, edges=np.linspace(0, 1000, 21), n_ch=6, lines=[1.0, 2.0],
            recipes=["raw", "runup", "pca", "raw_col", "runup_col", "pca_col"],
            outer=[dict(a=a, b=b, b_orig=b, ref=mf["ref"], healthy=AT.USE & (AT.y == 0))])
    fh = BL.RIGS["Fraunhofer"]
    fu = _fh_units()
    for sp in ("slow -> fast", "fast -> slow", "same speeds"):
        nm = "Fraunhofer session" if sp == "same speeds" else f"Fraunhofer {sp}"
        C[nm] = dict(
            rig="Fraunhofer", split=sp, y=FH.TASKS["detect"].astype(int), strat=FH.cls, unit=fu, s=FH.LS, f_hz=FH.rpm / 60,
            models=FH.MODELS, edges=np.linspace(0, 1000, 21), n_ch=3, lines=[1.0, 2.0],
            recipes=["raw", "raw_dc", "runup", "runup_dc"] if sp == "same speeds" else ["raw", "runup", "pca"],
            outer=[dict(a=fh["splits"][sp][0], b=fh["scored"][sp], b_orig=fh["splits"][sp][1], ref=FH.REF,
                        healthy=FH.dev & FH.USE & (FH.cls == 0))])
    ou = np.unique(OT.name, return_inverse=True)[1]
    for sp in ("slow -> fast", "fast -> slow"):
        outer = []
        for f in range(3):
            Rf = SHM.ott_fold(sp, f)
            k = int(OT.trial[Rf["b_orig"]][0])                    # the held-out trial
            outer.append(dict(a=Rf["a"], b=Rf["b"], b_orig=Rf["b_orig"], ref=Rf["ref"],
                              healthy=OT.SCORED & (OT.cls == 0) & (OT.trial != k) & ~Rf["ref"]))
        C[f"Ottawa {sp}"] = dict(
            rig="Ottawa", split=sp, y=OT.TASKS["detect"].astype(int), strat=OT.cls, unit=ou, s=OT.LS, f_hz=OT.speed,
            models=FH.MODELS, edges=OT.D["hz_edges"].astype(float), n_ch=1, lines=[DEF[k] for k in BEARING],
            recipes=["raw", "runup", "pca", "env", "env_runup"], outer=outer)
    for ci, (nm, c) in enumerate(C.items()):
        for o, F in enumerate(c["outer"]):
            F["fold"] = inner_folds(F["a"], c["unit"], c["strat"], [SEED, ci, o])
    return C


CELLS = _cells()
CELL_ID = {nm: i for i, nm in enumerate(CELLS)}
SPEED_CELLS = [nm for nm in CELLS if nm != "Fraunhofer session"]
_XC = {}


def recipe_X(cname, o, recipe):
    """(n, d) features of one recipe for one outer fold (cached per process)."""
    recipe = recipe.removesuffix("_col")                           # ungrouped variants: same features
    key = (cname, o, recipe)
    if key not in _XC:
        C, F = CELLS[cname], CELLS[cname]["outer"][o]
        if C["rig"] == "MAFAULDA":
            hz, res = BL.RIGS["MAFAULDA"]["base"], lambda: BL.RIGS["MAFAULDA"]["resid"]
        elif C["rig"] == "Fraunhofer":
            hz, res = FH.RAW["hertz bands"], lambda: FH.RECIPES["hertz bands - run-up"]
        else:
            hz = OT.FAMILIES["hertz bands"]
            res = lambda: hz - OT.healthy_curve(hz, F["ref"])     # noqa: E731  as baselines_shm.ott_fold
        env = OT.FAMILIES["envelope orders"]
        dc = FH.RAW["DC offsets (control)"]
        make = {"raw": lambda: hz, "runup": res, "pca": lambda: SHM.pca_project(hz, F["ref"])[0],
                "env": lambda: env, "env_runup": lambda: env - OT.healthy_curve(env, F["ref"]),
                "raw_dc": lambda: np.c_[hz, dc], "runup_dc": lambda: np.c_[res(), dc]}
        _XC[key] = np.asarray(make[recipe](), dtype=float)
    return _XC[key]


def groups(C, recipe):
    """-> list of column-index arrays, group names, and each group's band (lo, hi) in Hz (None if not a band)."""
    if recipe.startswith("env"):
        return [np.arange(3) * 9 + j for j in range(9)], list(ENV_NAMES), [None] * 9
    e = C["edges"]
    nb = len(e) - 1
    if recipe.endswith("_col"):                                   # one column per group, channel-major
        return ([np.array([c * nb + j]) for c in range(C["n_ch"]) for j in range(nb)],
                [f"ch{c + 1} {e[j]:.0f}-{e[j + 1]:.0f} Hz" for c in range(C["n_ch"]) for j in range(nb)],
                [(float(e[j]), float(e[j + 1])) for c in range(C["n_ch"]) for j in range(nb)])
    G = [np.arange(C["n_ch"]) * nb + j for j in range(nb)]
    names = [f"{e[j]:.0f}-{e[j + 1]:.0f} Hz" for j in range(nb)]
    bands = [(float(e[j]), float(e[j + 1])) for j in range(nb)]
    if recipe.endswith("_dc"):
        G.append(np.arange(3) + C["n_ch"] * nb)
        names.append("DC offsets")
        bands.append(None)
    return G, names, bands


# ----------------------------------------------------------------------------- one job: fit once, predict many

def job(key):
    """key = (cell, recipe, outer fold, inner fold k; k = -1 is the full-training-set model scored on the test rows).
    -> (key, P (7, V, m) int8 predictions, test row indices (m,), linear weights, seconds).
    V layout: [original, marginal g0 r0 .. g0 r(R-1), g1 r0, ..., (conditional, same order, inner folds only)]."""
    t0 = time.time()
    cname, recipe, o, k = key
    C = CELLS[cname]
    F = C["outer"][o]
    X = recipe_X(cname, o, recipe)
    y = C["y"]
    if k >= 0:
        tr, te = F["a"] & (F["fold"] != k), F["fold"] == k
    else:
        tr, te = F["a"], F["b_orig"]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12                 # fitting rows only
    A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd                   # (n_tr, d), (m, d)
    m = len(B)
    G = groups(C, recipe)[0]
    rng = np.random.default_rng([SEED, CELL_ID[cname], o, k + 1])  # same permutations for every recipe with this G
    blocks = [B]
    kinds = ("marg", "cond") if k >= 0 and not recipe.endswith("_col") else ("marg",)
    s_te = C["s"][te]
    q = np.quantile(s_te, np.linspace(0, 1, NBINS + 1)[1:-1])
    sbin = np.searchsorted(q, s_te, side="right")                 # (m,) 0..NBINS-1, equal-count speed bins
    for kind in kinds:
        for g in G:
            for _ in range(R):
                if kind == "marg":
                    perm = rng.permutation(m)
                else:
                    perm = np.arange(m)
                    for j in range(NBINS):
                        idx = np.flatnonzero(sbin == j)
                        perm[idx] = idx[rng.permutation(len(idx))]
                Bp = B.copy()
                Bp[:, g] = B[perm][:, g]
                blocks.append(Bp)
    big = np.concatenate(blocks)                                  # (m V, d)
    P = []
    for name, model in C["models"].items():
        if name in CHUNKED:
            p = np.concatenate([np.asarray(model(A, y[tr], big[i:i + CHUNK])) for i in range(0, len(big), CHUNK)])
        else:
            p = np.asarray(model(A, y[tr], big))
        P.append(p.astype(np.int8).reshape(len(blocks), m))
    wts = None
    if k < 0:                                                     # standardized coefficients of the class-1 models
        t = (y[tr] == 1).astype(float)
        Ab = np.c_[np.ones(len(A)), A]
        wts = {"logistic regression": logreg.fit_newton(Ab, t, ridge=1e-3)[1:],
               "linear SVM": svm.fit_newton(Ab, 2.0 * t - 1, lam=1e-3)[1:]}
    return key, np.stack(P), np.flatnonzero(te), wts, time.time() - t0


# ----------------------------------------------------------------------------- labels

def corr_abs(X, s):
    """(d,) |Pearson r| of every column with s; 0 for a constant column."""
    Xc, sc = X - X.mean(0), s - s.mean()
    den = np.sqrt((Xc ** 2).sum(0) * (sc ** 2).sum())
    return np.where(den > 1e-12, np.abs(Xc.T @ sc) / np.maximum(den, 1e-300), 0.0)


def faultness(X, y, s, rows):
    """(d,) speed-adjusted standardized mean difference, fault minus healthy, on rows (see header)."""
    idx = np.flatnonzero(rows)
    q = np.quantile(s[idx], np.linspace(0, 1, NBINS + 1)[1:-1])
    b = np.searchsorted(q, s[idx], side="right")
    num, hsum, ss, dof = 0.0, 0.0, 0.0, 0
    for j in range(NBINS):
        x0, x1 = X[idx[(b == j) & (y[idx] == 0)]], X[idx[(b == j) & (y[idx] == 1)]]
        if len(x0) < 2 or len(x1) < 2:
            continue
        h = len(x0) * len(x1) / (len(x0) + len(x1))
        num = num + h * (x1.mean(0) - x0.mean(0))
        hsum += h
        ss = ss + ((x0 - x0.mean(0)) ** 2).sum(0) + ((x1 - x1.mean(0)) ** 2).sum(0)
        dof += len(x0) + len(x1) - 2
    return (num / hsum) / np.sqrt(ss / dof + 1e-24)


def labels(cname, o, recipe):
    """Per-group labels for one outer fold: speed, speed_train, band_speed, fault, physics (each (G,))."""
    C, F = CELLS[cname], CELLS[cname]["outer"][o]
    X, Xraw = recipe_X(cname, o, recipe), recipe_X(cname, o, "env" if recipe.startswith("env") else
                                                    ("raw_dc" if recipe.endswith("_dc") else "raw"))
    # (recipe_X drops a "_col" suffix, so the ungrouped variants get the same columns, labelled one by one)
    G, names, bands = groups(C, recipe)
    s, y = C["s"], C["y"]
    h, ht = F["healthy"], F["healthy"] & F["a"]
    r_all, r_tr, r_raw = corr_abs(X[h], s[h]), corr_abs(X[ht], s[ht]), corr_abs(Xraw[h], s[h])
    d = np.abs(faultness(X, y, s, F["a"]))
    f_tr = C["f_hz"][F["a"]]                                      # (n_a,) shaft Hz of the training rows
    phys = []
    for nm, bd in zip(names, bands):
        if bd is not None:
            hit = np.zeros(len(f_tr), bool)
            for ln in C["lines"]:
                hit |= (ln * f_tr >= bd[0]) & (ln * f_tr < bd[1])
            phys.append(float(hit.mean()))
        else:
            phys.append(1.0 if nm in BEARING else 0.0)
    agg = lambda v: np.array([v[g].mean() for g in G])           # noqa: E731
    return {"speed": agg(r_all), "speed_train": agg(r_tr), "band_speed": agg(r_raw), "fault": agg(d),
            "physics": np.array(phys)}


# ----------------------------------------------------------------------------- scoring helpers

def bal(P, y):
    """P (..., N) predictions, y (N,) -> (...) balanced accuracy."""
    return np.mean([(P[..., y == c] == c).mean(-1) for c in np.unique(y)], 0)


def boot_weights(units, y, seed):
    """(N_BOOT, N) row weights: units resampled with replacement within class; a row weighs its unit's count."""
    rng = np.random.default_rng(seed)
    W = np.zeros((N_BOOT, len(y)), np.float32)
    for c in np.unique(y):
        cols = np.flatnonzero(y == c)
        us, pos = np.unique(units[cols], return_inverse=True)
        cnt = np.zeros((N_BOOT, len(us)), np.float32)
        np.add.at(cnt, (np.repeat(np.arange(N_BOOT), len(us)), rng.integers(0, len(us), N_BOOT * len(us))), 1)
        W[:, cols] = cnt[:, pos]
    return W


def boot_bal(P, y, W):
    """P (M, V, N) predictions -> (M, V, N_BOOT) balanced accuracy under the row weights W (N_BOOT, N)."""
    out = 0.0
    for c in np.unique(y):
        cols = y == c
        hit = (P[..., cols] == c).astype(np.float32)              # (M, V, N_c)
        out = out + hit @ W[:, cols].T / W[:, cols].sum(1)        # (M, V, N_BOOT)
    return out / len(np.unique(y))


def importances(acc, G, R_):
    """acc (M, V[, B]) -> marginal (M, G[, B]) and, if present, conditional (M, G[, B]) importance."""
    base = acc[:, :1]
    mg = acc[:, 1:1 + G * R_].reshape(acc.shape[0], G, R_, *acc.shape[2:]).mean(2)
    out = [base - mg]
    if acc.shape[1] > 1 + G * R_:
        cg = acc[:, 1 + G * R_:1 + 2 * G * R_].reshape(acc.shape[0], G, R_, *acc.shape[2:]).mean(2)
        out.append(base - cg)
    return out


def shares(imp):
    """imp (M, G[, B]) -> (M, G[, B]) positive-part shares, NaN where no group has positive importance."""
    w = np.clip(imp, 0, None)
    tot = w.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 1e-12, w / np.where(tot > 1e-12, tot, 1.0), np.nan)


def score_set(sh, L):
    """shares (M, G[, B]) and labels -> dict of (M[, B]) scores."""
    e = lambda v: np.einsum("mg...,g->m...", sh, v)               # noqa: E731
    return {"S": e(L["speed"]), "S_share": e((L["speed"] >= THR).astype(float)), "S_train": e(L["speed_train"]),
            "S_band": e(L["band_speed"]), "F": e(L["fault"]), "P": e(L["physics"])}


def rank(v):
    """Average ranks (ties averaged), 1..n."""
    v = np.asarray(v, float)
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(1, len(v) + 1)
    for u in np.unique(v):
        m = v == u
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:                            # a constant side has no rank correlation
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def strat_perm_p(a, b, strata, seed, n=N_PERM):
    """One-sided p for rho(a, b) > 0: permute a within each stratum."""
    a, b, strata = np.asarray(a, float), np.asarray(b, float), np.asarray(strata)
    rb = rank(b)
    rho = spearman(a, b)
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    ge = 0
    for _ in range(n):
        ap = a.copy()
        for i in idx:
            ap[i] = a[i[rng.permutation(len(i))]]
        ge += np.corrcoef(rank(ap), rb)[0, 1] >= rho - 1e-12
    return rho, (ge + 1) / (n + 1)


def med_ci(x):
    """x (M, B) per-model draws -> (median over models per draw) 2.5 / 97.5 percentiles."""
    m = np.nanmedian(x, 0)
    m = m[np.isfinite(m)]
    return [round(float(v), 4) for v in np.percentile(m, [2.5, 97.5])] if len(m) else [None, None]


def nz(v):
    return np.nan if v is None else float(v)


def r4(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


def js(name):
    return json.loads((HERE.parent / name).read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))


# ----------------------------------------------------------------------------- main

def main():
    import warnings
    warnings.filterwarnings("ignore", message="All-NaN slice encountered")      # a model with no positive importance
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    t0 = time.time()
    keys = [(cn, rc, o, k) for cn, C in CELLS.items() for rc in C["recipes"] for o in range(len(C["outer"]))
            for k in [*range(K_IN), -1]]
    if QUICK:
        keys = [kk for kk in keys if kk[0] in ("MAFAULDA slow -> fast", "Ottawa slow -> fast", "Fraunhofer session")]
    # heaviest first, so the pool finishes evenly
    weight = {cn: sum(F["a"].sum() for F in C["outer"]) * (2.5 if "session" in cn else 1) for cn, C in CELLS.items()}
    keys.sort(key=lambda kk: -weight[kk[0]])
    out_jobs, secs = {}, {}
    with Pool(WORKERS) as pool:
        for i, (key, P, te, wts, dt) in enumerate(pool.imap_unordered(job, keys, chunksize=1), 1):
            out_jobs[key] = (P, te, wts)
            secs[key] = dt
            if i % 20 == 0 or i == len(keys):
                print(f"{time.time() - t0:6.0f}s  {i}/{len(keys)} jobs (last {key}, {dt:.0f}s)", flush=True)
    fit_s = time.time() - t0

    pub_shm = js("shmdata.js")["results"]
    pub_ot = js("ottawadata.js")["results"]["detect"]
    pub_fh = js("fhdata.js")["results"]["detect"]
    shm_key = {"MAFAULDA": "imbalance", "Fraunhofer": "detect", "Ottawa": "detect"}
    shm_meth = {"raw": "raw", "runup": "runup", "pca": "pca_runup"}
    ot_rec = {"raw": "hertz bands", "runup": "hertz bands - run-up", "env": "envelope orders",
              "env_runup": "envelope orders - run-up"}
    fh_split = {"slow -> fast": "dev slow -> eval fast", "fast -> slow": "dev fast -> eval slow", "same speeds": "dev -> eval"}
    fh_rec = {"raw": "hertz bands", "runup": "hertz bands - run-up"}

    results, checks, repro = {}, {}, []
    models = None
    for cn, C in CELLS.items():
        if QUICK and not any(kk[0] == cn for kk in keys):
            continue
        models = list(C["models"])
        M = len(models)
        res_c = {}
        # pooled rows: out-of-fold (training distribution) and test (held-out speed), over outer folds
        y_in, unit_in, y_te, sc_te, unit_te = [], [], [], [], []
        for o, F in enumerate(C["outer"]):
            te_oof = np.concatenate([out_jobs[(cn, C["recipes"][0], o, k)][1] for k in range(K_IN)])
            y_in.append(C["y"][te_oof])
            unit_in.append(o * 100_000 + C["unit"][te_oof])
            te = out_jobs[(cn, C["recipes"][0], o, -1)][1]
            y_te.append(C["y"][te])
            sc_te.append(F["b"][te])
            unit_te.append(o * 100_000 + C["unit"][te])
        y_in, unit_in, y_te = np.concatenate(y_in), np.concatenate(unit_in), np.concatenate(y_te)
        sc_te, unit_te = np.concatenate(sc_te), np.concatenate(unit_te)
        W_in = boot_weights(unit_in, y_in, [SEED, CELL_ID[cn], 1])
        W_te = boot_weights(unit_te[sc_te], y_te[sc_te], [SEED, CELL_ID[cn], 2])
        draws = {}
        for rc in C["recipes"]:
            G, names, bands = groups(C, rc)
            nG = len(G)
            P_in = np.concatenate([np.concatenate([out_jobs[(cn, rc, o, k)][0] for k in range(K_IN)], axis=2)
                                   for o in range(len(C["outer"]))], axis=2)          # (M, 1 + 2 G R, N_in)
            P_te = np.concatenate([out_jobs[(cn, rc, o, -1)][0] for o in range(len(C["outer"]))], axis=2)  # (M, 1+GR, N_te)
            for o in range(len(C["outer"])):                      # same rows, same order, for every recipe
                assert np.array_equal(np.concatenate([out_jobs[(cn, rc, o, k)][1] for k in range(K_IN)]),
                                      np.concatenate([out_jobs[(cn, C["recipes"][0], o, k)][1] for k in range(K_IN)]))
            acc_in = bal(P_in, y_in)                              # (M, V)
            acc_te = bal(P_te[..., sc_te], y_te[sc_te])           # (M, 1 + G R) on the scored test rows
            acc_te_orig = bal(P_te[:, 0], y_te)                   # (M,) on the original test rows
            imps = importances(acc_in, nG, R)
            imp_m, imp_c = imps[0], (imps[1] if len(imps) > 1 else np.full_like(imps[0], np.nan))
            imp_s = importances(acc_te, nG, R)[0]
            Ls = [labels(cn, o, rc) for o in range(len(C["outer"]))]
            L = {k: np.mean([l_[k] for l_ in Ls], 0) for k in Ls[0]}        # Ottawa: mean over the 3 outer folds
            sh_m, sh_c, sh_s = shares(imp_m), shares(imp_c), shares(imp_s)
            sc_m, sc_c, sc_s = score_set(sh_m, L), score_set(sh_c, L), score_set(sh_s, L)
            # bootstrap (paired across recipes: same W)
            Bacc = boot_bal(P_in, y_in, W_in)                     # (M, V, B)
            Bi = importances(Bacc, nG, R)
            Bm, Bc = Bi[0], (Bi[1] if len(Bi) > 1 else np.full_like(Bi[0], np.nan))
            Bsc_m = score_set(shares(Bm), L)
            Bsc_c = score_set(shares(Bc), L)
            draws[rc] = {"m": Bsc_m, "c": Bsc_c, "imp": Bm, "acc_in": Bacc[:, 0]}
            # linear weights
            wsh = {}
            for mdl in ("logistic regression", "linear SVM"):
                per_o = []
                for o in range(len(C["outer"])):
                    w = np.abs(out_jobs[(cn, rc, o, -1)][2][mdl])
                    gw = np.array([w[g].sum() for g in G])
                    per_o.append(gw / gw.sum())
                wsh[mdl] = np.mean(per_o, 0)
            wscore = {mdl: {k_: r4(v[0]) for k_, v in score_set(wsh[mdl][None], L).items()} for mdl in wsh}
            agree = {mdl: r4(spearman(wsh[mdl], imp_m[models.index(mdl)])) for mdl in wsh}
            pool = {"S": float(L["speed"].mean()), "S_share": float((L["speed"] >= THR).mean()),
                    "S_band": float(L["band_speed"].mean()), "F": float(L["fault"].mean()),
                    "P": float(L["physics"].mean()), "S_train": float(L["speed_train"].mean())}
            undefined = int(np.isnan(sh_m[:, 0]).sum())

            def summ(sc, Bsc=None):
                o_ = {}
                for k_, v in sc.items():
                    o_[k_] = {"models": [r4(x) for x in v], "median": r4(np.nanmedian(v)) if np.isfinite(v).any() else None}
                    if Bsc is not None:
                        o_[k_]["ci"] = med_ci(Bsc[k_])
                return o_

            # reproduction of the published held-out accuracies
            rig = C["rig"]
            if rc in shm_meth:
                pub = pub_shm[rig][shm_key[rig]][C["split"]][shm_meth[rc]]["acc"]
                repro.append({"cell": cn, "recipe": rc, "against": "shmdata.js", "max_abs_diff":
                              r4(np.abs(acc_te[:, 0] - np.array(pub)).max())})
            if rig == "Ottawa" and rc in ot_rec:
                pub = pub_ot[ot_rec[rc]][OT_SPLIT[C["split"]]]["acc"]
                repro.append({"cell": cn, "recipe": rc, "against": "ottawadata.js (original test rows)", "max_abs_diff":
                              r4(np.abs(acc_te_orig - np.array([pub[m_] for m_ in models])).max())})
            if rig == "Fraunhofer" and rc in fh_rec:
                pub = pub_fh[fh_rec[rc]][fh_split[C["split"]]]["acc"]
                repro.append({"cell": cn, "recipe": rc, "against": "fhdata.js (original test rows)", "max_abs_diff":
                              r4(np.abs(acc_te_orig - np.array([pub[m_] for m_ in models])).max())})

            res_c[rc] = {
                "groups": names, "bands": bands, "labels": {k_: [r4(x) for x in v] for k_, v in L.items()},
                "pool": {k_: r4(v) for k_, v in pool.items()},
                "acc_in": [r4(x) for x in acc_in[:, 0]], "acc_out": [r4(x) for x in acc_te[:, 0]],
                "acc_out_orig_rows": [r4(x) for x in acc_te_orig],
                "drop": [r4(x) for x in acc_in[:, 0] - acc_te[:, 0]],
                "acc_in_ci": med_ci(Bacc[:, 0]),
                "imp": [[r4(x) for x in row] for row in imp_m], "imp_cond": [[r4(x) for x in row] for row in imp_c],
                "imp_shift": [[r4(x) for x in row] for row in imp_s],
                "share": [[r4(x) for x in row] for row in sh_m],
                "share_median": [r4(x) for x in np.nanmedian(sh_m, 0)] if undefined < M else None,
                "share_cond_median": [r4(x) for x in np.nanmedian(sh_c, 0)] if np.isfinite(sh_c).any() else None,
                "share_shift_median": [r4(x) for x in np.nanmedian(sh_s, 0)] if np.isfinite(sh_s).any() else None,
                "imp_median": [r4(x) for x in np.median(imp_m, 0)],
                "imp_shift_median": [r4(x) for x in np.median(imp_s, 0)],
                "imp_mass": [r4(x) for x in np.clip(imp_m, 0, None).sum(1)],
                "undefined_models": undefined,
                "scores": summ(sc_m, Bsc_m), "scores_cond": summ(sc_c, Bsc_c), "scores_shift": summ(sc_s),
                "weights": {mdl: [r4(x) for x in v] for mdl, v in wsh.items()}, "weight_scores": wscore,
                "weight_vs_permutation_spearman": agree,
            }
        # paired recipe differences (median model, same draws)
        pairs = [("runup", "raw"), ("pca", "raw"), ("env_runup", "env"), ("raw_dc", "raw"), ("runup_dc", "runup"),
                 ("runup_col", "raw_col"), ("pca_col", "raw_col")]
        paired = {}
        for a_, b_ in pairs:
            if a_ in res_c and b_ in res_c:
                d = {}
                for k_ in ("S", "S_share", "S_band", "F", "P"):
                    da = np.nanmedian(draws[a_]["m"][k_], 0) - np.nanmedian(draws[b_]["m"][k_], 0)
                    da = da[np.isfinite(da)]
                    pt = nz(res_c[a_]["scores"][k_]["median"]) - nz(res_c[b_]["scores"][k_]["median"])
                    d[k_] = {"diff": r4(pt), "ci": [r4(v) for v in np.percentile(da, [2.5, 97.5])] if len(da) else None,
                             "models_up": int(np.nansum(np.array(res_c[a_]["scores"][k_]["models"], float) >
                                                        np.array(res_c[b_]["scores"][k_]["models"], float)))}
                paired[f"{a_} - {b_}"] = d
        # DC share (session cell)
        if "raw_dc" in res_c:
            for rc in ("raw_dc", "runup_dc"):
                G = len(res_c[rc]["groups"])
                Bsh = shares(draws[rc]["imp"])[:, -1]             # (M, B) DC share per draw
                sh = np.array(res_c[rc]["share"], float)[:, -1]
                res_c[rc]["dc"] = {"share_models": [r4(x) for x in sh], "share_median": r4(np.nanmedian(sh)),
                                   "share_ci": med_ci(Bsh), "even_share": r4(1 / G),
                                   "imp_models": [row[-1] for row in res_c[rc]["imp"]],
                                   "imp_shift_models": [row[-1] for row in res_c[rc]["imp_shift"]],
                                   "rank_median_model": int(np.sum(np.array(res_c[rc]["share_median"], float) >=
                                                                   res_c[rc]["share_median"][-1]))}
        results[cn] = {"rig": C["rig"], "split": C["split"], "models": models, "recipes": C["recipes"],
                       "n_in": int(len(y_in)), "n_test_scored": int(sc_te.sum()), "units_in": int(len(np.unique(unit_in))),
                       "by_recipe": res_c, "paired": paired}
        print(f"{time.time() - t0:6.0f}s  analysed {cn}", flush=True)

    # ------------------------------------------------------------------ hypotheses
    H = {}
    sp_cells = [cn for cn in SPEED_CELLS if cn in results]
    H["H1"] = {cn: {"shortcut_share_median": results[cn]["by_recipe"]["raw"]["scores"]["S_share"]["median"],
                    "ci": results[cn]["by_recipe"]["raw"]["scores"]["S_share"].get("ci"),
                    "pool": results[cn]["by_recipe"]["raw"]["pool"]["S_share"]} for cn in sp_cells}
    H["H1"]["holds_in"] = int(sum((H["H1"][cn]["shortcut_share_median"] or 0) > 0.5 for cn in sp_cells))
    H["H2"] = {cn: {"P_runup_minus_raw": results[cn]["paired"]["runup - raw"]["P"],
                    "S_runup_minus_raw": results[cn]["paired"]["runup - raw"]["S"],
                    "S_band_runup_minus_raw": results[cn]["paired"]["runup - raw"]["S_band"],
                    "P_pca_minus_raw": results[cn]["paired"]["pca - raw"]["P"]} for cn in sp_cells}
    H["H2"]["holds_in"] = int(sum(nz((H["H2"][cn]["P_runup_minus_raw"]["ci"] or [None])[0]) > 0 for cn in sp_cells))
    H["ungrouped_MAFAULDA"] = {cn: {"shortcut_share_raw_col": results[cn]["by_recipe"]["raw_col"]["scores"]["S_share"],
                                    "pool_raw_col": results[cn]["by_recipe"]["raw_col"]["pool"]["S_share"],
                                    "P_runup_col_minus_raw_col": results[cn]["paired"]["runup_col - raw_col"]["P"],
                                    "S_runup_col_minus_raw_col": results[cn]["paired"]["runup_col - raw_col"]["S"]}
                               for cn in sp_cells if "raw_col" in results[cn]["by_recipe"]}
    pts = [(cn, rc, mi, results[cn]["by_recipe"][rc]["scores"]["S"]["models"][mi],
            results[cn]["by_recipe"][rc]["scores"]["S_train"]["models"][mi],
            results[cn]["by_recipe"][rc]["scores"]["P"]["models"][mi],
            results[cn]["by_recipe"][rc]["drop"][mi])
           for cn in sp_cells for rc in results[cn]["recipes"] for mi in range(len(models))]
    pts = [p for p in pts if p[3] is not None]

    def test(sel, strat_fn, xi=3, label=""):
        q = [p for p in pts if sel(p)]
        if len(q) < 5:
            return None
        st = [strat_fn(x) for x in q]
        rho, p = strat_perm_p([x[xi] for x in q], [x[6] for x in q], st, [SEED, len(q), xi])
        within = [spearman([x[xi] for x, s_ in zip(q, st) if s_ == u], [x[6] for x, s_ in zip(q, st) if s_ == u])
                  for u in sorted(set(st)) if sum(s_ == u for s_ in st) >= 4]
        within = [w for w in within if np.isfinite(w)]
        return {"rho": r4(rho), "p_one_sided": r4(p), "n": len(q), "what": label,
                "mean_within_stratum_rho": r4(np.mean(within)) if within else None, "n_strata": len(within)}

    hz = lambda p: p[1] in ("raw", "runup", "pca")                 # noqa: E731
    H["H3"] = {
        "primary": test(hz, lambda p: p[0], label="S vs drop, hertz recipes, permuted within cell"),
        "within_cell_recipe": test(hz, lambda p: f"{p[0]}|{p[1]}", label="only the 7 models vary"),
        "raw_only": test(lambda p: p[1] == "raw", lambda p: p[0], label="raw hertz bands, within cell"),
        "runup_only": test(lambda p: p[1] == "runup", lambda p: p[0], label="minus run-up, within cell"),
        "with_envelope": test(lambda p: True, lambda p: p[0], label="adds Ottawa envelope recipes"),
        "speed_train": test(hz, lambda p: p[0], xi=4, label="S from training-half healthy rows"),
        "physics_vs_drop": test(hz, lambda p: p[0], xi=5, label="P vs drop (expected negative)"),
        "points": [{"cell": p[0], "recipe": p[1], "model": models[p[2]], "S": p[3], "S_train": p[4], "P": p[5],
                    "drop": p[6]} for p in pts]}
    if "Fraunhofer session" in results:
        s_ = results["Fraunhofer session"]["by_recipe"]
        H["H4"] = {rc: {**s_[rc]["dc"], "acc_in_median": r4(np.median(s_[rc]["acc_in"])),
                        "acc_eval_median": r4(np.median(s_[rc]["acc_out"])), "acc_eval": s_[rc]["acc_out"]}
                   for rc in ("raw_dc", "runup_dc")}
        H["H4"]["without_dc"] = {rc: {"acc_in_median": r4(np.median(s_[rc]["acc_in"])),
                                      "acc_eval_median": r4(np.median(s_[rc]["acc_out"])), "acc_eval": s_[rc]["acc_out"]}
                                 for rc in ("raw", "runup")}

    # ------------------------------------------------------------------ checks
    from scipy.stats import spearmanr                               # scipy used ONLY as a reference oracle
    a_, b_ = np.random.default_rng(SEED).normal(size=(2, 40))
    a_[:5] = 1.0                                                    # ties
    checks["spearman_vs_scipy_oracle"] = r4(abs(spearman(a_, b_) - spearmanr(a_, b_)[0]))
    Pt = np.random.default_rng(1).integers(0, 2, (2, 3, 30))
    yt = np.r_[np.zeros(12, int), np.ones(18, int)]
    W1 = np.ones((N_BOOT, 30), np.float32)
    checks["boot_weights_all_ones_equal_point"] = r4(np.abs(boot_bal(Pt, yt, W1)[..., 0] - bal(Pt, yt)).max())
    Pi = np.repeat(Pt[:, :1], 1 + 2 * 2, axis=1)                    # every "permuted" copy = the original
    checks["identity_permutation_zero_importance"] = r4(np.abs(importances(bal(Pi, yt), 2, 2)[0]).max())
    checks["reproduce"] = repro
    checks["reproduce_max_abs_diff"] = r4(max((r["max_abs_diff"] or 0) for r in repro)) if repro else None
    # the grouping rule: same band across channels vs different bands on one channel (raw, training rows)
    gc = {}
    for cn in ("MAFAULDA slow -> fast", "Fraunhofer slow -> fast"):
        if cn not in CELLS:
            continue
        C, F = CELLS[cn], CELLS[cn]["outer"][0]
        X = recipe_X(cn, 0, "raw")[F["a"]]
        with np.errstate(invalid="ignore", divide="ignore"):
            Rm = np.abs(np.corrcoef(X.T))                       # a constant column gives NaN; skipped below
        nb, nc = 20, C["n_ch"]
        same_band = [Rm[i * nb + j, k * nb + j] for j in range(nb) for i in range(nc) for k in range(i + 1, nc)]
        same_ch = [Rm[i * nb + j, i * nb + jj] for i in range(nc) for j in range(nb) for jj in range(j + 1, nb)]
        gc[C["rig"]] = {"median_abs_r_same_band_across_channels": r4(np.nanmedian(same_band)),
                        "median_abs_r_other_bands_same_channel": r4(np.nanmedian(same_ch)),
                        "constant_columns": int((X.std(0) < 1e-12).sum())}
    checks["grouping_check"] = gc

    out = {"prereg": {"K_inner": K_IN, "R": R, "speed_bins": NBINS, "threshold": THR, "n_boot": N_BOOT,
                      "n_perm": N_PERM, "seed": SEED, "quick": QUICK},
           "recipes": RECIPES, "models": models, "cells": list(results), "speed_cells": sp_cells,
           "results": results, "hypotheses": H, "checks": checks,
           "seconds_fit": round(fit_s), "seconds": round(time.time() - t0),
           "slowest_job_s": round(max(secs.values()))}
    if QUICK:
        if os.environ.get("WL_OUT"):                               # smoke test: never into the project tree
            Path(os.environ["WL_OUT"]).write_text(json.dumps(out), encoding="utf-8")
    else:
        (HERE.parent / "learndata.js").write_text("window.LEARN = " + json.dumps(out) + ";\n", encoding="utf-8")
    report(out)


OT_SPLIT = {"slow -> fast": "held-out trial, slow -> fast", "fast -> slow": "held-out trial, fast -> slow"}


def report(out):
    res, H = out["results"], out["hypotheses"]
    print(f"\nchecks: {json.dumps({k: v for k, v in out['checks'].items() if k != 'reproduce'})}")
    for cn, c in res.items():
        print(f"\n== {cn}  (in-distribution rows {c['n_in']}, units {c['units_in']}, scored test rows {c['n_test_scored']})")
        print(f"   {'recipe':10} {'acc in':>7} {'acc out':>7} {'S':>6} {'[CI]':>13} {'S pool':>6} {'share>.5':>8} "
              f"{'P':>6} {'P pool':>6} {'S_band':>6} {'F':>6} {'S cond':>6} {'S shift':>7} {'undef':>5}")
        for rc, r in c["by_recipe"].items():
            s = r["scores"]
            ci = s["S"].get("ci") or [None, None]
            f = lambda v: f"{v:6.2f}" if v is not None else "   -  "      # noqa: E731
            print(f"   {rc:10} {np.median(r['acc_in']):7.2f} {np.median(r['acc_out']):7.2f} {f(s['S']['median'])} "
                  f"[{f(ci[0])},{f(ci[1])}] {f(r['pool']['S'])} {f(s['S_share']['median']):>8} {f(s['P']['median'])} "
                  f"{f(r['pool']['P'])} {f(s['S_band']['median'])} {f(s['F']['median'])} "
                  f"{f(r['scores_cond']['S']['median'])} {f(r['scores_shift']['S']['median']):>7} {r['undefined_models']:5d}")
            shm_ = np.nan_to_num(np.array(r["share_median"] or [0] * len(r["groups"]), float))
            top = np.argsort(-shm_)[:4]
            print("      top groups (median share): " + ", ".join(f"{r['groups'][j]} {shm_[j]:.2f}" for j in top))
        for k, d in c["paired"].items():
            print(f"   {k:20} " + "  ".join(f"{m} {v['diff']:+.2f} {v['ci']}" for m, v in d.items()
                                             if v["diff"] is not None))
    print("\nH1", json.dumps(H.get("H1")))
    print("H2 holds in", H.get("H2", {}).get("holds_in"))
    for k, v in H.get("H3", {}).items():
        if k != "points":
            print("H3", k, v)
    print("H4", json.dumps(H.get("H4")))
    print(f"\nwrote in {out['seconds']} s (fits {out['seconds_fit']} s, slowest job {out['slowest_job_s']} s)")


if __name__ == "__main__":
    main()
