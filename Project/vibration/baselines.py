"""Healthy run-up subtraction against the standard domain-shift fixes, under one protocol, on both rigs.

Run:  .venv/Scripts/python.exe Project/vibration/baselines.py
Reads Project/data/fh_features.npz through fh_study.py and Project/data/features_all.npz through attempts.py
(same rows, run-up, splits and seven models). Writes Project/baselinedata.js (window.BASE).

Question. Minus-run-up beats the raw recipe on every held-out-speed cell (fhdata.js, attemptdata.js). It has
never been run against the usual ways of handling a domain shift. Each of those needs different data, so the
comparison is only fair next to a table of what each method needs (NEEDS, below).

Rigs, tasks and splits (train -> test; the run-up rows are never scored, by any method)
  Fraunhofer (fh_study)  detect (healthy vs unbalanced) and five-way (configuration 0-4).
      slow -> fast   development steps <= 1,479 RPM -> evaluation steps above it (new session, new speeds)
      fast -> slow   the reverse
      same speeds    every development step -> every evaluation step (new session only; supplementary)
  MAFAULDA (attempts)    imbalance (healthy vs imbalance, zoo's binary models) and six-way (faults' models).
      slow -> fast, fast -> slow at the median shaft speed, scored on the runs that are not the run-up.
  Base features: hertz bands (60 on Fraunhofer, 120 on MAFAULDA), the recipe behind both headlines.

Methods. X (n, d) features, s (n,) log10 speed, a / b training / test rows, H the healthy rows.
  raw              z-score with training statistics:  x' = (x - mu_a) / sd_a                      (n, d)
  order ratios     every order peak over the 1x peak (fh_study / faults recipe), z-scored as raw
  minus run-up     x - g(s): g is each feature's healthy curve, a Gaussian-weighted local line in s
                   (bandwidth 0.04 decades) through the run-up rows (fh_study / attempts healthy_curve):
                       min_beta  sum_r w_r (x_r - beta0 - beta1 (s_r - s0))^2,  w_r = exp(-((s_r - s0) / h)^2 / 2)
                       beta = (P^T W P + 1e-6 I)^-1 P^T W x,   P = [1, s_r - s0] (m, 2),   g(s0) = beta0
  run-up as training   raw features, the run-up rows added to training as healthy (same data, no subtraction)
  detrend (train)  label-free: one line per feature in s through ALL training rows pooled, no health labels,
                   subtracted from every row. min_c sum_{i in a} (x_ij - c0j - c1j s_i)^2, P = [1, s] (|a|, 2),
                   normal equations P^T P c = P^T x (np.linalg.lstsq). Extrapolates to the test speeds.
  detrend (pooled) label-free, same smoother as minus run-up, through the training rows AND the unlabeled
                   test rows (each row left out of its own curve). Same speed coverage as the run-up; the one
                   difference from minus run-up is that the reference is not healthy-only.
  speed input      raw features with log10 speed appended as column d + 1
  per-domain z     the classic-feature analogue of AdaBN: training rows z-scored with their own mean and
                   spread, test rows with theirs (unlabeled, the whole test batch)
  CORAL            Sun, Feng & Saenko 2016. Per-domain z first, then re-colour the source with the target
                   covariance:  Cs = cov(A) + I, Ct = cov(B) + I  (d, d);  A' = A Cs^-1/2 Ct^1/2  (|a|, d).
                   With the +I dropped, cov(A') = cov(B) exactly (checked). Matrix powers by eigh.
  healthy centering k=5   no speed model. Training rows minus the mean of the healthy training rows; test rows
                   minus the mean of 5 healthy target rows; then z-score. Each domain's healthy rows are its
                   reference, in the spirit of Latil et al. 2024. Fraunhofer: 5 healthy evaluation steps in
                   the test half, evenly spaced in speed; they are dropped from the scored rows of EVERY method
                   in the main table. MAFAULDA: 5 run-up runs in the test half (healthy runs at target speeds,
                   never scored anyway).
  healthy target as training   the same 5 healthy target rows added to training as healthy, raw features.
                   This is what He, He & Areeb 2026 call healthy target-speed anchoring (their healthy
                   target-speed recordings join pretraining and fine-tuning; nothing is subtracted), in its
                   simplest classic-feature form.
  run-up + per-domain z / + CORAL / + centering   the subtraction first, then the other step
  power-law GDA    attempt 2: per-class mean = c0 + c1 s, shared covariance shrunk halfway to its diagonal.
                   One classifier, not seven, so it is reported in its own table (gda), with the same
                   classifier minus the speed term as its control.

Nothing is tuned. Bandwidth 0.04 and the run-up are fh_study / attempts as published, CORAL's +I is the
paper's default, k = 5 was fixed before any run, the seven models' settings are fh_study's / faults' / zoo's.
Unlabeled-target methods (detrend pooled, per-domain z, CORAL) see the test rows' features, never their
labels: transductive, as CORAL and AdaBN are normally evaluated.

Scoring as fh_study.score: balanced accuracy of each of the seven models, median and range; 95% bootstrap
interval (test rows resampled within class, 1,000 draws, all methods scored on the same draws), and a paired
interval on each method's median minus minus-run-up's median on those draws.

Checks (run first, stored under "checks"): the local-line smoother reproduces both healthy_curve functions;
detrend residuals satisfy the normal equations; CORAL matches the target covariance exactly without the +I,
and its matrix square root matches scipy.linalg.sqrtm (scipy as a reference oracle only); the generic GDA
reproduces attempts.gda; and the raw / minus run-up / run-up-as-training / order-ratio cells, scored on the
original test rows, reproduce fhdata.js and attemptdata.js model by model (reproduce).
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import attempts as AT        # noqa: E402  MAFAULDA rows, run-up, splits, healthy_curve, gda
import fh_study as FH        # noqa: E402  Fraunhofer rows, run-up, splits, models, healthy_curve, score
import faults as FZ          # noqa: E402  six-way models
import zoo as ZO             # noqa: E402  two-class models

SEED = 6630
BW = 0.04
K_ANCHOR = 5
N_BOOT = 1000
WORKERS = 4                  # two other experiments share this PC

METHODS = {
    "raw": "Raw hertz bands",
    "ratios": "Order ratios",
    "runup": "Minus healthy run-up",
    "runup_train": "Run-up as extra training",
    "detrend": "Detrend, training rows (no labels)",
    "detrend_pooled": "Detrend, train + test rows (no labels)",
    "speed_input": "Speed as an input",
    "domain_z": "Per-domain z-score (AdaBN-like)",
    "coral": "CORAL",
    "anchor": "Target-healthy centering, k = 5",
    "anchor_train": "5 healthy target rows as extra training",
    "runup_domain_z": "Run-up + per-domain z",
    "runup_coral": "Run-up + CORAL",
    "runup_anchor": "Run-up + healthy centering",
}
#             fault labels at training speeds, unlabeled target rows, a few healthy target rows,
#             healthy run-up across speed, a speed reading for every row
NEED_COLS = ["fault labels at training speeds", "unlabeled target rows", "a few healthy target rows",
             "healthy run-up across speed", "speed reading per row"]
NEEDS = {
    "raw": (1, 0, 0, 0, 0), "ratios": (1, 0, 0, 0, 1), "runup": (1, 0, 0, 1, 1), "runup_train": (1, 0, 0, 1, 0),
    "detrend": (1, 0, 0, 0, 1), "detrend_pooled": (1, 1, 0, 0, 1), "speed_input": (1, 0, 0, 0, 1),
    "domain_z": (1, 1, 0, 0, 0), "coral": (1, 1, 0, 0, 0), "anchor": (1, 0, 1, 0, 0), "anchor_train": (1, 0, 1, 0, 0),
    "runup_domain_z": (1, 1, 0, 1, 1), "runup_coral": (1, 1, 0, 1, 1), "runup_anchor": (1, 0, 1, 1, 1),
    "gda_speed": (1, 0, 0, 0, 1), "gda_plain": (1, 0, 0, 0, 0),
}


# ----------------------------------------------------------------------------- building blocks (from scratch)

def kernel_curve(X, s, ref, bw=BW, loo=False):
    """(n, d) value of each feature's Gaussian-weighted local line in s, through the rows in ref, at every
    row's own s. loo=True leaves each row out of its own curve (attempts.healthy_curve does; fh_study's does
    not, which is the same thing there because its run-up rows are never scored)."""
    Xr, sr, ir = X[ref], s[ref], np.flatnonzero(ref)              # (m, d) (m,) (m,)
    out = np.empty(X.shape, dtype=float)                          # (n, d)
    for i in range(len(X)):
        w = np.exp(-0.5 * ((sr - s[i]) / bw) ** 2)                # (m,)
        if loo:
            w = w * (ir != i)
        P = np.c_[np.ones(len(sr)), sr - s[i]]                    # (m, 2)
        PW = P.T * w                                              # (2, m)
        out[i] = np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ Xr)[0]
    return out


def powerlaw_trend(X, s, rows):
    """(n, d) per-feature least-squares line in s, fit on rows only (no labels), read at every row."""
    P = np.c_[np.ones(len(s)), s]                                 # (n, 2)
    W = np.linalg.lstsq(P[rows], X[rows], rcond=None)[0]          # (2, d)
    return P @ W                                                  # (n, d)


def zself(A):
    """z-score a block of rows with its own statistics."""
    return (A - A.mean(0)) / (A.std(0) + 1e-12)


def mpow(C, p):
    """C^p for a symmetric positive-definite (d, d) matrix, by eigendecomposition."""
    e, V = np.linalg.eigh(C)                                      # (d,) (d, d)
    return (V * np.maximum(e, 1e-12) ** p) @ V.T


def coral(A, B, lam=1.0):
    """Re-colour source rows A (na, d) with the covariance of target rows B (nb, d): A Cs^-1/2 Ct^1/2."""
    d = A.shape[1]
    Cs = np.cov(A, rowvar=False) + lam * np.eye(d)                # (d, d)
    Ct = np.cov(B, rowvar=False) + lam * np.eye(d)                # (d, d)
    return A @ mpow(Cs, -0.5) @ mpow(Ct, 0.5)                     # (na, d)


def gda(X, y, s, a, b, speed, shrink=0.5):
    """attempts.gda with the labels and speeds passed in, so it runs on either rig. Per class, mean =
    c0 + c1 s (speed=True) or a constant; shared covariance shrunk halfway to its diagonal."""
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
    Z = (X - mu) / sd                                             # (n, d)
    cls = np.unique(y[a])
    Ws, res = [], []
    for c in cls:
        m = a & (y == c)
        P = np.c_[np.ones(m.sum()), s[m]] if speed else np.ones((m.sum(), 1))   # (m_c, 2) or (m_c, 1)
        W = np.linalg.lstsq(P, Z[m], rcond=None)[0]                # (2, d) or (1, d)
        Ws.append(W)
        res.append(Z[m] - P @ W)
    R = np.concatenate(res)
    C = np.cov(R.T)
    C = (1 - shrink) * C + shrink * np.diag(np.diag(C)) + 1e-3 * np.eye(len(C))
    Ci = np.linalg.inv(C)                                         # inv, as attempts.gda, so predictions match it
    Pt = np.c_[np.ones(b.sum()), s[b]] if speed else np.ones((b.sum(), 1))
    ll = np.stack([-0.5 * np.einsum("ij,jk,ik->i", Z[b] - Pt @ W, Ci, Z[b] - Pt @ W) for W in Ws], 1)
    return cls[ll.argmax(1)]


def spread_pick(idx, s, k):
    """k of the rows idx, evenly spaced in s (fh_study.sparse_ref's rule)."""
    idx = idx[np.argsort(s[idx], kind="stable")]
    return idx[np.unique(np.round(np.linspace(0, len(idx) - 1, k)).astype(int))]


# ----------------------------------------------------------------------------- the two rigs, one interface

def _rig_fh():
    n = len(FH.cls)
    sp = {"slow -> fast": FH.SPLITS["dev slow -> eval fast"], "fast -> slow": FH.SPLITS["dev fast -> eval slow"],
          "same speeds": FH.SPLITS["dev -> eval"]}
    anchors, scored = {}, {}
    for k, (a, b) in sp.items():
        m = np.zeros(n, bool)
        m[spread_pick(np.flatnonzero(b & (FH.cls == 0)), FH.LS, K_ANCHOR)] = True
        anchors[k], scored[k] = m, b & ~m                          # anchors are never scored, by any method
    allr = np.ones(n, bool)
    return {"n": n, "base": FH.RAW["hertz bands"], "ratios": FH.RAW["order ratios"],
            "resid": FH.RECIPES["hertz bands - run-up"], "s": FH.LS, "ref": FH.REF, "healthy": FH.cls == 0,
            "group": FH.cls, "splits": sp, "anchors": anchors, "scored": scored,
            "tasks": {"detect": (FH.TASKS["detect"], allr), "five-way": (FH.TASKS["five-way"], allr)},
            "models": {"detect": FH.MODELS, "five-way": FH.MODELS}}


MF_NAME = {"slow to fast": "slow -> fast", "fast to slow": "fast -> slow"}     # attempts' names -> ours


def _rig_mf():
    n = AT.n
    base = AT.RECIPES["hertz bands"]
    sp, anchors, scored = {}, {}, {}
    for k, (a, b) in AT.SPLITS.items():
        k = MF_NAME[k]
        sp[k] = (a & AT.USE, b & AT.USE)
        m = np.zeros(n, bool)
        m[spread_pick(np.flatnonzero(b & AT.REF), AT.LS, K_ANCHOR)] = True    # run-up runs at target speeds
        anchors[k], scored[k] = m, b & AT.USE
    return {"n": n, "base": base, "ratios": AT.RECIPES["order ratios"], "resid": base - AT.healthy_curve(base, AT.REF),
            "s": AT.LS, "ref": AT.REF, "healthy": AT.y == 0, "group": AT.y, "splits": sp, "anchors": anchors,
            "scored": scored, "tasks": {"imbalance": (AT.y, AT.y <= 1), "six-way": (AT.y, np.ones(n, bool))},
            "models": {"imbalance": ZO.MODELS, "six-way": FZ.MODELS}}


RIGS = {"Fraunhofer": _rig_fh(), "MAFAULDA": _rig_mf()}
HEADLINE = [("Fraunhofer", "detect"), ("Fraunhofer", "five-way"), ("MAFAULDA", "imbalance"), ("MAFAULDA", "six-way")]


def design(method, R, a, b, anch):
    """Training block, test block and training-row mask for one method. A (|a|, d'), B (|b|, d')."""
    X = R["resid"] if method in ("runup", "runup_domain_z", "runup_coral", "runup_anchor") else \
        R["ratios"] if method == "ratios" else R["base"]
    if method == "runup_train":
        a = a | R["ref"]
    elif method == "anchor_train":
        a = a | anch
    elif method == "detrend":
        X = X - powerlaw_trend(X, R["s"], a)
    elif method == "detrend_pooled":
        X = X - kernel_curve(X, R["s"], a | b, BW, loo=True)
    elif method == "speed_input":
        X = np.c_[X, R["s"]]
    A, B = X[a], X[b]
    if method in ("anchor", "runup_anchor"):
        A = A - X[a & R["healthy"]].mean(0)                       # every healthy training row: labels exist there
        B = B - X[anch].mean(0)                                   # 5 healthy target rows, no speed model
    if method in ("domain_z", "coral", "runup_domain_z", "runup_coral"):
        A, B = zself(A), zself(B)
        if method.endswith("coral"):
            A = coral(A, B)
    else:
        mu, sd = A.mean(0), A.std(0) + 1e-12                      # training rows only
        A, B = (A - mu) / sd, (B - mu) / sd
    return A, B, a


def predict_cell(rig, task, split, method, scored=None):
    """(7, |b|) predictions of the seven models. scored overrides the test rows (reproduction check)."""
    R = RIGS[rig]
    y, rows = R["tasks"][task]
    a, _ = R["splits"][split]
    b = R["scored"][split] if scored is None else scored
    a, b = a & rows, b & rows
    A, B, a = design(method, R, a, b, R["anchors"][split])
    return np.stack([np.asarray(m(A, y[a], B)).astype(int) for m in R["models"][task].values()])


def job(key):
    t0 = time.time()
    return key, predict_cell(*key), time.time() - t0


def gda_job(key):
    rig, task, split = key
    R = RIGS[rig]
    y, rows = R["tasks"][task]
    a, _ = R["splits"][split]
    a, b = a & rows, R["scored"][split] & rows
    return key, {v: gda(R["base"], y, R["s"], a, b, v == "speed") for v in ("speed", "plain")}


# ----------------------------------------------------------------------------- scoring

def bal(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def draws(t):
    """(N_BOOT, m) test-row indices, resampled within class, fh_study.score's draw order; and (m,) class of
    each column (fixed, because every draw keeps the class blocks in the same place)."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(t == c) for c in np.unique(t)]
    S = np.stack([np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(N_BOOT)])
    return S, np.concatenate([np.full(len(g), c) for c, g in zip(np.unique(t), groups)])


def boot_bal(P, t, S, col_cls):
    """(n_models, N_BOOT) balanced accuracy of each model on each draw. P (n_models, m)."""
    hit = P[:, S] == t[S]                                         # (n_models, N_BOOT, m)
    return np.mean([hit[:, :, col_cls == c].mean(-1) for c in np.unique(col_cls)], 0)


def summarize(P, t, groups, B, ref, task):
    """One cell: per-model accuracy, median and range, bootstrap interval, and the paired difference from
    minus run-up (ref = (its point median, its (7, N_BOOT) draws), None for minus run-up itself)."""
    accs = [bal(p, t) for p in P]
    med = np.median(B, 0)                                         # (N_BOOT,) median of the models, each draw
    out = {"acc": [round(v, 4) for v in accs], "median": round(float(np.median(accs)), 4),
           "min": round(min(accs), 4), "max": round(max(accs), 4),
           "ci": [round(float(v), 4) for v in np.percentile(med, [2.5, 97.5])]}
    if ref is not None:
        dd = med - np.median(ref[1], 0)                           # (N_BOOT,) paired: same draws for both
        out["minus_runup"] = {"diff": round(float(np.median(accs)) - ref[0], 4),
                              "ci": [round(float(v), 4) for v in np.percentile(dd, [2.5, 97.5])]}
    # share of each group (configuration / fault) classified correctly, median model
    want = (lambda g: int(g > 0)) if task in ("detect", "imbalance") else (lambda g: g)
    out["recall_by_group"] = {int(g): round(float(np.median([(p[groups == g] == want(g)).mean() for p in P])), 4)
                              for g in np.unique(groups)}
    return out


# ----------------------------------------------------------------------------- checks

def js(name):
    return json.loads((HERE.parent / name).read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))


def checks():
    out = {}
    fh, mf = RIGS["Fraunhofer"], RIGS["MAFAULDA"]
    # 1. the smoother is the published one, on both rigs
    out["curve_vs_fh_study"] = float(np.abs(kernel_curve(fh["base"], fh["s"], fh["ref"]) -
                                            FH.healthy_curve(fh["base"], fh["ref"])).max())
    out["curve_vs_attempts"] = float(np.abs(kernel_curve(mf["base"], mf["s"], mf["ref"], loo=True) -
                                            AT.healthy_curve(mf["base"], mf["ref"])).max())
    # 2. detrend residuals are orthogonal to [1, s] on the rows they were fit on (normal equations)
    a = fh["splits"]["slow -> fast"][0]
    r = fh["base"] - powerlaw_trend(fh["base"], fh["s"], a)
    out["detrend_normal_eq"] = float(np.abs(np.c_[np.ones(a.sum()), fh["s"][a]].T @ r[a]).max())
    # 3. CORAL: without the +I the re-coloured source has the target covariance exactly; the square root
    #    matches scipy's (scipy.linalg used ONLY as a reference oracle)
    from scipy.linalg import sqrtm
    rng = np.random.default_rng(SEED)
    A = rng.normal(size=(300, 8)) @ rng.normal(size=(8, 8))       # (300, 8)
    B = rng.normal(size=(200, 8)) @ rng.normal(size=(8, 8)) + 3   # (200, 8)
    out["coral_cov_match_lam0"] = float(np.abs(np.cov(coral(A, B, lam=0.0), rowvar=False) - np.cov(B, rowvar=False)).max())
    C = np.cov(B, rowvar=False) + np.eye(8)
    out["sqrt_vs_scipy_oracle"] = float(np.abs(mpow(C, 0.5) - np.real(sqrtm(C))).max())
    out["inv_sqrt_identity"] = float(np.abs(mpow(C, -0.5) @ C @ mpow(C, -0.5) - np.eye(8)).max())
    # 4. per-domain z: the test block really is centred and unit-spread on its own
    A_, B_, _ = design("domain_z", fh, *fh["splits"]["slow -> fast"], fh["anchors"]["slow -> fast"])
    out["domain_z_target_mean_sd"] = [float(np.abs(B_.mean(0)).max()), float(np.abs(B_.std(0) - 1).max())]
    # 5. the generic GDA is attempts.gda, prediction for prediction, on attempt 2's own rows
    agree = []
    for rows in (AT.y <= 1, np.ones(AT.n, bool)):
        for r_ in ("hertz bands", "order ratios"):
            for a_, b_ in AT.SPLITS.values():
                for sp_ in (False, True):
                    agree.append(bool((gda(AT.RECIPES[r_], AT.y, AT.LS, a_ & rows, b_ & rows, sp_) ==
                                       AT.gda(AT.RECIPES[r_], a_ & rows, b_ & rows, sp_)).all()))
    out["gda_matches_attempts"] = all(agree)
    return out


def reproduce():
    """Raw, minus run-up, run-up as training and order ratios on the ORIGINAL test rows (anchors kept), model
    by model, against the committed fhdata.js and attemptdata.js."""
    F, A3 = js("fhdata.js")["results"], js("attemptdata.js")["attempt3"]
    out = []
    fh_name = {"slow -> fast": "dev slow -> eval fast", "fast -> slow": "dev fast -> eval slow", "same speeds": "dev -> eval"}
    fh_rec = {"raw": "hertz bands", "runup": "hertz bands - run-up", "runup_train": "hertz bands + run-up",
              "ratios": "order ratios"}
    for task in ("detect", "five-way"):
        for split in ("slow -> fast", "fast -> slow"):
            for m, rec in fh_rec.items():
                b = RIGS["Fraunhofer"]["splits"][split][1]
                P = predict_cell("Fraunhofer", task, split, m, scored=b)
                mine = [round(bal(p, FH.TASKS[task][b]), 4) for p in P]
                pub = list(F[task][rec][fh_name[split]]["acc"].values())
                out.append({"rig": "Fraunhofer", "task": task, "split": split, "method": m, "mine": mine, "published": pub})
    mf_kind = {"raw": ("hertz bands", "raw"), "runup": ("hertz bands", "ref"), "runup_train": ("hertz bands", "rawrun"),
               "ratios": ("order ratios", "raw")}
    for task in ("imbalance", "six-way"):
        y, rows = RIGS["MAFAULDA"]["tasks"][task]
        for at_split, split in MF_NAME.items():
            b = RIGS["MAFAULDA"]["scored"][split] & rows
            for m, (rec, kind) in mf_kind.items():
                P = predict_cell("MAFAULDA", task, split, m)
                mine = [round(bal(p, y[b]), 4) for p in P]
                pub = list(A3[task][rec][at_split][kind].values())
                out.append({"rig": "MAFAULDA", "task": task, "split": split, "method": m, "mine": mine, "published": pub})
    for row in out:
        d = np.abs(np.array(row["mine"]) - np.array(row["published"]))
        row["max_abs_diff"] = round(float(d.max()), 4)
        row["median_mine"], row["median_published"] = round(float(np.median(row["mine"])), 4), round(float(np.median(row["published"])), 4)
    return out


# ----------------------------------------------------------------------------- main

def main():
    t0 = time.time()
    ck = checks()
    print(f"{time.time() - t0:5.0f}s  checks", json.dumps(ck), flush=True)
    keys = [(rig, task, split, m) for rig, R in RIGS.items() for task in R["tasks"] for split in R["splits"]
            for m in METHODS]
    gkeys = [(rig, task, split) for rig, R in RIGS.items() for task in R["tasks"] for split in R["splits"]]
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"                                       # workers inherit it: 4 x 2 threads, shared PC
    with Pool(WORKERS) as pool:
        rep = pool.apply_async(reproduce)
        preds, secs = {}, {}
        for i, (key, P, dt) in enumerate(pool.imap_unordered(job, keys), 1):
            preds[key], secs[key] = P, dt
            if i % 10 == 0 or i == len(keys):
                print(f"{time.time() - t0:5.0f}s  {i}/{len(keys)} cells (last: {' / '.join(key)}, {dt:.0f}s)", flush=True)
        gres = dict(pool.imap_unordered(gda_job, gkeys))
        rep = rep.get()
    print(f"{time.time() - t0:5.0f}s  {len(keys)} cells, slowest {max(secs.values()):.0f}s", flush=True)

    results, gda_out, rank = {}, {}, {}
    for rig, task, split in gkeys:
        R = RIGS[rig]
        y, rows = R["tasks"][task]
        b = R["scored"][split] & rows
        t, groups = y[b], R["group"][b]
        S, col = draws(t)
        Bs = {m: boot_bal(preds[(rig, task, split, m)], t, S, col) for m in METHODS}
        cell = {}
        ref = (float(np.median([bal(p, t) for p in preds[(rig, task, split, "runup")]])), Bs["runup"])
        for m in METHODS:
            c = summarize(preds[(rig, task, split, m)], t, groups, Bs[m], None if m == "runup" else ref, task)
            c["n_test"] = int(b.sum())
            cell[m] = c
        results.setdefault(rig, {}).setdefault(task, {})[split] = cell
        g = {}
        ref_med = np.median(Bs["runup"], 0)
        for v, p in gres[(rig, task, split)].items():
            bb = boot_bal(p[None], t, S, col)[0]
            g[v] = {"acc": round(bal(p, t), 4), "ci": [round(float(x), 4) for x in np.percentile(bb, [2.5, 97.5])],
                    "minus_runup": {"diff": round(bal(p, t) - ref[0], 4),
                                    "ci": [round(float(x), 4) for x in np.percentile(bb - ref_med, [2.5, 97.5])]}}
        gda_out.setdefault(rig, {}).setdefault(task, {})[split] = g
        order = sorted(METHODS, key=lambda m: -cell[m]["median"])
        rank.setdefault(rig, {}).setdefault(task, {})[split] = {
            "order": order, "runup_rank": order.index("runup") + 1,
            "beat_runup": [m for m in METHODS if m != "runup" and cell[m]["median"] > cell["runup"]["median"]],
            "beat_runup_ci_above_0": [m for m in METHODS if m != "runup" and cell[m]["minus_runup"]["ci"][0] > 0]}

    R_fh, R_mf = RIGS["Fraunhofer"], RIGS["MAFAULDA"]
    out = {"methods": METHODS, "need_cols": NEED_COLS, "needs": NEEDS,
           "models": list(FH.MODELS), "k_anchor": K_ANCHOR, "bw": BW, "n_boot": N_BOOT,
           "rigs": {"Fraunhofer": {"tasks": list(R_fh["tasks"]), "splits": list(R_fh["splits"]), "cut_rpm": round(FH.CUT),
                                   "anchor_rpm": {k: [round(float(v)) for v in FH.rpm[m]] for k, m in R_fh["anchors"].items()}},
                    "MAFAULDA": {"tasks": list(R_mf["tasks"]), "splits": list(R_mf["splits"]), "cut_rpm": round(float(60 * AT.CUT)),
                                 "anchor_rpm": {k: [round(float(60 * v)) for v in AT.hz[m]] for k, m in R_mf["anchors"].items()}}},
           "headline": [[r, t, s] for r, t in HEADLINE for s in ("slow -> fast", "fast -> slow")],
           "results": results, "gda": gda_out, "rank": rank, "checks": ck, "reproduce": rep,
           "seconds": round(time.time() - t0)}
    (HERE.parent / "baselinedata.js").write_text("window.BASE = " + json.dumps(out) + ";\n", encoding="utf-8")

    print(f"\nreproduction, max |mine - published| over the seven models:")
    for row in rep:
        print(f"  {row['rig']:10} {row['task']:9} {row['split']:12} {row['method']:12} {row['max_abs_diff']:.4f}"
              f"   median {row['median_mine']:.3f} vs {row['median_published']:.3f}")
    for rig, R in RIGS.items():
        for task in R["tasks"]:
            print(f"\n== {rig} {task}: median of 7 [95% CI] (min-max)   paired CI of (method - minus run-up)")
            for m in METHODS:
                print(f"  {METHODS[m]:40}" + "".join(
                    f"  {results[rig][task][s][m]['median']:.2f} [{results[rig][task][s][m]['ci'][0]:.2f},{results[rig][task][s][m]['ci'][1]:.2f}]"
                    f" ({results[rig][task][s][m]['min']:.2f}-{results[rig][task][s][m]['max']:.2f})"
                    + (f" d[{results[rig][task][s][m]['minus_runup']['ci'][0]:+.2f},{results[rig][task][s][m]['minus_runup']['ci'][1]:+.2f}]"
                       if m != "runup" else " " * 15) for s in R["splits"]))
            for v in ("speed", "plain"):
                print(f"  {'power-law GDA' if v == 'speed' else 'GDA, no speed term':40}" + "".join(
                    f"  {gda_out[rig][task][s][v]['acc']:.2f} [{gda_out[rig][task][s][v]['ci'][0]:.2f},{gda_out[rig][task][s][v]['ci'][1]:.2f}]"
                    + " " * 27 for s in R["splits"]))
            for s in R["splits"]:
                rk = rank[rig][task][s]
                print(f"  {s}: minus run-up ranks {rk['runup_rank']} of {len(METHODS)}; above it: {rk['beat_runup']}; "
                      f"CI above 0: {rk['beat_runup_ci_above_0']}")
    print(f"\nwrote baselinedata.js in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
