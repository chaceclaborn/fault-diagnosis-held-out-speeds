"""The SHM family (PCA projection, Mahalanobis whitening, cointegration) and a third rig (Ottawa), added to the
baselines.py head-to-head under its protocol, plus a block bootstrap and a Holm correction.

Run:  .venv/Scripts/python.exe Project/vibration/baselines_shm.py
Reads the same features as baselines.py (through baselines, fh_study, attempts, faults, zoo) and
Project/data/ottawa_features.npz (through ottawa_study). Writes Project/shmdata.js (window.SHM).
Changes no existing script and no existing *data.js.

Question. baselines.py put minus-run-up against 13 standard and combined domain-shift fixes on two rigs. It had no
method from structural health monitoring (SHM), where removing operating/environmental variation with healthy
data is old (Worden, Sohn & Farrar 2002; Yan et al. 2005; Cross, Manson, Worden & Pierce 2012; Daga et al.
2019), and no bearing rig. This adds three SHM arms (four rows) and the Ottawa rig, and asks whether "no method
beat the run-up significantly" survives a bootstrap that resamples blocks of recordings and a Holm correction.

PRE-REGISTRATION (written 2026-11-14, before any test row was scored by this script; nothing is tuned on a test
split; the k, p and r that the rules produce are run-up-only quantities, stored under "shm_info")

  Rigs, tasks, splits, models, scoring: baselines.py unchanged for Fraunhofer and MAFAULDA (its RIGS, design(),
  predict_cell(), anchors and scored rows are imported, not copied). Ottawa: ottawa_study.py's held-out-trial
  folds (3 folds pooled; the run-up recording comes from the training trials), hertz bands as the base recipe,
  fh_study's seven models. Headline = the 12 held-out-speed cells: Fraunhofer detect / five-way, MAFAULDA
  imbalance / six-way, Ottawa detect / five-way, each slow -> fast and fast -> slow. Supplementary: Fraunhofer
  "same speeds", Ottawa "held-out trial" (all speeds).

  Ottawa method details. "ratios" = every order-spectrum peak (2x-10x and the 7 defect lines) minus the 1x peak
  (log10), fh_study's order-ratio recipe on this rig's peaks. Healthy centering / healthy-target-as-training use 5
  healthy windows of the test trial inside the test speed range, evenly spaced in speed (baselines.spread_pick),
  per fold; they are dropped from the scored rows of every method, as on Fraunhofer. Run-up as training adds all of
  the run-up recording's windows (ottawa_study's "+ run-up").

  New arms. x (n, d) base features, s (n,) log10 speed, ref = run-up rows, a / b = training / scored test rows.
    pca_runup    PCA projection (Yan, Kerschen, De Boe & Golinval 2005, MSSP 19:847). Reference rows = run-up.
                 z = (x - mean_ref) / sd_ref (correlation-matrix PCA); C = Z_ref^T Z_ref / (m - 1) (d, d);
                 eigh, descending. k = the smallest k whose top-k eigenvalues reach >= 90% of trace(C).
                 Every row: e = z - z V_k V_k^T (n, d). Needs no speed reading.
    pca_pooled   the same, reference rows = training rows + unlabeled scored test rows pooled (no labels);
                 its own standardisation and its own 90% k.
    maha_runup   Mahalanobis-whitened run-up residual (Daga et al. 2019 style). r = x - g(s), baselines' minus-
                 run-up residual unchanged. Sigma = covariance of the run-up rows' leave-one-out residuals (each
                 run-up row left out of its own curve; same smoother, bandwidth 0.04 decades).
                 Ridge: Sigma_l = Sigma + 0.1 * (trace(Sigma) / d) * I.  w = r Sigma_l^{-1/2} (symmetric inverse
                 square root by eigh, i.e. ZCA whitening, so ||w||^2 is r's Mahalanobis distance under Sigma_l).
    coint_runup  Cointegration (Johansen 1988/1991; Cross, Worden & Chen 2011, Proc R Soc A 467:2712). The run-up
                 rows sorted by speed (ascending) are the "time series". Standardise and rotate as pca_runup,
                 keep the top p PC scores y = z V_p, p = min(k_90%, 12, floor((T - 2) / 5)), T = run-up rows
                 (12 = the size of the critical-value table; T/5 keeps the VECM regression overdetermined).
                 VECM: dy_t = Pi y_{t-1} + G dy_{t-1} + c + e_t (one lagged difference, unrestricted constant).
                 Rank r: sequential trace test at 5%, statistic times the Reinsel-Ahn factor (T_eff - 2p) / T_eff,
                 asymptotic critical values of MacKinnon, Haug & Michelis 1999 (case 3), table MHM_CV95.
                 Features: [z - y V_p^T, y beta_r] (n, d + r): outside the p-dim subspace unchanged, inside it
                 only the r stationary (cointegrating) combinations. r = 0 is PCA projection with k = p; r = p
                 keeps everything. Needs no speed reading for scored rows (only the run-up's speed order).
  Every new arm then gets baselines' training-row z-score and the same seven models.

  Bootstraps (all methods in a cell share its draws, so every difference is paired)
    row      test rows resampled with replacement within each task class (baselines / fh_study).
    block    contiguous blocks resampled with replacement within each task class, number per class fixed.
             Fraunhofer: block = 5 consecutive speed steps of one configuration's recording, both passes
                         (about 10 rows). Each configuration has one recording per set, so a recording cannot
                         be resampled; the two passes and neighbouring steps of one session move together.
             MAFAULDA:   block = 5 consecutive-speed runs of one fault-severity folder (42 folders).
             Ottawa:     block = one whole recording (ottawa_study's recording bootstrap).
             A block never spans two configurations / folders / recordings.
    draws    20,000 per bootstrap per cell (so the smallest attainable p, 2/20,001, is below the first Holm
             threshold 0.05/204). Seeds: np.random.default_rng([6630, cell number, 0 row | 1 block]).
    p-value  two-sided, by inverting the paired percentile interval of d* = median_m - median_runup:
             p = min(1, 2 min((1 + #{d* <= 0}) / (B + 1), (1 + #{d* >= 0}) / (B + 1))).
    Holm     one family = every method-vs-run-up comparison in the 12 headline cells (17 methods x 12 = 204),
             family-wise error 0.05, run separately for the row and the block bootstrap. Reported both ways:
             above (method better), below (run-up better).
    margin   non-inferiority of the run-up against method m in a cell: the block-bootstrap 95% upper bound of
             (m - run-up) is below +0.05. Reported as a count, not corrected.

Checks (stored under "checks"): PCA basis and variance shares against sklearn.decomposition.PCA (sklearn as a
reference oracle only) and residual orthogonal to V_k; whitening gives identity covariance with the ridge off and
||w||^2 = r Sigma^-1 r^T; Johansen eigenvalues against scipy.linalg.eigh's generalized solver and against squared
canonical correlations by QR + SVD (scipy as a reference oracle only), invariance to y -> y M, the right rank on a
simulated system with two common trends, and the trace-test machinery's simulated 95% points against the
published case-1 and case-3 values; Holm against a hand-worked vector; every scored row in exactly one block;
existing methods' medians against baselinedata.js; Ottawa raw / minus run-up / + run-up / detrended per model
against ottawadata.js on ottawa_study's own test rows.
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
import baselines as BL       # noqa: E402  Fraunhofer + MAFAULDA rigs, design(), predict_cell(), building blocks
import ottawa_study as OT    # noqa: E402  Ottawa rows, folds, healthy_curve

FH = BL.FH

SEED = 6630
PCA_SHARE = 0.90
RIDGE = 0.10
P_MAX = 12
LAG_DIFF = 1
BLOCK_STEPS = 5
N_BOOT = 20_000
ALPHA = 0.05
MARGIN = 0.05
K_ANCHOR = BL.K_ANCHOR
WORKERS = 4                  # other experiments share this PC
# 95% trace-test critical values, MacKinnon, Haug & Michelis (1999), case 3 (unrestricted constant), for
# p - r0 = 1 ... 12 common trends
MHM_CV95 = [3.841466, 15.49471, 29.79707, 47.85613, 69.81889, 95.75366, 125.6154, 159.5297, 197.3709, 239.2354,
            285.1425, 334.9837]

NEW = {"pca_runup": "PCA projection, run-up (Yan 2005)",
       "pca_pooled": "PCA projection, train + test rows (no labels)",
       "maha_runup": "Run-up residual, Mahalanobis-whitened",
       "coint_runup": "Cointegration residual, run-up (Johansen)"}
METHODS = {**BL.METHODS, **NEW}
NEEDS = {**{m: BL.NEEDS[m] for m in BL.METHODS},
         "pca_runup": (1, 0, 0, 1, 0), "pca_pooled": (1, 1, 0, 0, 0), "maha_runup": (1, 0, 0, 1, 1),
         "coint_runup": (1, 0, 0, 1, 0)}
FAMILY = {m: "SHM" for m in NEW}
FAMILY.update({m: "PHM / speed" for m in ("ratios", "detrend", "speed_input", "runup", "runup_train", "anchor",
                                          "anchor_train")})
FAMILY.update({m: "domain adaptation" for m in ("detrend_pooled", "domain_z", "coral")})
FAMILY.update({"raw": "none", "runup_domain_z": "combined", "runup_coral": "combined", "runup_anchor": "combined"})


# ----------------------------------------------------------------------------- the SHM arms (from scratch)

def pca_basis(Xr):
    """Reference rows Xr (m, d) -> mean (d,), spread (d,), eigenvectors V (d, d) and eigenvalues lam (d,) of their
    correlation matrix, descending."""
    mu, sd = Xr.mean(0), Xr.std(0, ddof=1) + 1e-12                # (d,) (d,)
    Z = (Xr - mu) / sd                                            # (m, d)
    lam, V = np.linalg.eigh(Z.T @ Z / (len(Z) - 1))               # (d,) ascending, (d, d)
    o = np.argsort(lam)[::-1]
    return mu, sd, V[:, o], np.maximum(lam[o], 0.0)


def k_rule(lam, share=PCA_SHARE):
    """Smallest k whose top-k eigenvalues reach the share of the total."""
    cum = np.cumsum(lam) / lam.sum()                              # (d,)
    return int(np.searchsorted(cum, share - 1e-12) + 1)


def pca_project(X, ref):
    """(n, d) residual after removing the reference rows' top-k principal components from every row."""
    mu, sd, V, lam = pca_basis(X[ref])
    k = k_rule(lam)
    Z = (X - mu) / sd                                             # (n, d)
    Vk = V[:, :k]                                                 # (d, k)
    return Z - (Z @ Vk) @ Vk.T, {"k": k, "share": round(float(lam[:k].sum() / lam.sum()), 4), "m": int(ref.sum())}


def loo_resid(X, s, ref):
    """(m, d) leave-one-out residuals of the run-up rows from their own healthy curve (same smoother)."""
    Xr, sr = X[ref], s[ref]
    return Xr - BL.kernel_curve(Xr, sr, np.ones(len(sr), bool), BL.BW, loo=True)


def maha_whiten(resid, R_loo, ridge=RIDGE):
    """r Sigma_l^{-1/2}: Sigma = cov of the run-up's leave-one-out residuals R_loo (m, d), ridge relative to the
    mean variance. resid (n, d) -> (n, d)."""
    S = np.cov(R_loo, rowvar=False)                               # (d, d)
    d = len(S)
    Sl = S + ridge * np.trace(S) / d * np.eye(d)
    ev = np.linalg.eigvalsh(Sl)
    return resid @ BL.mpow(Sl, -0.5), {"m": int(len(R_loo)), "d": d, "cond": round(float(ev.max() / ev.min()), 1)}


def _resid_on(Y, Zx):
    """Residuals of Y (T, q) after least squares on Zx (T, c)."""
    return Y - Zx @ np.linalg.lstsq(Zx, Y, rcond=None)[0]


def johansen_moments(Y, lag_diff=LAG_DIFF, const=True):
    """Y (T, p) levels, in order -> R0 (T_eff, p) residual of dy_t, R1 (T_eff, p) residual of y_{t-1}, both after
    regressing on [1, dy_{t-1}, ..., dy_{t-lag_diff}]."""
    dY = np.diff(Y, axis=0)                                       # (T-1, p)  dY[j] = y_{j+1} - y_j
    T_eff = len(dY) - lag_diff
    Z0 = dY[lag_diff:]                                            # (T_eff, p) dy_t
    Z1 = Y[lag_diff:-1]                                           # (T_eff, p) y_{t-1}
    cols = [dY[lag_diff - i: len(dY) - i] for i in range(1, lag_diff + 1)]
    if const:
        cols = [np.ones((T_eff, 1))] + cols
    if not cols:
        return Z0, Z1
    Zx = np.concatenate(cols, 1)                                  # (T_eff, c)
    return _resid_on(Z0, Zx), _resid_on(Z1, Zx)


def johansen(Y, lag_diff=LAG_DIFF, const=True):
    """Johansen's reduced-rank regression. Solve |lam S11 - S10 S00^-1 S01| = 0 through the Cholesky factor of
    S11 (S11 = L L^T): M = L^-1 S10 S00^-1 S01 L^-T is symmetric, M u = lam u, beta = L^-T u, so that
    beta^T S11 beta = I. Returns lam (p,) descending, beta (p, p), T_eff."""
    R0, R1 = johansen_moments(Y, lag_diff, const)
    T_eff = len(R0)
    S00, S11, S01 = R0.T @ R0 / T_eff, R1.T @ R1 / T_eff, R0.T @ R1 / T_eff     # (p, p) each
    L = np.linalg.cholesky(S11)                                   # (p, p) lower
    Li = np.linalg.inv(L)
    M = Li @ S01.T @ np.linalg.solve(S00, S01) @ Li.T             # (p, p) symmetric
    lam, U = np.linalg.eigh((M + M.T) / 2)
    o = np.argsort(lam)[::-1]
    return np.clip(lam[o], 0.0, 1 - 1e-12), Li.T @ U[:, o], T_eff


def trace_stats(lam, T_eff):
    """Trace statistic for H0: rank <= r0, r0 = 0 ... p-1: -T sum_{i > r0} log(1 - lam_i)."""
    ll = np.log(1 - lam)
    return np.array([-T_eff * ll[r0:].sum() for r0 in range(len(lam))])


def coint_rank(lam, T_eff, p, lag_diff=LAG_DIFF):
    """Sequential trace test, Reinsel-Ahn factor, MHM case-3 5% values."""
    tr = trace_stats(lam, T_eff) * (T_eff - p * (lag_diff + 1)) / T_eff
    for r0 in range(p):
        if tr[r0] < MHM_CV95[p - r0 - 1]:
            return r0, tr
    return p, tr


def coint_features(X, s, ref):
    """(n, d + r): [z - y V_p^T, y beta_r], the run-up's cointegrating combinations of its top-p PC scores."""
    mu, sd, V, lam = pca_basis(X[ref])
    T = int(ref.sum())
    k = k_rule(lam)
    p = min(k, P_MAX, (T - 2) // 5)
    Z = (X - mu) / sd                                             # (n, d)
    Vp = V[:, :p]                                                 # (d, p)
    Y = Z @ Vp                                                    # (n, p)
    o = np.argsort(s[ref], kind="stable")
    lamJ, beta, T_eff = johansen(Y[ref][o])
    r, tr = coint_rank(lamJ, T_eff, p)
    out = np.c_[Z - Y @ Vp.T, Y @ beta[:, :r]]
    return out, {"T": T, "k90": k, "p": p, "r": int(r), "T_eff": int(T_eff),
                 "eig": [round(float(v), 4) for v in lamJ], "trace_ra": [round(float(v), 2) for v in tr],
                 "cv95": [MHM_CV95[p - r0 - 1] for r0 in range(p)]}


# ----------------------------------------------------------------------------- Ottawa as a third rig

OTT_SPLITS = {"slow -> fast": "held-out trial, slow -> fast", "fast -> slow": "held-out trial, fast -> slow",
              "held-out trial": "held-out trial"}
_O = OT.D["order"]
OTT_RATIOS = _O[:, 31:47] - _O[:, [30]]                           # (n, 16) log10 peak / 1x peak, 2x-10x + 7 defect lines


def ott_fold(split, f):
    """baselines' rig interface for one Ottawa fold: base, ratios, resid (this fold's run-up), s, ref, healthy,
    training rows, scored rows, anchors."""
    tr, te, ru = OT.FOLDS[OTT_SPLITS[split]][f]
    ref = OT.name == ru
    X = OT.FAMILIES["hertz bands"]                                # (n, 30)
    anch = np.zeros(OT.n, bool)
    anch[BL.spread_pick(np.flatnonzero(te & (OT.cls == 0)), OT.LS, K_ANCHOR)] = True
    return {"base": X, "ratios": OTT_RATIOS, "resid": X - OT.healthy_curve(X, ref), "s": OT.LS, "ref": ref,
            "healthy": OT.cls == 0, "a": tr, "b": te & ~anch, "b_orig": te, "anch": anch, "runup": ru}


OTT_TASKS = {"detect": OT.TASKS["detect"], "five-way": OT.TASKS["five-way"]}
RIG_TASKS = {"Fraunhofer": ["detect", "five-way"], "MAFAULDA": ["imbalance", "six-way"], "Ottawa": ["detect", "five-way"]}
RIG_SPLITS = {"Fraunhofer": ["slow -> fast", "fast -> slow", "same speeds"], "MAFAULDA": ["slow -> fast", "fast -> slow"],
              "Ottawa": ["slow -> fast", "fast -> slow", "held-out trial"]}
HEADLINE = [(r, t, s) for r in RIG_TASKS for t in RIG_TASKS[r] for s in ("slow -> fast", "fast -> slow")]


# ----------------------------------------------------------------------------- one interface for every cell

def shm_X(method, R, a, b):
    if method == "pca_runup":
        return pca_project(R["base"], R["ref"])[0]
    if method == "pca_pooled":
        return pca_project(R["base"], a | b)[0]
    if method == "maha_runup":
        return maha_whiten(R["resid"], loo_resid(R["base"], R["s"], R["ref"]))[0]
    if method == "coint_runup":
        return coint_features(R["base"], R["s"], R["ref"])[0]
    raise KeyError(method)


def zfit(X, a, b):
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12                    # training rows only
    return (X[a] - mu) / sd, (X[b] - mu) / sd


def run_models(models, A, ya, B):
    return np.stack([np.asarray(m(A, ya, B)).astype(int) for m in models.values()])   # (7, |b|)


def job(key):
    """key = (rig, task, split, method, fold, orig) -> (key, P (7, m), scored row indices (m,), seconds)."""
    rig, task, split, method, f, orig = key
    t0 = time.time()
    if rig == "Ottawa":
        R = ott_fold(split, f)
        y = OTT_TASKS[task]
        a, b = R["a"], (R["b_orig"] if orig else R["b"])
        if method in NEW:
            A, B = zfit(shm_X(method, R, a, b), a, b)
        else:
            A, B, a = BL.design(method, R, a, b, R["anch"])
        P = run_models(FH.MODELS, A, y[a], B)
    else:
        R = BL.RIGS[rig]
        y, rows = R["tasks"][task]
        a = R["splits"][split][0] & rows
        b = R["scored"][split] & rows
        if method in NEW:
            A, B = zfit(shm_X(method, R, a, b), a, b)
            P = run_models(R["models"][task], A, y[a], B)
        else:
            P = BL.predict_cell(rig, task, split, method)
    return key, P, np.flatnonzero(b), time.time() - t0


# ----------------------------------------------------------------------------- blocks and the two bootstraps

def _fh_blocks():
    """(n,) block label: configuration recording, 5 consecutive speed steps, both passes."""
    step = np.zeros(FH.n, int)
    for nm in np.unique(FH.D["name"]):
        for ps in (1, 2):
            m = np.flatnonzero((FH.D["name"] == nm) & (FH.D["pass"] == ps))
            step[m[np.argsort(FH.rpm[m], kind="stable")]] = np.arange(len(m))
    return np.array([f"{nm}|{st}" for nm, st in zip(FH.D["name"], step)]), step


def _mf_blocks():
    folder = np.array([os.path.dirname(p) for p in BL.AT.FZ.D["path"]])
    step = np.zeros(BL.AT.n, int)
    for fo in np.unique(folder):
        m = np.flatnonzero(folder == fo)
        step[m[np.argsort(BL.AT.hz[m], kind="stable")]] = np.arange(len(m))
    return np.array([f"{fo}|{st}" for fo, st in zip(folder, step)]), step


def blocks_for(rig, idx):
    """(m,) block id of each scored row idx: within each recording / folder, the scored speed steps in order,
    cut into runs of BLOCK_STEPS. Ottawa: the recording."""
    if rig == "Ottawa":
        return np.unique(OT.name[idx], return_inverse=True)[1]
    lab, step = _FH_LAB if rig == "Fraunhofer" else _MF_LAB
    sweep = np.array([s.split("|")[0] for s in lab[idx]])
    out = np.empty(len(idx), object)
    for sw in np.unique(sweep):
        m = sweep == sw
        st = step[idx[m]]
        u = np.unique(st)                                         # scored steps of this sweep, ascending
        pos = np.searchsorted(u, st)
        out[m] = [f"{sw}#{q // BLOCK_STEPS}" for q in pos]
    return np.unique(out.astype(str), return_inverse=True)[1]


_FH_LAB, _MF_LAB = _fh_blocks(), _mf_blocks()


def boot_design(t, blk, seed):
    """Draw weights once per cell. Row: per class, multinomial counts over its rows (B, m_c). Block: per class,
    multinomial counts over its blocks (B, nb_c) and the (nb_c, m_c) block-membership matrix."""
    row, block = [], []
    rng_r, rng_b = np.random.default_rng([SEED, seed, 0]), np.random.default_rng([SEED, seed, 1])
    for c in np.unique(t):
        ix = np.flatnonzero(t == c)
        m_c = len(ix)
        row.append((ix, rng_r.multinomial(m_c, np.full(m_c, 1 / m_c), size=N_BOOT).astype(np.float32)))
        bl = np.unique(blk[ix], return_inverse=True)[1]           # (m_c,) 0..nb_c-1
        nb = bl.max() + 1
        Mem = np.zeros((nb, m_c), np.float32)
        Mem[bl, np.arange(m_c)] = 1
        W = rng_b.multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT).astype(np.float32)   # (B, nb)
        block.append((ix, W, Mem))
    return row, block


def boot_medians(P, t, design):
    """(B,) median-of-7 balanced accuracy on each draw, row and block. P (7, m)."""
    row, block = design
    hit = (P.T == t[:, None]).astype(np.float32)                  # (m, 7)
    acc_r = np.mean([W @ hit[ix] / len(ix) for ix, W in row], 0)  # (B, 7)
    acc_b = np.mean([(W @ (Mem @ hit[ix])) / (W @ Mem.sum(1))[:, None] for ix, W, Mem in block], 0)   # (B, 7)
    return np.median(acc_r, 1), np.median(acc_b, 1)


def boot_p(d):
    """Two-sided p from inverting the paired percentile interval."""
    B = len(d)
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (B + 1), (1 + (d >= 0).sum()) / (B + 1))))


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


# ----------------------------------------------------------------------------- checks

def _js(name):
    try:
        return json.loads((HERE.parent / name).read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))
    except Exception as e:                                        # another job may be rewriting it
        return {"_error": repr(e)}


def checks():
    out = {}
    fh = BL.RIGS["Fraunhofer"]
    X, ref = fh["base"], fh["ref"]
    # 1. PCA: basis and variance shares against sklearn (reference oracle only); residual orthogonal to V_k
    from sklearn.decomposition import PCA                         # sklearn used ONLY as a reference oracle
    mu, sd, V, lam = pca_basis(X[ref])
    k = k_rule(lam)
    sk = PCA().fit((X[ref] - mu) / sd)
    out["pca_var_ratio_vs_sklearn"] = float(np.abs(sk.explained_variance_ratio_[:k] - lam[:k] / lam.sum()).max())
    out["pca_axes_vs_sklearn"] = float(np.abs(np.abs(np.sum(sk.components_[:k] * V[:, :k].T, 1)) - 1).max())
    E, info = pca_project(X, ref)
    out["pca_resid_dot_Vk"] = float(np.abs(E @ V[:, :k]).max())
    out["pca_runup_share_left"] = round(float((E[ref] ** 2).sum() / (((X[ref] - mu) / sd) ** 2).sum()), 4)
    # 2. whitening: ridge off -> identity covariance on the run-up's residuals (m = 161 > d = 60); and
    #    ||w||^2 = r Sigma_l^-1 r^T
    R_loo = loo_resid(X, fh["s"], ref)
    W0, _ = maha_whiten(R_loo, R_loo, ridge=0.0)
    out["whiten_identity_ridge0"] = float(np.abs(np.cov(W0, rowvar=False) - np.eye(X.shape[1])).max())
    Wl, _ = maha_whiten(fh["resid"][:50], R_loo)
    S = np.cov(R_loo, rowvar=False)
    Sl = S + RIDGE * np.trace(S) / len(S) * np.eye(len(S))
    md = np.einsum("ij,ij->i", fh["resid"][:50], np.linalg.solve(Sl, fh["resid"][:50].T).T)
    out["whiten_mahalanobis_identity"] = float(np.abs((Wl ** 2).sum(1) - md).max() / md.max())
    # 3. Johansen on a simulated system: 4 series, 2 common random-walk trends, AR(1) noise -> r = 2
    rng = np.random.default_rng(SEED)
    T = 400
    tau = np.cumsum(rng.normal(size=(T, 2)), 0)                   # (T, 2) common trends
    A_ = rng.normal(size=(4, 2))                                  # (4, 2) loadings
    u = np.zeros((T, 4))
    e = rng.normal(size=(T, 4))
    for t in range(1, T):
        u[t] = 0.5 * u[t - 1] + e[t]
    Ysim = tau @ A_.T + u                                         # (T, 4)
    lamJ, beta, T_eff = johansen(Ysim)
    r, _ = coint_rank(lamJ, T_eff, 4)
    out["johansen_sim_rank_true2"] = int(r)
    bA = beta[:, :2].T @ A_                                        # (2, 2) ~ 0 if beta kills the trends
    out["johansen_sim_beta_dot_loadings_rel"] = float(np.abs(bA).max() / np.abs(beta[:, :2]).max() / np.abs(A_).max())
    #    eigenvalues: scipy's generalized symmetric solver (reference oracle only) and squared canonical
    #    correlations by QR + SVD
    from scipy.linalg import eigh as sp_eigh                      # scipy used ONLY as a reference oracle
    R0, R1 = johansen_moments(Ysim)
    S00, S11, S01 = R0.T @ R0 / len(R0), R1.T @ R1 / len(R0), R0.T @ R1 / len(R0)
    lam_sp = np.sort(sp_eigh(S01.T @ np.linalg.solve(S00, S01), S11, eigvals_only=True))[::-1]
    out["johansen_eig_vs_scipy"] = float(np.abs(lam_sp - lamJ).max())
    q0, q1 = np.linalg.qr(R0)[0], np.linalg.qr(R1)[0]
    cc = np.linalg.svd(q0.T @ q1, compute_uv=False) ** 2
    out["johansen_eig_vs_canonical_corr"] = float(np.abs(np.sort(cc)[::-1] - lamJ).max())
    Mx = rng.normal(size=(4, 4))
    out["johansen_invariance"] = float(np.abs(johansen(Ysim @ Mx)[0] - lamJ).max())
    #    trace-test machinery: simulated 95% points at T = 1,000 against MHM's published asymptotic values.
    #    Case 1 (no constant, random walks): 4.1299 (1 trend), 12.3209 (2). Case 3 (constant, random walks with
    #    drift): 3.8415 (1), 15.4947 (2).
    sim = {}
    for name_, const, drift, q, pub in (("case1_q1", False, 0.0, 1, 4.129906), ("case1_q2", False, 0.0, 2, 12.3209),
                                        ("case3_q1", True, 1.0, 1, 3.841466), ("case3_q2", True, 1.0, 2, 15.49471)):
        st = []
        for _ in range(2000):
            Yq = np.cumsum(rng.normal(size=(1000, q)) + drift, 0)
            l_, _, Te = johansen(Yq, const=const)
            st.append(trace_stats(l_, Te)[0])
        sim[name_] = {"simulated": round(float(np.percentile(st, 95)), 3), "published": pub}
    out["trace_cv_sim_vs_published"] = sim
    # 4. Holm on a hand-worked vector: p = (0.01, 0.04, 0.03, 0.005) -> (0.03, 0.06, 0.06, 0.02)
    out["holm_hand"] = bool(np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]))
    # 5. blocks: every scored row in exactly one block, no block spans two recordings / folders
    ok = True
    for rig in ("Fraunhofer", "MAFAULDA"):
        R = BL.RIGS[rig]
        lab = _FH_LAB[0] if rig == "Fraunhofer" else _MF_LAB[0]
        for sp in R["splits"]:
            idx = np.flatnonzero(R["scored"][sp])
            bk = blocks_for(rig, idx)
            sw = np.array([s.split("|")[0] for s in lab[idx]])
            ok &= len(bk) == len(idx) and all(len(set(sw[bk == q])) == 1 for q in np.unique(bk))
    out["blocks_partition"] = bool(ok)
    return out


# ----------------------------------------------------------------------------- main

def shm_info():
    """The k, p, r and conditioning each SHM arm produced, per rig (Ottawa per fold). Run-up rows only, except
    pca_pooled, whose k depends on the cell."""
    info = {}
    for rig in ("Fraunhofer", "MAFAULDA"):
        R = BL.RIGS[rig]
        info[rig] = {"pca_runup": pca_project(R["base"], R["ref"])[1],
                     "maha_runup": maha_whiten(R["resid"], loo_resid(R["base"], R["s"], R["ref"]))[1],
                     "coint_runup": coint_features(R["base"], R["s"], R["ref"])[1]}
    info["Ottawa"] = {}
    for sp in ("slow -> fast", "fast -> slow"):
        for f in range(3):
            R = ott_fold(sp, f)
            info["Ottawa"][f"{sp} fold {f + 1} ({R['runup']})"] = {
                "pca_runup": pca_project(R["base"], R["ref"])[1],
                "maha_runup": maha_whiten(R["resid"], loo_resid(R["base"], R["s"], R["ref"]))[1],
                "coint_runup": coint_features(R["base"], R["s"], R["ref"])[1]}
    return info


def main():
    t0 = time.time()
    ck = checks()
    print(f"{time.time() - t0:5.0f}s  checks", json.dumps(ck), flush=True)
    info = shm_info()
    print(f"{time.time() - t0:5.0f}s  shm_info", json.dumps(info), flush=True)

    keys = []
    for rig in RIG_TASKS:
        for task in RIG_TASKS[rig]:
            for split in RIG_SPLITS[rig]:
                for m in METHODS:
                    for f in (range(3) if rig == "Ottawa" else (0,)):
                        keys.append((rig, task, split, m, f, False))
    rkeys = [("Ottawa", task, split, m, f, True) for task in RIG_TASKS["Ottawa"] for split in RIG_SPLITS["Ottawa"]
             for m in ("raw", "runup", "runup_train", "detrend") for f in range(3)]
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"                                       # workers inherit it: 4 x 2 threads, shared PC
    preds, secs = {}, {}
    with Pool(WORKERS) as pool:
        allk = keys + rkeys
        for i, (key, P, idx, dt) in enumerate(pool.imap_unordered(job, allk, chunksize=2), 1):
            preds[key], secs[key] = (P, idx), dt
            if i % 50 == 0 or i == len(allk):
                print(f"{time.time() - t0:5.0f}s  {i}/{len(allk)} jobs (last: {' / '.join(map(str, key[:4]))}, {dt:.0f}s)",
                      flush=True)
    t_fit = time.time() - t0

    def cell_preds(rig, task, split, m, orig=False):
        fs = range(3) if rig == "Ottawa" else (0,)
        parts = [preds[(rig, task, split, m, f, orig)] for f in fs]
        return np.concatenate([p for p, _ in parts], 1), np.concatenate([i for _, i in parts])

    # reproduction: Ottawa on ottawa_study's own test rows (anchors kept), per model, against ottawadata.js
    OTJ, BJ = _js("ottawadata.js"), _js("baselinedata.js")
    rec_name = {"raw": "hertz bands", "runup": "hertz bands - run-up", "runup_train": "hertz bands + run-up",
                "detrend": "hertz bands, detrended"}
    reproduce = []
    for task in RIG_TASKS["Ottawa"]:
        for split in RIG_SPLITS["Ottawa"]:
            for m in rec_name:
                P, idx = cell_preds("Ottawa", task, split, m, orig=True)
                mine = [round(BL.bal(p, OTT_TASKS[task][idx]), 4) for p in P]
                try:
                    pub = list(OTJ["results"][task][rec_name[m]][OTT_SPLITS[split]]["acc"].values())
                    dmax = round(float(np.abs(np.array(mine) - np.array(pub)).max()), 4)
                except Exception:
                    pub, dmax = None, None
                reproduce.append({"rig": "Ottawa", "task": task, "split": split, "method": m, "mine": mine,
                                  "published": pub, "max_abs_diff": dmax})

    # scoring
    results, cells, ncell = {}, [], 0
    for rig in RIG_TASKS:
        for task in RIG_TASKS[rig]:
            for split in RIG_SPLITS[rig]:
                ncell += 1
                y = OTT_TASKS[task] if rig == "Ottawa" else BL.RIGS[rig]["tasks"][task][0]
                grp = OT.cls if rig == "Ottawa" else BL.RIGS[rig]["group"]
                Pr, idx = cell_preds(rig, task, split, "runup")
                t = y[idx]
                blk = blocks_for(rig, idx)
                des = boot_design(t, blk, ncell)
                meds = {}
                for m in METHODS:
                    P, idx_m = cell_preds(rig, task, split, m)
                    assert np.array_equal(idx_m, idx)
                    meds[m] = (P, *boot_medians(P, t, des))
                cell = {}
                for m, (P, mr, mb) in meds.items():
                    accs = [BL.bal(p, t) for p in P]
                    c = {"acc": [round(v, 4) for v in accs], "median": round(float(np.median(accs)), 4),
                         "min": round(min(accs), 4), "max": round(max(accs), 4),
                         "ci_row": [round(float(v), 4) for v in np.percentile(mr, [2.5, 97.5])],
                         "ci_block": [round(float(v), 4) for v in np.percentile(mb, [2.5, 97.5])],
                         "n_test": int(len(t)), "n_blocks": int(len(np.unique(blk)))}
                    if m != "runup":
                        dr, db = mr - meds["runup"][1], mb - meds["runup"][2]
                        c["vs_runup"] = {
                            "diff": round(float(np.median(accs) - np.median([BL.bal(p, t) for p in meds["runup"][0]])), 4),
                            "ci_row": [round(float(v), 4) for v in np.percentile(dr, [2.5, 97.5])],
                            "ci_block": [round(float(v), 4) for v in np.percentile(db, [2.5, 97.5])],
                            "p_row": boot_p(dr), "p_block": boot_p(db)}
                    want = (lambda g: int(g > 0)) if task in ("detect", "imbalance") else (lambda g: g)
                    gg = grp[idx]
                    c["recall_by_group"] = {int(g): round(float(np.median([(p[gg == g] == want(g)).mean() for p in P])), 4)
                                            for g in np.unique(gg)}
                    cell[m] = c
                results.setdefault(rig, {}).setdefault(task, {})[split] = cell
                print(f"{time.time() - t0:5.0f}s  scored {rig} {task} {split}: {len(t)} rows, {len(np.unique(blk))} blocks",
                      flush=True)

    # Holm over the 12 headline cells x 17 methods, row and block separately
    fam = [(r, t, s, m) for r, t, s in HEADLINE for m in METHODS if m != "runup"]
    holm_out = {}
    for kind in ("row", "block"):
        ps = np.array([results[r][t][s][m]["vs_runup"][f"p_{kind}"] for r, t, s, m in fam])
        adj = holm(ps)
        for (r, t, s, m), pa in zip(fam, adj):
            v = results[r][t][s][m]["vs_runup"]
            v[f"p_holm_{kind}"] = round(float(pa), 5)
            lo, hi = v[f"ci_{kind}"]
            v[f"call_{kind}"] = "above" if lo > 0 else "below" if hi < 0 else "tied"
            v[f"call_holm_{kind}"] = ("above" if v["diff"] > 0 else "below") if pa <= ALPHA else "tied"
        holm_out[kind] = {
            "family_size": len(fam), "alpha": ALPHA, "min_attainable_p": round(2 / (N_BOOT + 1), 6),
            "above_unadjusted": [list(f) for f in fam if results[f[0]][f[1]][f[2]][f[3]]["vs_runup"][f"call_{kind}"] == "above"],
            "above_holm": [list(f) for f in fam if results[f[0]][f[1]][f[2]][f[3]]["vs_runup"][f"call_holm_{kind}"] == "above"],
            "below_unadjusted": sum(results[f[0]][f[1]][f[2]][f[3]]["vs_runup"][f"call_{kind}"] == "below" for f in fam),
            "below_holm": sum(results[f[0]][f[1]][f[2]][f[3]]["vs_runup"][f"call_holm_{kind}"] == "below" for f in fam)}

    # per-method tallies over the headline cells, ranks, change from raw, non-inferiority
    summary = {}
    ranks = {m: [] for m in METHODS}
    for r, t, s in HEADLINE:
        cm = results[r][t][s]
        v = np.array([cm[m]["median"] for m in METHODS])
        for m, x in zip(METHODS, v):
            ranks[m].append(1 + (v > x + 1e-12).sum() + 0.5 * ((np.abs(v - x) <= 1e-12).sum() - 1))
    for m in METHODS:
        row = {"mean_rank": round(float(np.mean(ranks[m])), 2),
               "mean_rank_fh_mf": round(float(np.mean(ranks[m][:8])), 2),
               "mean_rank_ottawa": round(float(np.mean(ranks[m][8:])), 2),
               "mean_change_from_raw": round(float(np.mean([results[r][t][s][m]["median"] - results[r][t][s]["raw"]["median"]
                                                             for r, t, s in HEADLINE])), 4),
               "best_or_tied": int(sum(results[r][t][s][m]["median"] >= max(results[r][t][s][q]["median"] for q in METHODS) - 1e-12
                                       for r, t, s in HEADLINE))}
        if m != "runup":
            vs = [results[r][t][s][m]["vs_runup"] for r, t, s in HEADLINE]
            for kind in ("row", "block"):
                for tag in ("", "holm_"):
                    calls = [v[f"call_{tag}{kind}"] for v in vs]
                    row[f"{tag}{kind}"] = {c: calls.count(c) for c in ("below", "tied", "above")}
            row["runup_noninferior_block"] = int(sum(v["ci_block"][1] < MARGIN for v in vs))
        summary[m] = row

    # existing methods' medians against baselinedata.js (deterministic models, same rows)
    base_diff = None
    if "results" in BJ:
        base_diff = max(abs(results[r][t][s][m]["median"] - BJ["results"][r][t][s][m]["median"])
                        for r in ("Fraunhofer", "MAFAULDA") for t in RIG_TASKS[r] for s in RIG_SPLITS[r] for m in BL.METHODS)
    ck["existing_medians_vs_baselinedata_js"] = base_diff
    ck["ottawa_reproduce_max_abs_diff"] = max((x["max_abs_diff"] for x in reproduce if x["max_abs_diff"] is not None),
                                              default=None)

    out = {"methods": METHODS, "family": FAMILY, "need_cols": BL.NEED_COLS, "needs": NEEDS, "models": list(FH.MODELS),
           "prereg": {"pca_share": PCA_SHARE, "ridge": RIDGE, "p_max": P_MAX, "lag_diff": LAG_DIFF,
                      "block_steps": BLOCK_STEPS, "n_boot": N_BOOT, "alpha": ALPHA, "margin": MARGIN, "seed": SEED,
                      "k_anchor": K_ANCHOR, "bw": BL.BW, "mhm_cv95": MHM_CV95},
           "headline": [list(c) for c in HEADLINE], "rig_tasks": RIG_TASKS, "rig_splits": RIG_SPLITS,
           "results": results, "holm": holm_out, "summary": summary, "shm_info": info, "checks": ck,
           "reproduce_ottawa": reproduce, "seconds_fit": round(t_fit), "seconds": round(time.time() - t0)}
    (HERE.parent / "shmdata.js").write_text("window.SHM = " + json.dumps(out) + ";\n", encoding="utf-8")

    # console
    print("\nchecks:", json.dumps(ck))
    print("ottawa reproduction max |mine - ottawadata.js|:", ck["ottawa_reproduce_max_abs_diff"])
    for r, t, s in HEADLINE + [("Fraunhofer", t_, "same speeds") for t_ in RIG_TASKS["Fraunhofer"]] + \
            [("Ottawa", t_, "held-out trial") for t_ in RIG_TASKS["Ottawa"]]:
        print(f"\n== {r} {t} {s}: median [row CI] [block CI]   diff vs run-up, p row / p block, Holm row / block")
        for m in METHODS:
            c = results[r][t][s][m]
            line = f"  {METHODS[m]:46} {c['median']:.3f} [{c['ci_row'][0]:.2f},{c['ci_row'][1]:.2f}] [{c['ci_block'][0]:.2f},{c['ci_block'][1]:.2f}]"
            if m != "runup":
                v = c["vs_runup"]
                line += (f"  {v['diff']:+.3f} r[{v['ci_row'][0]:+.2f},{v['ci_row'][1]:+.2f}] b[{v['ci_block'][0]:+.2f},{v['ci_block'][1]:+.2f}]"
                         f"  p {v['p_row']:.4f}/{v['p_block']:.4f}")
                if "p_holm_row" in v:
                    line += f"  holm {v['call_holm_row']}/{v['call_holm_block']}"
            print(line)
    print("\nsummary over the 12 headline cells:")
    for m in sorted(METHODS, key=lambda q: summary[q]["mean_rank"]):
        S_ = summary[m]
        extra = "" if m == "runup" else (f"  row {S_['row']}  block {S_['block']}  holm row {S_['holm_row']}  holm block {S_['holm_block']}"
                                         f"  noninf {S_['runup_noninferior_block']}")
        print(f"  {METHODS[m]:46} rank {S_['mean_rank']:5.2f} (FH+MF {S_['mean_rank_fh_mf']:5.2f}, OTT {S_['mean_rank_ottawa']:5.2f})"
              f"  d_raw {S_['mean_change_from_raw']:+.3f}  best {S_['best_or_tied']}{extra}")
    for kind in ("row", "block"):
        h = holm_out[kind]
        print(f"\nHolm ({kind}): above unadjusted {h['above_unadjusted']}\n  above after Holm {h['above_holm']}"
              f"\n  below unadjusted {h['below_unadjusted']}, below after Holm {h['below_holm']} of {h['family_size']}")
    print(f"\nwrote shmdata.js in {time.time() - t0:.0f}s (model fitting {t_fit:.0f}s)")


if __name__ == "__main__":
    main()
