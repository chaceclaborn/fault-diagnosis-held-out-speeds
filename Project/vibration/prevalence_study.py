"""When do the health labels in the reference matter? A fault-prevalence stress test on three rigs.

Run:  .venv/Scripts/python.exe Project/vibration/prevalence_study.py            (full run, writes prevalencedata.js)
      .venv/Scripts/python.exe Project/vibration/prevalence_study.py --pilot    (2 draws, timing + checks only)
Reads the features through baselines.py (Fraunhofer, MAFAULDA) and ottawa_study.py (Ottawa): same rows, run-ups,
held-out-speed splits and seven from-scratch models. Writes Project/prevalencedata.js (window.PREV). Nothing in the
existing scripts or *data.js files is changed. Notes: Reference/notes/project-exp-prevalence.md.

---------------------------------------------------------------------------------------------------- derivation
x (d,) a row's features at log10 speed s, class c in {h (healthy), f (fault)}.  x = mu_c(s) + e,  E[e | c, s] = 0.
Fault offset from healthy:  Delta_c(s) = mu_c(s) - mu_h(s)            (Delta_h = 0 if the run-up is healthy truth)

  minus run-up       r  = x - mu_h(s)                    a class-c row sits at Delta_c(s) + e
  label-free fit     m(s) = E[x | s] over the reference rows = sum_c pi_c(s) mu_c(s),  pi_c(s) = P(c | s) there
                     r' = x - m(s) = r - b(s),           b(s) = m(s) - mu_h(s) = sum_c pi_c(s) Delta_c(s)

So a label-free reference is the run-up residual minus ONE class-independent vector b(s). The class differences
are untouched (r'_f - r'_h = r_f - r_h). What hurts is that the classifier is fit at the training speeds and
applied at the test speeds: every test row moves by -[b(test speeds) - b(training speeds)] relative to the
training rows. b is harmless only if it takes the same value at both, which needs pi(s) and Delta_c(s) to not
change between the two speed ranges.

Per-domain z (and CORAL's first step) centres each domain on its own mean, sum_c pi_c^D mu_c: to first order the
same mean shift, without the within-domain speed curve. The training-row detrend fits one line through the
training rows and extrapolates it, so it sees only the training rows' pi(s) and Delta(s).

One number per condition. The separation axis w (d,) is diagonal LDA on the training rows' run-up residuals,
scaled so the healthy-to-fault distance is exactly 1:
    w = (Dbar / v) / sum_j (Dbar_j^2 / v_j),   Dbar = mean_f r - mean_h r,   v = pooled within-class variance
    delta_beta = w . (mean_test b - mean_train b)       fraction of the class separation the test rows move by
With domain fault shares pi^tr, pi^te and each class's mean offset Delta_c^D in each domain, exactly
(midpoint split, ab - a'b' = (a - a')(b + b')/2 + (a + a')(b - b')/2):
    delta_beta = (pi^te - pi^tr) * S  +  d_h + pibar * (d_f - d_h)
    S = w . (Dbar_f - Dbar_h) averaged over both domains (about 1),  d_c = w . (Delta_c^te - Delta_c^tr)
    (a) prevalence term: the train/test fault-share gap times the separation
    (b) offset-drift term: the healthy class's own drift d_h (cancels against the healthy class: harmless)
        plus pibar times the differential drift H = d_f - d_h (class-slope heterogeneity and class-specific
        session effects). Under the label-free fit the HEALTHY class moves by -(pi gap * S + pibar * H) and the
        fault class by (1 - pibar) H - pi gap * S; under the run-up they move by d_h and d_f.
Predictions, written before any run:
    P1  pooled detrend: paired loss to minus run-up grows with the prevalence-speed ramp (design R) and with the
        between-domain share gap (design L); it is smaller under a within-domain ramp with no gap (design W).
    P2  minus run-up: flat across every design (its reference never sees the subsample).
    P3  per-domain z and CORAL: hurt by L and R (label shift between domains), not by W.
        training-row detrend: hurt by W and R (a tilted line extrapolates), not by L.
    P4  the measured delta_beta of the pooled fit matches its a-priori value from the design shares and the
        full-data class offsets, and the pooled detrend's loss grows with |delta_beta|.
    P5  flat prevalence p (design P): pooled detrend's delta_beta moves with slope H in p; where H is large it
        should do best with a mostly-healthy reference and worst with a mostly-faulty one.

------------------------------------------------------------------------------------------------------ protocol
Rigs and tasks (binary, balanced accuracy, chance 0.50), splits as published:
    Fraunhofer detect     dev <= 1,479 RPM -> eval above, and the reverse (anchors dropped as in baselines.py)
    MAFAULDA imbalance    slow half -> fast half at 2,165 RPM, and the reverse
    Ottawa detect         held-out trial, slow -> fast and fast -> slow at 20.3 Hz; 3 folds pooled per draw
Subsampling (pre-registered, fixed before any score was seen):
    Each domain (train side, test side) is cut into K = 3 speed bins at the tertiles of its healthy candidates'
    speeds. Every bin gets the same row count N_bin, fixed per rig, split, fold and domain for every design and
    level: N_bin = floor(min over bins of min(healthy, fault available) / 0.8), so a bin can hold any fault share
    from 0.2 to 0.8. Within a bin the fault count is round(p * N_bin), the rest healthy.
    Fault share p(bin), with D = 0 for the slow domain and 1 for the fast one, k the bin, strength kappa:
        R  prevalence-speed ramp   p = 0.5 + kappa * 0.3 * (2u - 1) / (5/6),  u = (3D + k + 0.5) / 6
           (one ramp over both domains: 0.2 at the slowest bin to 0.8 at the fastest at kappa = 1)
        L  label shift             p = 0.5 + kappa * 0.3 * (2D - 1)     (0.2 everywhere slow, 0.8 everywhere fast)
        W  within-domain ramp      p = 0.5 + kappa * 0.3 * (2v - 1) / (2/3),  v = (k + 0.5) / 3   (no domain gap)
        P  flat prevalence         p = 0.5 + kappa * 0.3, kappa in {-1, -0.5, 0, 0.5, 1}  (0.2 ... 0.8 everywhere)
    kappa in {0, 0.25, 0.5, 0.75, 1}. kappa = 0 is one shared condition (0.5 everywhere). 17 conditions.
    Positive kappa = fault share rises with speed, so slow -> fast tests on the fault-heavier side, fast -> slow
    on the healthier side.
    Draws: N_DRAWS = 24 per condition. Draw j of fold-unit u uses one uniform key per row from
    numpy default_rng([6630, u, j]); a bin takes the rows with the smallest keys in each class. The keys are shared
    by every design, level and method (common random numbers), so all methods are scored on the same rows.
Methods (baselines.py definitions, hertz bands): raw, minus run-up, detrend (training rows), detrend (train + test
    rows, the same smoother as the run-up, leave-one-out), per-domain z, CORAL. Nothing is tuned.
Scoring: per draw, balanced accuracy of each of the seven models over the scored test rows (Ottawa: three folds
    pooled), then the median of the seven. Per condition: mean over the 24 draws, 95% bootstrap interval over
    draws (2,000 resamples), and the paired difference from minus run-up on the same draws.
Diagnostics (labels used for analysis only, never by a method): realized fault shares and corr(fault, log speed);
    delta_beta of every method (measured on the rows the method used); the a-priori delta_beta of the pooled fit
    from the design shares and the full-data class offsets per bin; the local prediction sum_c pi~_c(s) Delta^_c(s)
    (pi~ the smoother's own kernel-weighted class share, Delta^ from all candidate rows of that class in the domain);
    each class's mean shift along w under each method.
Natural data (no subsampling): the same six methods on every candidate row, reproduced against baselinedata.js and
    ottawadata.js; the natural correlation, share gap, class drifts and slopes that explain the rig differences.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import baselines as BL       # noqa: E402  Fraunhofer + MAFAULDA rows, run-ups, splits, models, CORAL, detrend
import fh_study as FH        # noqa: E402  the seven two-or-more-class models (Fraunhofer, Ottawa)
import ottawa_study as OS    # noqa: E402  Ottawa rows, folds, run-up rule, healthy_curve

SEED = 6630
BW = 0.04
K_BINS = 3
P_BAR, SPAN = 0.5, 0.3                       # fault share 0.2 ... 0.8 at full strength
P_MIN, P_MAX = P_BAR - SPAN, P_BAR + SPAN
LEVELS = (0.25, 0.5, 0.75, 1.0)              # plus the shared kappa = 0
P_LEVELS = (-1.0, -0.5, 0.5, 1.0)
N_DRAWS = 24
N_BOOT = 2000
WORKERS = 6
METHODS = {"raw": "Raw hertz bands", "runup": "Minus healthy run-up", "detrend": "Detrend, training rows",
           "detrend_pooled": "Detrend, train + test rows", "domain_z": "Per-domain z-score", "coral": "CORAL"}
DESIGNS = {"R": "prevalence-speed ramp over both domains", "L": "label shift between domains, flat within",
           "W": "ramp within each domain, no domain gap", "P": "flat prevalence level"}
SPLITS = ("slow -> fast", "fast -> slow")
RIG_ORDER = ("Fraunhofer", "MAFAULDA", "Ottawa")
CONDS = [("base", 0.0)] + [(d, lv) for d in ("R", "L", "W") for lv in LEVELS] + [("P", lv) for lv in P_LEVELS]
CURVE_CONDS = {("base", 0.0), ("R", 0.5), ("R", 1.0), ("L", 1.0), ("P", -1.0), ("P", 1.0)}
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ----------------------------------------------------------------------------------------- building blocks

def kcurve(Xr, sr, se, self_idx=None, bw=BW):
    """(e, d) Gaussian-weighted local line in s through reference rows Xr (m, d) at sr (m,), read at se (e,).
    Same estimator as baselines.kernel_curve / fh_study.healthy_curve, vectorised: per evaluation point, with
    dl = sr - s0 and weights W, solve [[S0, S1], [S1, S2]] [a, b] = [T0, T1] (1e-6 on the diagonal), keep a.
    self_idx (e,) int: the reference row that IS each evaluation row (-1 if none), left out of its own curve."""
    dl = sr[None, :] - se[:, None]                                  # (e, m)
    W = np.exp(-0.5 * (dl / bw) ** 2)                               # (e, m)
    if self_idx is not None:
        hit = self_idx >= 0
        W[np.flatnonzero(hit), self_idx[hit]] = 0.0
    s0, s1, s2 = W.sum(1) + 1e-6, (W * dl).sum(1), (W * dl ** 2).sum(1) + 1e-6   # (e,)
    t0, t1 = W @ Xr, (W * dl) @ Xr                                  # (e, d)
    return (s2[:, None] * t0 - s1[:, None] * t1) / (s0 * s2 - s1 ** 2)[:, None]


def nw_share(f, sr, se, self_idx=None, bw=BW):
    """(e,) the smoother's own kernel-weighted share of class 1 among the reference rows, at each se."""
    W = np.exp(-0.5 * ((sr[None, :] - se[:, None]) / bw) ** 2)      # (e, m)
    if self_idx is not None:
        hit = self_idx >= 0
        W[np.flatnonzero(hit), self_idx[hit]] = 0.0
    return (W @ f) / (W.sum(1) + 1e-300)


def separation_axis(R, f):
    """w (d,): diagonal LDA on run-up residuals R (m, d) with labels f (m,), scaled so w . (mean_f - mean_h) = 1."""
    m1, m0 = R[f == 1].mean(0), R[f == 0].mean(0)                   # (d,)
    v = (((R[f == 1] - m1) ** 2).sum(0) + ((R[f == 0] - m0) ** 2).sum(0)) / (len(R) - 2) + 1e-12   # (d,)
    g = (m1 - m0) / v
    return g / (g @ (m1 - m0))


def share(design, level, D, k, K=K_BINS):
    """Target fault share of bin k (0..K-1, slow to fast) in domain D (0 slow, 1 fast)."""
    if design == "base":
        return P_BAR
    if design == "R":
        u = (D * K + k + 0.5) / (2 * K)
        return P_BAR + level * SPAN * (2 * u - 1) / ((2 * K - 1) / (2 * K))
    if design == "L":
        return P_BAR + level * SPAN * (2 * D - 1)
    if design == "W":
        v = (k + 0.5) / K
        return P_BAR + level * SPAN * (2 * v - 1) / ((K - 1) / K)
    if design == "P":
        return P_BAR + level * SPAN
    raise ValueError(design)


# ----------------------------------------------------------------------------------------- fold units

def _domain(U, cand, D):
    """Bins (tertiles of the healthy candidates' speeds), N_bin and per-bin class offsets along w."""
    s, f = U["s"][cand], U["f"][cand]
    edges = np.quantile(s[f == 0], [k / K_BINS for k in range(1, K_BINS)])
    kb = np.searchsorted(edges, s, side="right")                   # (len(cand),) bin 0..K-1
    H = np.array([((kb == k) & (f == 0)).sum() for k in range(K_BINS)])
    F = np.array([((kb == k) & (f == 1)).sum() for k in range(K_BINS)])
    n_bin = int(np.floor(min(H.min() / (1 - P_MIN), F.min() / P_MAX)))
    rw = U["resid"][cand] @ U["w"]                                  # (len(cand),) run-up residual along w
    off = np.array([[rw[(kb == k) & (f == c)].mean() for c in (0, 1)] for k in range(K_BINS)])   # (K, 2)
    # each class's offset curve in this domain from ALL its candidates, along w, read at every candidate row
    dhat = np.stack([kcurve(rw[f == c][:, None], s[f == c], s)[:, 0] for c in (0, 1)], 1)       # (len(cand), 2)
    return {"cand": cand, "D": D, "bin": kb, "H": H.tolist(), "F": F.tolist(), "n_bin": n_bin, "off": off,
            "dhat": dhat}


def _unit(rig, split, fold, base, resid, s, y, models, tr, te):
    f = (y > 0).astype(int)
    U = {"rig": rig, "split": split, "fold": fold, "base": base, "resid": resid, "mu_h": base - resid, "s": s,
         "y": y, "f": f, "models": models}
    U["w"] = separation_axis(resid[tr], f[tr])
    Dtr, Dte = (0, 1) if split == "slow -> fast" else (1, 0)
    U["tr"], U["te"] = _domain(U, tr, Dtr), _domain(U, te, Dte)
    return U


def _units():
    out = []
    R = BL.RIGS["Fraunhofer"]
    for split in SPLITS:
        a, _ = R["splits"][split]
        out.append(_unit("Fraunhofer", split, 0, R["base"], R["resid"], R["s"], FH.TASKS["detect"],
                         R["models"]["detect"], np.flatnonzero(a), np.flatnonzero(R["scored"][split])))
    R = BL.RIGS["MAFAULDA"]
    y, rows = R["tasks"]["imbalance"]
    for split in SPLITS:
        a, _ = R["splits"][split]
        out.append(_unit("MAFAULDA", split, 0, R["base"], R["resid"], R["s"], y, R["models"]["imbalance"],
                         np.flatnonzero(a & rows), np.flatnonzero(R["scored"][split] & rows)))
    base = OS.FAMILIES["hertz bands"].astype(float)
    for split in SPLITS:
        for k, (tr, te, ru) in enumerate(OS.FOLDS["held-out trial, " + split]):
            resid = base - OS.healthy_curve(base, OS.name == ru)
            out.append(_unit("Ottawa", split, k, base, resid, OS.LS, OS.TASKS["detect"], FH.MODELS,
                             np.flatnonzero(tr), np.flatnonzero(te)))
    return out


UNITS = _units()


def subsample(ui, design, level, draw):
    """(train idx, test idx), sorted. Exactly n_bin rows per bin, round(p n_bin) of them faulty."""
    U = UNITS[ui]
    keys = np.random.default_rng([SEED, ui, draw]).random(len(U["s"]))
    picks = []
    for dom in (U["tr"], U["te"]):
        idx = []
        for k in range(K_BINS):
            nf = int(round(share(design, level, dom["D"], k) * dom["n_bin"]))
            for c, n_c in ((1, nf), (0, dom["n_bin"] - nf)):
                pool = dom["cand"][(dom["bin"] == k) & (U["f"][dom["cand"]] == c)]
                assert len(pool) >= n_c, (U["rig"], U["split"], k, c, n_c, len(pool))
                idx.append(pool[np.argsort(keys[pool], kind="stable")[:n_c]])
        picks.append(np.sort(np.concatenate(idx)))
    return picks[0], picks[1]


def blocks(method, U, ia, ib):
    """Training block A (|a|, d), test block B (|b|, d), and the reference vector each row had subtracted from
    its raw features before any scaling, ref (|a| + |b|, d), for the bias diagnostics. Mirrors baselines.design."""
    X, s = U["base"], U["s"]
    if method == "runup":
        Xa, Xb = U["resid"][ia], U["resid"][ib]
        ref = U["mu_h"][np.r_[ia, ib]]
    elif method == "detrend":
        P = np.c_[np.ones(len(s)), s]                               # (n, 2)
        coef = np.linalg.lstsq(P[ia], X[ia], rcond=None)[0]          # (2, d)
        ref = P[np.r_[ia, ib]] @ coef                                # (|a| + |b|, d)
        Xa, Xb = X[ia] - ref[:len(ia)], X[ib] - ref[len(ia):]
    elif method == "detrend_pooled":
        pool = np.r_[ia, ib]
        ref = kcurve(X[pool], s[pool], s[pool], self_idx=np.arange(len(pool)))
        Xa, Xb = X[ia] - ref[:len(ia)], X[ib] - ref[len(ia):]
    else:                                                            # raw, domain_z, coral
        Xa, Xb = X[ia], X[ib]
        if method == "raw":
            ref = np.repeat(X[ia].mean(0)[None], len(ia) + len(ib), 0)
        else:
            ref = np.r_[np.repeat(X[ia].mean(0)[None], len(ia), 0), np.repeat(X[ib].mean(0)[None], len(ib), 0)]
    if method in ("domain_z", "coral"):
        A, B = BL.zself(Xa), BL.zself(Xb)
        if method == "coral":
            A = BL.coral(A, B)
    else:
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-12                       # training rows only
        A, B = (Xa - mu) / sd, (Xb - mu) / sd
    return A, B, ref


def run_unit(ui, ia, ib, curve=False, keep_acc=False):
    """Fit and score the six methods on one fold unit; bias diagnostics along w."""
    U = UNITS[ui]
    f, w, s = U["f"], U["w"], U["s"]
    na, nb = len(ia), len(ib)
    pool = np.r_[ia, ib]
    rw = U["resid"][pool] @ w                                        # (|pool|,) run-up residual along w
    fp, tr_m, te_m = f[pool], np.arange(len(pool)) < na, np.arange(len(pool)) >= na
    out = {"hits": {}, "dbeta": {}, "shift": {}}
    if keep_acc:
        out["acc"] = {}
    for m in METHODS:
        A, B, ref = blocks(m, U, ia, ib)
        P = np.stack([np.asarray(mod(A, U["y"][ia], B)).astype(int) for mod in U["models"].values()])   # (7, nb)
        t = f[ib]
        hit = (P > 0).astype(int) == t                                # (7, nb) binary: any fault label = 1
        out["hits"][m] = [hit[:, t == 0].sum(1).tolist(), int((t == 0).sum()), hit[:, t == 1].sum(1).tolist(),
                          int((t == 1).sum())]
        if keep_acc:
            out["acc"][m] = [round(BL.bal(p, U["y"][ib]), 4) for p in P]
        bw_ = (ref - U["mu_h"][pool]) @ w                             # (|pool|,) b along w
        out["dbeta"][m] = float(bw_[te_m].mean() - bw_[tr_m].mean())
        z = rw - bw_                                                  # each row's position along w after the method
        out["shift"][m] = [float(z[te_m & (fp == c)].mean() - z[tr_m & (fp == c)].mean()) for c in (0, 1)]
    # local prediction of the pooled fit's bias: pi~_c(s) Delta^_c(s), domain by domain
    pi_f = nw_share(fp.astype(float), s[pool], s[pool], self_idx=np.arange(len(pool)))
    dh = np.empty((len(pool), 2))
    for dom, msk, idx in ((U["tr"], tr_m, ia), (U["te"], te_m, ib)):
        pos = np.searchsorted(dom["cand"], idx)
        dh[msk] = dom["dhat"][pos]
    bpred = (1 - pi_f) * dh[:, 0] + pi_f * dh[:, 1]
    out["dbeta_pred_local"] = float(bpred[te_m].mean() - bpred[tr_m].mean())
    out["share"] = [float(f[ia].mean()), float(f[ib].mean())]
    out["corr"] = float(np.corrcoef(fp, s[pool])[0, 1])
    out["n"] = [na, nb, int((f[ia] == 0).sum()), int((f[ib] == 0).sum())]
    if curve:
        _, _, ref = blocks("detrend_pooled", U, ia, ib)
        out["curve"] = {"s": s[pool].round(5).tolist(), "meas": ((ref - U["mu_h"][pool]) @ w).round(4).tolist(),
                        "pred": bpred.round(4).tolist(), "test": te_m.astype(int).tolist()}
    return out


def apriori_dbeta(ui, design, level):
    """delta_beta the pooled fit should show if it tracked each bin's local mean exactly: design shares times the
    full-data class offsets per bin, equal-count bins."""
    U = UNITS[ui]
    b = []
    for dom in (U["tr"], U["te"]):
        b.append(np.mean([(1 - share(design, level, dom["D"], k)) * dom["off"][k, 0]
                          + share(design, level, dom["D"], k) * dom["off"][k, 1] for k in range(K_BINS)]))
    return float(b[1] - b[0])


def job(key):
    ui, ci, draw = key
    t0 = time.time()
    if ci < 0:                                                       # natural data: every candidate row
        U = UNITS[ui]
        res = run_unit(ui, U["tr"]["cand"], U["te"]["cand"], curve=True, keep_acc=True)
    else:
        design, level = CONDS[ci]
        ia, ib = subsample(ui, design, level, draw)
        res = run_unit(ui, ia, ib, curve=(CONDS[ci] in CURVE_CONDS and draw < 8))
    res["sec"] = time.time() - t0
    return key, res


# ----------------------------------------------------------------------------------------- checks

def checks():
    out = {}
    # 1. the vectorised smoother (with leave-one-out) is baselines.kernel_curve, on real rows
    R = BL.RIGS["Fraunhofer"]
    rng = np.random.default_rng(SEED)
    ref = np.zeros(len(R["s"]), bool)
    ref[rng.choice(len(ref), 300, replace=False)] = True
    slow = BL.kernel_curve(R["base"], R["s"], ref, BW, loo=True)     # (n, d)
    idx = np.flatnonzero(ref)
    pos = np.full(len(ref), -1)
    pos[idx] = np.arange(len(idx))
    fast = kcurve(R["base"][ref], R["s"][ref], R["s"], self_idx=pos)
    out["kcurve_vs_baselines"] = float(np.abs(fast - slow).max())
    # 2. toy input with a known answer: 1 feature, healthy curve 2 s, fault offset 1 at every speed, fault share
    #    ramping 0.2 -> 0.8 with s. The pooled fit minus the healthy curve must be the share itself: b(s) = pi(s).
    n = 6000
    s = rng.uniform(0, 0.3, n)
    pi = 0.2 + 2 * s
    f = (rng.random(n) < pi).astype(int)
    x = 2 * s + f + rng.normal(0, 0.05, n)
    b = kcurve(x[:, None], s, s, self_idx=np.arange(n))[:, 0] - 2 * s
    inner = (s > 0.04) & (s < 0.26)
    out["toy_bias_equals_share_maxerr"] = float(np.abs(b[inner] - pi[inner]).max())
    out["toy_bias_equals_share_rmse"] = float(np.sqrt(np.mean((b[inner] - pi[inner]) ** 2)))
    #    and with no ramp (flat 0.5) the same fit leaves a flat bias of 0.5: harmless
    f0 = (rng.random(n) < 0.5).astype(int)
    b0 = kcurve((2 * s + f0 + rng.normal(0, 0.05, n))[:, None], s, s, self_idx=np.arange(n))[:, 0] - 2 * s
    out["toy_flat_share_bias_range"] = [float(b0[inner].min()), float(b0[inner].max())]
    # 3. the separation axis is scaled so healthy-to-fault = 1
    U = UNITS[0]
    tr = U["tr"]["cand"]
    out["w_unit_separation"] = float(U["resid"][tr][U["f"][tr] == 1].mean(0) @ U["w"]
                                     - U["resid"][tr][U["f"][tr] == 0].mean(0) @ U["w"])
    # 4. the midpoint decomposition is exact
    a, a2, bb, bb2 = rng.normal(size=4)
    out["decomposition_exact"] = float(abs((a2 * bb2 - a * bb) - ((a2 - a) * (bb + bb2) / 2 + (a + a2) * (bb2 - bb) / 2)))
    # 5. every subsample has the designed counts and the same size at every level
    sizes = {}
    for ui in range(len(UNITS)):
        for d, lv in CONDS:
            ia, ib = subsample(ui, d, lv, 0)
            sizes.setdefault(ui, set()).add((len(ia), len(ib)))
            assert len(np.intersect1d(ia, ib)) == 0
    out["fixed_size_every_level"] = all(len(v) == 1 for v in sizes.values())
    return out


def js(name):
    return json.loads((HERE.parent / name).read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))


def reproduce(nat):
    """Natural-data cells against the committed tables, model by model."""
    rows = []
    B = js("baselinedata.js")["results"]
    for ui, U in enumerate(UNITS):
        if U["rig"] == "Ottawa":
            continue
        task = "detect" if U["rig"] == "Fraunhofer" else "imbalance"
        for m in METHODS:
            pub = B[U["rig"]][task][U["split"]][m]["acc"]
            mine = nat[ui]["acc"][m]
            rows.append({"rig": U["rig"], "split": U["split"], "method": m, "max_abs_diff": round(float(np.abs(np.array(mine) - pub).max()), 4),
                         "median_mine": round(float(np.median(mine)), 4), "median_published": round(float(np.median(pub)), 4)})
    O = js("ottawadata.js")["results"]["detect"]
    name = {"raw": "hertz bands", "runup": "hertz bands - run-up", "detrend": "hertz bands, detrended"}
    for split in SPLITS:
        uis = [ui for ui, U in enumerate(UNITS) if U["rig"] == "Ottawa" and U["split"] == split]
        for m, rec in name.items():
            mine = []
            for k in range(7):
                hh = sum(nat[ui]["hits"][m][0][k] for ui in uis)
                nh = sum(nat[ui]["hits"][m][1] for ui in uis)
                hf = sum(nat[ui]["hits"][m][2][k] for ui in uis)
                nf = sum(nat[ui]["hits"][m][3] for ui in uis)
                mine.append(0.5 * (hh / nh + hf / nf))
            pub = list(O[rec]["held-out trial, " + split]["acc"].values())
            rows.append({"rig": "Ottawa", "split": split, "method": m, "max_abs_diff": round(float(np.abs(np.array(mine) - pub).max()), 4),
                         "median_mine": round(float(np.median(mine)), 4), "median_published": round(float(np.median(pub)), 4)})
    return rows


# ----------------------------------------------------------------------------------------- aggregation

def pooled_bal(parts, m):
    """Per-model balanced accuracy over the pooled test rows of several fold units -> median of the seven."""
    hh = np.sum([p["hits"][m][0] for p in parts], 0)
    nh = sum(p["hits"][m][1] for p in parts)
    hf = np.sum([p["hits"][m][2] for p in parts], 0)
    nf = sum(p["hits"][m][3] for p in parts)
    return float(np.median(0.5 * (hh / nh + hf / nf)))


def boot_ci(v, rng):
    """95% interval of the mean of v (draws,) by resampling draws."""
    v = np.asarray(v)
    i = rng.integers(0, len(v), (N_BOOT, len(v)))
    return [round(float(x), 4) for x in np.percentile(v[i].mean(1), [2.5, 97.5])]


def summarize(res, nat):
    rng = np.random.default_rng(SEED)
    groups = {(r, sp): [ui for ui, U in enumerate(UNITS) if U["rig"] == r and U["split"] == sp]
              for r in RIG_ORDER for sp in SPLITS}
    cells, per_draw = {}, {}
    for (rig, sp), uis in groups.items():
        for ci, (d, lv) in enumerate(CONDS):
            acc = {m: np.array([pooled_bal([res[(ui, ci, j)] for ui in uis], m) for j in range(N_DRAWS)]) for m in METHODS}
            per_draw[(rig, sp, ci)] = acc
            mean_over = lambda key: float(np.mean([[res[(ui, ci, j)][key] for ui in uis] for j in range(N_DRAWS)]))
            c = {"design": d, "level": lv,
                 "acc": {m: {"mean": round(float(acc[m].mean()), 4), "ci": boot_ci(acc[m], rng),
                             "sd_draws": round(float(acc[m].std(ddof=1)), 4)} for m in METHODS},
                 "vs_runup": {m: {"diff": round(float((acc[m] - acc["runup"]).mean()), 4),
                                  "ci": boot_ci(acc[m] - acc["runup"], rng)} for m in METHODS if m != "runup"},
                 "dbeta": {m: round(float(np.mean([[res[(ui, ci, j)]["dbeta"][m] for ui in uis] for j in range(N_DRAWS)])), 4)
                           for m in METHODS},
                 "shift": {m: [round(float(np.mean([[res[(ui, ci, j)]["shift"][m][c_] for ui in uis] for j in range(N_DRAWS)])), 4)
                               for c_ in (0, 1)] for m in METHODS},
                 "dbeta_pred_local": round(mean_over("dbeta_pred_local"), 4),
                 "dbeta_apriori": round(float(np.mean([apriori_dbeta(ui, d, lv) for ui in uis])), 4),
                 "corr": round(mean_over("corr"), 4),
                 "share_train": round(float(np.mean([[res[(ui, ci, j)]["share"][0] for ui in uis] for j in range(N_DRAWS)])), 4),
                 "share_test": round(float(np.mean([[res[(ui, ci, j)]["share"][1] for ui in uis] for j in range(N_DRAWS)])), 4),
                 "n": [int(sum(res[(ui, ci, 0)]["n"][k] for ui in uis)) for k in range(4)]}
            cells.setdefault(rig, {}).setdefault(sp, {})[f"{d}{lv:+.2f}"] = c
    # both directions together, per draw (the figure's lines)
    both = {}
    for rig in RIG_ORDER:
        for ci, (d, lv) in enumerate(CONDS):
            v = {m: 0.5 * (per_draw[(rig, SPLITS[0], ci)][m] + per_draw[(rig, SPLITS[1], ci)][m]) for m in METHODS}
            both.setdefault(rig, {})[f"{d}{lv:+.2f}"] = {
                "acc": {m: {"mean": round(float(v[m].mean()), 4), "ci": boot_ci(v[m], rng)} for m in METHODS},
                "vs_runup": {m: {"diff": round(float((v[m] - v["runup"]).mean()), 4), "ci": boot_ci(v[m] - v["runup"], rng)}
                             for m in METHODS if m != "runup"}}
    # pre-registered trend tests: per-draw least-squares slope of (method - run-up) against kappa, per design
    trends = {}
    for rig in RIG_ORDER:
        for sp in (*SPLITS, "both"):
            for d in ("R", "L", "W", "P"):
                lvls = [0.0] + list(P_LEVELS if d == "P" else LEVELS)
                cis = [CONDS.index(("base", 0.0))] + [CONDS.index((d, lv)) for lv in lvls[1:]]
                order = np.argsort(lvls)
                xs = np.array(lvls)[order]
                for m in METHODS:
                    def gap(ci):
                        if sp == "both":
                            return 0.5 * sum(per_draw[(rig, s_, ci)][m] - (0 if m == "runup" else per_draw[(rig, s_, ci)]["runup"]) for s_ in SPLITS)
                        return per_draw[(rig, sp, ci)][m] - (0 if m == "runup" else per_draw[(rig, sp, ci)]["runup"])
                    Y = np.stack([gap(cis[o]) for o in order], 1)       # (draws, levels)
                    xc = xs - xs.mean()
                    slope = (Y - Y.mean(1, keepdims=True)) @ xc / (xc @ xc)   # (draws,) per-draw slope
                    trends.setdefault(rig, {}).setdefault(sp, {}).setdefault(d, {})[m] = {
                        "slope": round(float(slope.mean()), 4), "ci": boot_ci(slope, rng),
                        "what": "accuracy per unit kappa" if m == "runup" else "paired gap to run-up per unit kappa"}
    # does the pooled detrend's loss track |delta_beta|? one point per (split, condition), per rig and overall
    track = {}
    pts = []
    for rig in RIG_ORDER:
        xs, ys, xa, xl = [], [], [], []
        for sp in SPLITS:
            for d, lv in CONDS:
                c = cells[rig][sp][f"{d}{lv:+.2f}"]
                xs.append(abs(c["dbeta"]["detrend_pooled"]))
                ys.append(c["vs_runup"]["detrend_pooled"]["diff"])
                xa.append(c["dbeta_apriori"])
                xl.append(c["dbeta"]["detrend_pooled"])
                pts.append({"rig": rig, "split": sp, "design": d, "level": lv, "dbeta": c["dbeta"]["detrend_pooled"],
                            "dbeta_apriori": c["dbeta_apriori"], "dbeta_pred_local": c["dbeta_pred_local"],
                            "gap": c["vs_runup"]["detrend_pooled"]["diff"],
                            "gap_domain_z": c["vs_runup"]["domain_z"]["diff"], "dbeta_domain_z": c["dbeta"]["domain_z"],
                            "gap_coral": c["vs_runup"]["coral"]["diff"]})
        xs, ys, xa, xl = map(np.array, (xs, ys, xa, xl))
        rk = lambda v: np.argsort(np.argsort(v)).astype(float)
        fit = np.polyfit(xa, xl, 1)
        track[rig] = {"spearman_gap_vs_abs_dbeta": round(float(np.corrcoef(rk(xs), rk(ys))[0, 1]), 3),
                      "pearson_gap_vs_abs_dbeta": round(float(np.corrcoef(xs, ys)[0, 1]), 3),
                      "ols_gap_on_abs_dbeta": [round(float(v), 4) for v in np.polyfit(xs, ys, 1)],
                      "measured_vs_apriori_r2": round(float(np.corrcoef(xa, xl)[0, 1] ** 2), 3),
                      "measured_vs_apriori_fit": [round(float(v), 4) for v in fit]}
    return cells, both, trends, track, pts


def natural_summary(nat):
    """Per rig and split, on every candidate row: natural correlation, share gap, class drifts along w, the
    decomposition of the pooled fit's delta_beta, class slopes, and the six methods' accuracies."""
    out = {}
    for rig in RIG_ORDER:
        for sp in SPLITS:
            uis = [ui for ui, U in enumerate(UNITS) if U["rig"] == rig and U["split"] == sp]
            per = []
            for ui in uis:
                U = UNITS[ui]
                ia, ib = U["tr"]["cand"], U["te"]["cand"]
                f, w, s = U["f"], U["w"], U["s"]
                ra, rb = U["resid"][ia] @ w, U["resid"][ib] @ w
                Dh = [ra[f[ia] == 0].mean(), rb[f[ib] == 0].mean()]          # healthy offset, train / test
                Df = [ra[f[ia] == 1].mean(), rb[f[ib] == 1].mean()]          # fault offset
                pi = [f[ia].mean(), f[ib].mean()]
                d_h, d_f = Dh[1] - Dh[0], Df[1] - Df[0]
                S = 0.5 * ((Df[0] - Dh[0]) + (Df[1] - Dh[1]))
                prev = (pi[1] - pi[0]) * S
                pib = 0.5 * (pi[0] + pi[1])
                drift = (1 - pib) * d_h + pib * d_f
                pool = np.r_[ia, ib]
                rp, sp_, fp = U["resid"][pool] @ w, s[pool], f[pool]
                slope = [float(np.polyfit(sp_[fp == c], rp[fp == c], 1)[0]) for c in (0, 1)]    # per decade, along w
                per.append({"corr": float(np.corrcoef(fp, sp_)[0, 1]), "share_train": float(pi[0]), "share_test": float(pi[1]),
                            "share_gap": float(pi[1] - pi[0]), "S": float(S), "d_h": float(d_h), "d_f": float(d_f),
                            "H": float(d_f - d_h), "prev_term": float(prev), "drift_term": float(drift),
                            "dbeta_decomposed": float(prev + drift), "dbeta_measured_pooled": nat[ui]["dbeta"]["detrend_pooled"],
                            "dbeta_measured_domain_z": nat[ui]["dbeta"]["domain_z"],
                            "slope_h": slope[0], "slope_f": slope[1], "slope_gap": slope[1] - slope[0],
                            "log_speed_gap": float(s[ib].mean() - s[ia].mean()),
                            "shift_runup": nat[ui]["shift"]["runup"], "shift_pooled": nat[ui]["shift"]["detrend_pooled"],
                            "shift_domain_z": nat[ui]["shift"]["domain_z"]})
            avg = {k: (round(float(np.mean([p[k] for p in per])), 4) if not isinstance(per[0][k], list)
                       else [round(float(np.mean([p[k][i] for p in per])), 4) for i in range(2)]) for k in per[0]}
            avg["acc"] = {m: round(pooled_bal([nat[ui] for ui in uis], m), 4) for m in METHODS}
            avg["n"] = [int(sum(len(UNITS[ui]["tr"]["cand"]) for ui in uis)), int(sum(len(UNITS[ui]["te"]["cand"]) for ui in uis))]
            out.setdefault(rig, {})[sp] = avg
    return out


def grid_curve(parts, lo, hi, n_grid=30):
    """Average the pooled fit's bias along w (measured and locally predicted) over draws and folds, on a grid of
    n_grid equal bins in log10 speed. Empty bins are None."""
    s = np.concatenate([p["s"] for p in parts])
    meas, pred = np.concatenate([p["meas"] for p in parts]), np.concatenate([p["pred"] for p in parts])
    test = np.concatenate([p["test"] for p in parts])
    e = np.linspace(lo, hi + 1e-9, n_grid + 1)
    k = np.clip(np.searchsorted(e, s, side="right") - 1, 0, n_grid - 1)
    g = lambda v, j: round(float(v[k == j].mean()), 4) if (k == j).any() else None
    return {"s": [round(float(v), 5) for v in 0.5 * (e[1:] + e[:-1])], "meas": [g(meas, j) for j in range(n_grid)],
            "pred": [g(pred, j) for j in range(n_grid)], "test_share": [g(test, j) for j in range(n_grid)],
            "count": [int((k == j).sum()) for j in range(n_grid)]}


# ----------------------------------------------------------------------------------------- main

def main(pilot=False):
    t0 = time.time()
    ck = checks()
    print(f"{time.time() - t0:5.0f}s  checks {json.dumps(ck)}", flush=True)
    design_rows = {}
    for ui, U in enumerate(UNITS):
        design_rows[f"{U['rig']} | {U['split']} | fold {U['fold']}"] = {
            side: {"n_bin": U[side]["n_bin"], "healthy_per_bin": U[side]["H"], "fault_per_bin": U[side]["F"],
                   "n_rows": U[side]["n_bin"] * K_BINS} for side in ("tr", "te")}
        print(f"  {U['rig']:10} {U['split']:12} fold {U['fold']}: train {U['tr']['n_bin']}x3 of {len(U['tr']['cand'])} "
              f"(healthy/bin {U['tr']['H']}), test {U['te']['n_bin']}x3 of {len(U['te']['cand'])} (healthy/bin {U['te']['H']})")
    n_draws = 2 if pilot else N_DRAWS
    keys = [(ui, -1, -1) for ui in range(len(UNITS))] + \
           [(ui, ci, j) for j in range(n_draws) for ci in range(len(CONDS)) for ui in range(len(UNITS))]
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"                                           # as baselines.py: the MLP matches it exactly at 2
    res, secs = {}, []
    with Pool(WORKERS) as pool:
        for i, (key, r) in enumerate(pool.imap_unordered(job, keys, chunksize=2), 1):
            res[key] = r
            secs.append(r["sec"])
            if i % 200 == 0 or i == len(keys):
                print(f"{time.time() - t0:5.0f}s  {i}/{len(keys)} jobs, mean {np.mean(secs):.1f}s per job", flush=True)
    nat = {ui: res[(ui, -1, -1)] for ui in range(len(UNITS))}
    rep = reproduce(nat)
    print(f"{time.time() - t0:5.0f}s  reproduction, max |mine - published| per cell: "
          + ", ".join(f"{r['rig'][:2]} {r['split'][:4]} {r['method']} {r['max_abs_diff']:.4f}" for r in rep), flush=True)
    if pilot:
        print(f"pilot done in {time.time() - t0:.0f}s; mean job {np.mean(secs):.2f}s; "
              f"full run ~{np.mean(secs) * len(UNITS) * len(CONDS) * N_DRAWS / WORKERS / 60:.0f} min on {WORKERS} workers")
        return
    cells, both, trends, track, pts = summarize(res, nat)
    natural = natural_summary(nat)
    curves = {}
    for rig in RIG_ORDER:
        for sp in SPLITS:
            uis = [ui for ui, U in enumerate(UNITS) if U["rig"] == rig and U["split"] == sp]
            lo = min(UNITS[ui]["s"][np.r_[UNITS[ui]["tr"]["cand"], UNITS[ui]["te"]["cand"]]].min() for ui in uis)
            hi = max(UNITS[ui]["s"][np.r_[UNITS[ui]["tr"]["cand"], UNITS[ui]["te"]["cand"]]].max() for ui in uis)
            for ci, c in enumerate(CONDS):
                if c in CURVE_CONDS:
                    curves.setdefault(rig, {}).setdefault(sp, {})[f"{c[0]}{c[1]:+.2f}"] = grid_curve(
                        [res[(ui, ci, j)]["curve"] for j in range(8) for ui in uis], lo, hi)
            curves[rig][sp]["natural"] = grid_curve([nat[ui]["curve"] for ui in uis], lo, hi)
    out = {"methods": METHODS, "designs": DESIGNS, "conds": [[d, lv] for d, lv in CONDS], "levels": [0.0, *LEVELS],
           "p_levels": [0.0, *P_LEVELS], "k_bins": K_BINS, "p_bar": P_BAR, "span": SPAN, "n_draws": N_DRAWS,
           "n_boot": N_BOOT, "seed": SEED, "bw": BW, "rigs": list(RIG_ORDER), "splits": list(SPLITS),
           "models": list(FH.MODELS), "design_rows": design_rows, "checks": ck, "reproduce": rep,
           "cells": cells, "both": both, "trends": trends, "track": track, "points": pts, "natural": natural,
           "curves": curves, "seconds": round(time.time() - t0)}
    (HERE.parent / "prevalencedata.js").write_text("window.PREV = " + json.dumps(out) + ";\n", encoding="utf-8")

    print("\nnatural data (every candidate row):")
    for rig in RIG_ORDER:
        for sp in SPLITS:
            a = natural[rig][sp]
            print(f"  {rig:10} {sp:12} corr {a['corr']:+.3f}  shares {a['share_train']:.2f}/{a['share_test']:.2f}  "
                  f"d_h {a['d_h']:+.3f} d_f {a['d_f']:+.3f} H {a['H']:+.3f}  prev {a['prev_term']:+.3f} drift {a['drift_term']:+.3f}"
                  f" = {a['dbeta_decomposed']:+.3f} (measured {a['dbeta_measured_pooled']:+.3f})  "
                  + " ".join(f"{m} {a['acc'][m]:.2f}" for m in METHODS))
    for rig in RIG_ORDER:
        print(f"\n== {rig}: mean over draws of the median of 7 (both directions), by design and strength")
        for d in ("R", "L", "W", "P"):
            lv = [0.0] + list(P_LEVELS if d == "P" else LEVELS)
            lv = sorted(lv)
            for m in METHODS:
                print(f"  {d} {METHODS[m]:28}" + "".join(
                    f"  {both[rig][('base' if v == 0 else d) + f'{v:+.2f}']['acc'][m]['mean']:.3f}" for v in lv)
                      + f"   trend vs run-up {trends[rig]['both'][d][m]['slope']:+.3f} {trends[rig]['both'][d][m]['ci']}")
        print("  track:", json.dumps(track[rig]))
    print(f"\nwrote prevalencedata.js in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(pilot="--pilot" in sys.argv)
