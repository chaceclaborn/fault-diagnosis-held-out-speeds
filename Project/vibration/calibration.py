"""Both rigs: a Gaussian-process healthy reference, and thresholds that keep their false-alarm rate.

Run:  .venv/Scripts/python.exe Project/vibration/calibration.py
Reads Project/data/fh_features.npz (through fh_study) and Project/data/features_all.npz (through attempts).
Writes Project/calibdata.js (window.CALIB). About 3 minutes on 4 worker processes, one BLAS thread each.
GP code and its checks: Assignments/_shared/gp.py, test_gp.py (gradient check, LOO, sklearn oracle). This script
repeats the gradient check on real run-up features, records the projected gradient at every fit (KKT residual),
and compares three fitted log marginal likelihoods with sklearn's own optimizer (reference oracle only).

Q1  Uncertainty-aware reference
  Each feature's healthy curve against log10 speed is a from-scratch Gaussian process instead of the kernel
  line (Gaussian-weighted local line, 0.04 decades). Kernel: constant + straight line + squared exponential,
  plus noise. Five hyper-parameters per feature, set by maximizing the marginal likelihood on the healthy
  run-up rows only; the gradient is checked against finite differences here and in test_gp.py. Run-up rows
  get their exact leave-one-out prediction, so no row is judged against a curve fit through itself.
  Three versions of every recipe, all scored on the same rows with the same seven models:
    kernel line   x - curve(s)                          (fh_study / attempts, unchanged)
    GP mean       x - mu(s)
    GP z          (x - mu(s)) / sigma(s), sigma = predictive sd of a new healthy observation
  Second rig: detect and five-way, development -> evaluation, dev slow -> eval fast, dev fast -> eval slow.
  MAFAULDA: six-way and imbalance, slow -> fast and fast -> slow, attempts.py's run-up (every other healthy
  run by speed, never scored). Median of the seven models, with the lowest and highest model.

Q2  Thresholds for the no-fault-data detector (second rig, fh_followups.detector)
  Two detectors. Score = mean over the 60 hertz bands of z^2.
    K (current)   z = (x - kernel curve - m) / sd, m and sd from the healthy development pass 2
    G (GP)        z = (x - mu(s)) / sigma(s), nothing from pass 2
  Thresholds, all at a nominal 5% false-alarm rate, all scored on the 84 healthy evaluation steps:
    (a) split         95th percentile of pass-2 scores (fh_followups); also the split-conformal rank
                      ceil((n+1)(0.95)) and a disjoint version (scaling from one half of pass 2,
                      threshold from the other half, by alternate speed)
    (b) Mondrian      split conformal inside 5 equal-count speed bins of pass 2 (3 and 8 as a check)
    (c) GP sigma      no calibration data. If the GP is right, z ~ N(0, R) with unit variances, so the
                      score's null is a weighted sum of chi-square(1)s. R = identity (c1), or the
                      correlation of the run-up's leave-one-out z (c2). 95th percentile by Monte Carlo.
    (d) few-shot      k = 1, 2, 3, 5, 10 healthy evaluation steps drawn at random (2,000 draws per k),
                      never scored; the other 84 - k are. Three ways to use them:
                        re-center   z' = (z - mean of the k steps' z) / sqrt(1 + 1/k); the sqrt(1 + 1/k)
                                    is the prediction-interval inflation for a k-sample mean
                        + re-scale  also divide by one pooled sd of the k steps around that mean (k >= 2)
                        threshold   keep z; multiply the threshold by (mean score of the k steps) /
                                    (mean score of the calibration set)
                      K re-uses its (a) threshold, G its (c2) threshold. Plain conformal on the k new steps
                      alone is impossible below k = 19 (the rank exceeds n), so it is not run.
                      Check: draw from evaluation pass 1 only and score evaluation pass 2 only.
  Reported: false alarms (Wilson 95% interval for the fixed thresholds; 5th-95th percentile over draws for
  few-shot), the share of each unbalanced configuration flagged, AUROC. Exchangeability check: AUROC of
  the healthy evaluation scores against the pass-2 calibration scores (0.5 = indistinguishable) with a
  permutation p-value, and false alarms by speed bin.
  Post-hoc ablation (added after the results above, to explain them, never used to pick a headline):
  curve (kernel line or GP mean) x centre (pass-2 mean or none) x scale (pass-2 sd, the run-up's own
  leave-one-out scatter, GP sigma), all with threshold (a). It shows the centring on pass 2 is what breaks K.

Q3  The same on MAFAULDA (attempts.py's healthy-only detector, hertz bands). The 25 run-up runs' own
  leave-one-out scores are the calibration set (there is no second healthy pass); the 24 other healthy runs
  are the healthy test rows. Mondrian is reported as not possible: 25 runs cannot fill even two bins of 19.
  Few-shot draws come from the 24 healthy test runs, which share the run-up's session.

Extrapolation (both rigs): run-up and calibration from speeds at or below the median only, tested above it.
  This is where a GP's sigma should grow and a fixed threshold should fail; within the run-up's speed range
  the two references can only differ in their mean.

Nothing is tuned on a test split. Bin counts, k values, draw counts, GP starts and bounds were fixed before
any evaluation row was scored; the bin-count check is reported, never selected.
"""

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"     # one BLAS thread per process: with other jobs on the PC, 32 threads made a 161x161 solve take 7 s
import numpy as np           # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
import gp                                                        # noqa: E402
import test_gp                                                   # noqa: E402
import fh_study as S                                             # noqa: E402
import fh_followups as F                                         # noqa: E402
import attempts as A                                             # noqa: E402

SEED = 6630
ALPHA = 0.05
KS = (1, 2, 3, 5, 10)
N_DRAWS = 2000
N_BINS = 5
N_MC = 100_000
WORKERS = 4                                                      # two other experiments share this PC
EVAL_SPLITS = S.EVAL_SPLITS
H2 = F.H2                                                        # healthy development pass 2 (161 steps)
EVH = np.flatnonzero(S.ev & (S.cls == 0))                        # 84 healthy evaluation steps
FH_UNB = {c: np.flatnonzero(S.ev & (S.cls == c)) for c in range(1, 5)}
MF_H = np.flatnonzero(A.USE & (A.y == 0))                        # 24 scored healthy MAFAULDA runs
MF_F = {c: np.flatnonzero(A.USE & (A.y == c)) for c in range(1, A.K)}
MATS = {}


# ------------------------------------------------------------------ GP reference
def _fit_col(args):
    s, y = args
    return gp.fit(s, y)


def gp_reference(X, ref, ls, pool):
    """GP healthy curve of every feature. Returns mu (n, d), sd (n, d) of a new healthy observation at each
    row's speed, theta (d, 5), log marginal likelihood (d,). Rows in ref get their leave-one-out values."""
    s0 = ls[ref].mean()
    s = ls[ref] - s0                                             # (m,) centered log10 speed
    ym, ys = X[ref].mean(0), X[ref].std(0) + 1e-12               # (d,)
    Y = (X[ref] - ym) / ys                                       # (m, d) standardized on run-up rows only
    fits = pool.map(_fit_col, [(s, Y[:, j]) for j in range(X.shape[1])])
    mu, sd = np.empty(X.shape), np.empty(X.shape)
    ri = np.flatnonzero(ref)
    for j, (th, _) in enumerate(fits):
        m_, v_ = gp.predict(th, s, Y[:, j], ls - s0)             # (n,), (n,)
        lm, lv = gp.loo(th, s, Y[:, j])                          # (m,), (m,)
        m_[ri], v_[ri] = lm, lv
        mu[:, j] = ym[j] + ys[j] * m_
        sd[:, j] = ys[j] * np.sqrt(v_)
    theta = np.array([f[0] for f in fits])
    return mu, sd, theta, np.array([f[1] for f in fits]), (s0, s, ym, ys, Y)


def sk_oracle(s, Y, theta, cols=(0, 11, 41)):
    """sklearn used ONLY as a reference oracle: its own optimizer (5 restarts) on the same kernel and bounds as
    close as its parametrization allows, on real run-up features. Mine should be no worse."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel as Ck, DotProduct, RBF, WhiteKernel
    out = {}
    for j in cols:
        k = (Ck(1.0, (1e-6, 1e6)) * DotProduct(1.0, (1e-5, 1e5)) + Ck(0.25, (1e-6, 1e4)) * RBF(0.1, (0.01, 3.0))
             + WhiteKernel(0.09, (1e-6, 100.0)))
        ref = GaussianProcessRegressor(k, alpha=gp.JIT, n_restarts_optimizer=5, random_state=0).fit(s[:, None], Y[:, j])
        out[f"hertz band {j}"] = {"mine": round(gp.log_ml(theta[j], s, Y[:, j])[0], 3),
                                  "sklearn": round(float(ref.log_marginal_likelihood_value_), 3)}
    return out


def theta_summary(theta, ll):
    e = np.exp(theta)
    names = ["sc", "sl", "sf", "ell_decades", "sn_standardized"]
    out = {nm: [round(float(v), 4) for v in np.percentile(e[:, i], [0, 25, 50, 75, 100])] for i, nm in enumerate(names)}
    out["at_bound"] = {nm: int(((theta[:, i] <= gp.LO[i] + 1e-6) | (theta[:, i] >= gp.HI[i] - 1e-6)).sum())
                       for i, nm in enumerate(names)}
    out["log_ml_median"] = round(float(np.median(ll)), 2)
    return out


# ------------------------------------------------------------------ Q1 classification jobs
def _init(mats):
    MATS.update(mats)


def _fh_job(args):
    task, recipe, split = args
    a, b = S.SPLITS[split]
    return args, S.score(MATS[recipe], S.TASKS[task], a, b, task)


def _mf_job(args):
    task, recipe, variant, split, model = args
    X = MATS[recipe + " | " + variant]
    a, b = A.SPLITS[split]
    rows = np.ones(A.n, bool) if task == "six-way" else A.y <= 1
    a_, b_ = a & A.USE & rows, b & A.USE & rows
    p = A.predict(model, X, A.y, a_, b_, task != "six-way")
    return args, A.bal(p, A.y[b_])


def summarize(accs):
    v = list(accs.values())
    return {"acc": {m: round(float(x), 4) for m, x in accs.items()}, "median": round(float(np.median(v)), 4),
            "min": round(float(min(v)), 4), "max": round(float(max(v)), 4)}


# ------------------------------------------------------------------ thresholds
def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 4), round(float(c + h), 4)]


def conformal_q(cal, alpha=ALPHA):
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest calibration score; inf if n is too small."""
    c = np.sort(np.asarray(cal))
    r = int(np.ceil((len(c) + 1) * (1 - alpha)))
    return np.inf if r > len(c) else float(c[r - 1])


def mondrian(sc, cal, cal_ls, test_ls, n_bins):
    """Per-row thresholds: split conformal inside equal-count speed bins of the calibration rows."""
    edges = np.percentile(cal_ls, np.linspace(0, 100, n_bins + 1)[1:-1])   # (n_bins - 1,) interior edges
    bc, bt = np.digitize(cal_ls, edges), np.digitize(test_ls, edges)
    thr = np.array([conformal_q(sc[cal][bc == b]) for b in range(n_bins)])  # (n_bins,)
    return thr[bt], thr, edges


def null_threshold(Zref, corr, rng, alpha=ALPHA):
    """95th percentile of mean(z^2) when z ~ N(0, R): R = corr(Zref) (unit diagonal) or the identity.
    z'z = sum_i w_i u_i^2 with w the eigenvalues of R and u ~ N(0, I)."""
    d = Zref.shape[1]
    w = np.clip(np.linalg.eigvalsh(np.corrcoef(Zref.T)), 0, None) if corr else np.ones(d)   # (d,)
    draws = np.concatenate([(rng.standard_normal((N_MC // 10, d)) ** 2) @ w / d for _ in range(10)])
    return float(np.percentile(draws, 100 * (1 - alpha))), round(float(w.sum() ** 2 / (w ** 2).sum()), 1)


def rate(sc, thr, rows):
    t = thr if np.ndim(thr) == 0 else thr[rows]
    return float((sc[rows] > t).mean())


def apply(sc, thr, h_rows, unb, tag=None):
    """False alarms on h_rows (with Wilson interval) and the share of each unbalanced group flagged."""
    t = thr if np.ndim(thr) == 0 else None
    fa_hits = int((sc[h_rows] > (t if t is not None else thr[h_rows])).sum())
    out = {"threshold": None if t is None else (None if not np.isfinite(t) else round(float(t), 4)),
           "false_alarm": round(fa_hits / len(h_rows), 4), "fa_ci": wilson(fa_hits, len(h_rows)), "n_healthy": len(h_rows),
           "flagged": {str(c): round(rate(sc, thr, r), 4) for c, r in unb.items()}}
    if tag:
        out["note"] = tag
    return out


def aucs(sc, h_rows, unb):
    return {**{str(c): round(F.auc(sc[h_rows], sc[r]), 4) for c, r in unb.items()},
            "all": round(F.auc(sc[h_rows], sc[np.concatenate(list(unb.values()))]), 4)}


def few_shot(Z, pool_h, unb, thr0, base_mean, rng, scored_h=None):
    """Recalibrate on k healthy steps from the new session, k in KS, N_DRAWS random draws per k.
    Z: (n, d) standardized residuals. pool_h: healthy rows the k steps are drawn from (never scored).
    scored_h: healthy rows scored (default: pool_h minus the draw). Returns per-k summaries per variant."""
    d = Z.shape[1]
    allu = np.concatenate(list(unb.values()))
    raw = (Z ** 2).mean(1)                                       # (n,) the unadjusted score
    out = {}
    for k in KS:
        rec = {v: {"fa": [], "flag": {c: [] for c in unb}} for v in ("re-center", "re-center + re-scale", "threshold")}
        auc_c = []
        for _ in range(N_DRAWS):
            Dk = rng.choice(pool_h, k, replace=False)
            hs = np.setdiff1d(pool_h, Dk) if scored_h is None else scored_h
            c = Z[Dk].mean(0)                                    # (d,) new-session offset
            infl = 1 + 1 / k
            sc_c = ((Z - c) ** 2).mean(1) / infl                 # (n,)
            scores = {"re-center": (sc_c, thr0), "threshold": (raw, thr0 * raw[Dk].mean() / base_mean)}
            if k >= 2:
                s2 = ((Z[Dk] - c) ** 2).sum() / (d * (k - 1))   # pooled variance ratio of the new session
                scores["re-center + re-scale"] = (sc_c / s2, thr0)
            for v, (sc, thr) in scores.items():
                rec[v]["fa"].append((sc[hs] > thr).mean())
                for cfg, r in unb.items():
                    rec[v]["flag"][cfg].append((sc[r] > thr).mean())
            auc_c.append(F.auc(sc_c[hs], sc_c[allu]))
        out[str(k)] = {v: {"fa_mean": round(float(np.mean(r["fa"])), 4),
                           "fa_p5_p95": [round(float(q), 4) for q in np.percentile(r["fa"], [5, 95])],
                           "p_fa_over_10pct": round(float(np.mean(np.array(r["fa"]) > 0.10)), 4),
                           "flagged": {str(c): round(float(np.mean(x)), 4) for c, x in r["flag"].items()}}
                       for v, r in rec.items() if r["fa"]}
        out[str(k)]["auroc_after_re-center"] = round(float(np.mean(auc_c)), 4)
    return out


def exchangeability(sc, cal, test, rng, n_perm=10000):
    """AUROC of test healthy scores against calibration scores (0.5 = indistinguishable) and a two-sided
    permutation p-value for it. Serial correlation between neighbouring speed steps makes p optimistic."""
    a = F.auc(sc[cal], sc[test])
    pooled = np.r_[sc[cal], sc[test]]
    nc = len(cal)
    null = []
    for _ in range(n_perm):
        p = rng.permutation(pooled)
        null.append(F.auc(p[:nc], p[nc:]))
    return {"auroc_test_vs_cal": round(a, 4),
            "perm_p": round(float((np.abs(np.array(null) - 0.5) >= abs(a - 0.5)).mean()), 4),
            "median_cal": round(float(np.median(sc[cal])), 4), "median_test": round(float(np.median(sc[test])), 4)}


# ------------------------------------------------------------------ Fraunhofer detector and thresholds
def fh_thresholds(H, mu, sd, rng):
    R = H - S.healthy_curve(H, S.REF)                            # (n, d) residual from the kernel line
    Zk = (R - R[H2].mean(0)) / (R[H2].std(0) + 1e-12)            # (n, d) K's z: fh_followups.zscore_against, unsquared
    Zg = (H - mu) / sd                                           # (n, d) G's z
    scK, scG = (Zk ** 2).mean(1), (Zg ** 2).mean(1)              # (n,)
    ref_fh = F.detector()["minus run-up"]                        # fh_followups, to confirm K is unchanged
    out = {"detectors": {}, "check_fh_followups": ref_fh}
    h2i = np.flatnonzero(H2)
    # Zg on run-up rows is leave-one-out, so it is the GP's own view of how healthy steps scatter
    gref = Zg[S.REF]
    thr_c1, _ = null_threshold(gref, False, rng)
    thr_c2, eff = null_threshold(gref, True, rng)
    for name, sc in (("K", scK), ("G", scG)):
        t = {}
        thr_a = float(np.percentile(sc[H2], 95))
        t["(a) split, 95th percentile of pass 2"] = apply(sc, thr_a, EVH, FH_UNB)
        t["(a) split conformal rank"] = apply(sc, conformal_q(sc[H2]), EVH, FH_UNB)
        if name == "K":                                          # scaling and threshold from disjoint halves of pass 2
            o = h2i[np.argsort(S.rpm[h2i])]
            fa, fl = [], {c: [] for c in FH_UNB}
            for fit_h, cal_h in ((o[::2], o[1::2]), (o[1::2], o[::2])):
                m = np.zeros(S.n, bool)
                m[fit_h] = True
                sch = ((R - R[m].mean(0)) / (R[m].std(0) + 1e-12)) ** 2
                sch = sch.mean(1)
                th = conformal_q(sch[cal_h])
                fa.append((sch[EVH] > th).mean())
                for c, r in FH_UNB.items():
                    fl[c].append((sch[r] > th).mean())
            t["(a) split, disjoint halves of pass 2"] = {"false_alarm": round(float(np.mean(fa)), 4),
                                                         "flagged": {str(c): round(float(np.mean(v)), 4) for c, v in fl.items()},
                                                         "note": "mean of the two halves"}
        for nb in (N_BINS, 3, 8):
            thr_b, tb, edges = mondrian(sc, H2, S.LS[H2], S.LS, nb)
            key = f"(b) Mondrian, {nb} speed bins" + ("" if nb == N_BINS else " (check)")
            t[key] = apply(sc, thr_b, EVH, FH_UNB)
            t[key]["bin_thresholds"] = [round(float(v), 4) for v in tb]
            t[key]["bin_edges_rpm"] = [round(float(10 ** e)) for e in edges]
        if name == "G":
            t["(c1) GP sigma, independent features"] = apply(sc, thr_c1, EVH, FH_UNB)
            t["(c2) GP sigma, run-up correlation"] = apply(sc, thr_c2, EVH, FH_UNB)
            t["(c2) GP sigma, run-up correlation"]["effective_dof"] = eff
            t["(c1) on pass 2 (same session)"] = {"false_alarm": round(rate(sc, thr_c1, h2i), 4)}
            t["(c2) on pass 2 (same session)"] = {"false_alarm": round(rate(sc, thr_c2, h2i), 4)}
        # false alarms by speed bin, threshold (a): where do they land?
        edges = np.percentile(S.LS[EVH], [25, 50, 75])
        bt = np.digitize(S.LS[EVH], edges)
        by = {f"{round(10 ** lo)}-{round(10 ** hi)}": round(float((sc[EVH][bt == b] > thr_a).mean()), 4)
              for b, (lo, hi) in enumerate(zip(np.r_[S.LS[EVH].min(), edges], np.r_[edges, S.LS[EVH].max()]))}
        passes = {f"pass {p}": round(float((sc[EVH][S.D['pass'][EVH] == p] > thr_a).mean()), 4) for p in (1, 2)}
        Z = Zk if name == "K" else Zg
        thr0, base = (thr_a, float(sc[H2].mean())) if name == "K" else (thr_c2, 1.0)
        out["detectors"][name] = {
            "auroc": aucs(sc, EVH, FH_UNB), "thresholds": t, "fa_by_speed_quartile": by, "fa_by_pass": passes,
            "exchangeability": exchangeability(sc, h2i, EVH, rng),
            "few_shot": few_shot(Z, EVH, FH_UNB, thr0, base, rng),
            "few_shot_pass1_to_pass2": few_shot(Z, EVH[S.D["pass"][EVH] == 1], FH_UNB, thr0, base, rng,
                                                scored_h=EVH[S.D["pass"][EVH] == 2]),
            "few_shot_base": {"threshold": round(thr0, 4), "calibration_mean": round(base, 4),
                              "source": "(a) split" if name == "K" else "(c2) GP sigma"}}
    out["gp_null"] = {"c1": round(thr_c1, 4), "c2": round(thr_c2, 4), "effective_dof": eff}
    return out


def kernel_loo_ref(X, ref, bw=S.BW):
    """fh_study.healthy_curve, except each run-up row's curve leaves that row out (as attempts.healthy_curve)."""
    out = S.healthy_curve(X, ref, bw).copy()                     # (n, d)
    Xr, sr, ir = X[ref], S.LS[ref], np.flatnonzero(ref)
    for k, i in enumerate(ir):
        w = np.exp(-0.5 * ((sr - S.LS[i]) / bw) ** 2)
        w[k] = 0.0
        P = np.c_[np.ones(len(sr)), sr - S.LS[i]]                # (m, 2)
        PW = P.T * w
        out[i] = np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ Xr)[0]
    return out


def fh_ablation(H, mu, sd):
    """Added after the main results, to explain them: which part of G makes its split threshold hold where K's
    does not. Curve (kernel line or GP mean) x centre (pass-2 mean or none) x scale (pass-2 sd, the run-up's
    own leave-one-out scatter, or GP sigma). Every row uses threshold (a), the 95th percentile of pass 2."""
    Rk = H - kernel_loo_ref(H, S.REF)                            # (n, d)
    Rg = H - mu                                                  # (n, d)
    cen = lambda R: R - R[H2].mean(0)
    var = {"kernel line, centred and scaled on pass 2 (K)": cen(Rk) / Rk[H2].std(0),
           "kernel line, scaled on pass 2, not centred": Rk / Rk[H2].std(0),
           "kernel line, scaled by the run-up's own LOO scatter": Rk / Rk[S.REF].std(0),
           "kernel line, scaled by GP sigma": Rk / sd,
           "GP mean, centred and scaled on pass 2": cen(Rg) / Rg[H2].std(0),
           "GP mean, scaled on pass 2, not centred": Rg / Rg[H2].std(0),
           "GP mean, scaled by GP sigma (G)": Rg / sd}
    out = {}
    for k, Z in var.items():
        sc = (Z ** 2).mean(1)
        out[k] = {"auroc_all": aucs(sc, EVH, FH_UNB)["all"], **apply(sc, float(np.percentile(sc[H2], 95)), EVH, FH_UNB)}
    return out


# ------------------------------------------------------------------ MAFAULDA detector and thresholds
def mf_thresholds(X, mu, sd, rng):
    Rk = X - A.healthy_curve(X, A.REF)                           # (n, d) LOO on run-up rows (attempts)
    Zk = Rk / (Rk[A.REF].std(0) + 1e-9)                          # attempts' detector, unsquared
    Zg = (X - mu) / sd
    scK, scG = (Zk ** 2).mean(1), (Zg ** 2).mean(1)
    gref = Zg[A.REF]
    thr_c1, _ = null_threshold(gref, False, rng)
    thr_c2, eff = null_threshold(gref, True, rng)
    refi = np.flatnonzero(A.REF)
    out = {"detectors": {}, "gp_null": {"c1": round(thr_c1, 4), "c2": round(thr_c2, 4), "effective_dof": eff}}
    for name, sc, Z in (("K", scK, Zk), ("G", scG, Zg)):
        t = {}
        thr_a = float(np.percentile(sc[refi], 95))
        t["(a) split, 95th percentile of run-up LOO"] = apply(sc, thr_a, MF_H, MF_F)
        t["(a) split conformal rank"] = apply(sc, conformal_q(sc[refi]), MF_H, MF_F)
        t["(b) Mondrian"] = {"note": "not possible: 25 calibration runs, and a 5% conformal threshold needs at least "
                                     "19 per bin, so any split into two or more bins gives an infinite threshold"}
        if name == "G":
            t["(c1) GP sigma, independent features"] = apply(sc, thr_c1, MF_H, MF_F)
            t["(c2) GP sigma, run-up correlation"] = apply(sc, thr_c2, MF_H, MF_F)
            t["(c2) GP sigma, run-up correlation"]["effective_dof"] = eff
        thr0, base = (thr_a, float(sc[refi].mean())) if name == "K" else (thr_c2, 1.0)
        out["detectors"][name] = {"auroc": aucs(sc, MF_H, MF_F), "thresholds": t,
                                  "exchangeability": exchangeability(sc, refi, MF_H, rng),
                                  "few_shot": few_shot(Z, MF_H, MF_F, thr0, base, rng),
                                  "few_shot_base": {"threshold": round(thr0, 4), "calibration_mean": round(base, 4)}}
    return out


# ------------------------------------------------------------------ extrapolation: run-up from slow speeds only
def fh_extrap(H, pool, rng):
    slow = S.rpm <= S.CUT
    ref, cal = S.REF & slow, H2 & slow
    mu, sd, *_ = gp_reference(H, ref, S.LS, pool)
    R = H - S.healthy_curve(H, ref)
    Zk = (R - R[cal].mean(0)) / (R[cal].std(0) + 1e-12)
    Zg = (H - mu) / sd
    tests = {"dev pass 2, fast (new speeds, same session)": np.flatnonzero(H2 & ~slow),
             "evaluation, fast (new speeds, new session)": np.flatnonzero(S.ev & (S.cls == 0) & ~slow)}
    unb = {c: np.flatnonzero(S.ev & (S.cls == c) & ~slow) for c in range(1, 5)}
    thr_c2, _ = null_threshold(Zg[ref], True, rng)
    out = {"cut_rpm": round(S.CUT), "n_ref": int(ref.sum()), "n_cal": int(cal.sum())}
    for name, Z, thr in (("K (a)", Zk, None), ("G (a)", Zg, None), ("G (c2)", Zg, thr_c2)):
        sc = (Z ** 2).mean(1)
        th = float(np.percentile(sc[cal], 95)) if thr is None else thr
        out[name] = {"threshold": round(th, 4), "auroc_eval_fast": aucs(sc, tests["evaluation, fast (new speeds, new session)"], unb),
                     **{t: apply(sc, th, rows, unb) for t, rows in tests.items()},
                     "fa_calibration_rows": round(float((sc[cal] > th).mean()), 4)}
    return out


def mf_extrap(X, pool, rng):
    slow = A.hz <= A.CUT
    ref = A.REF & slow
    mu, sd, *_ = gp_reference(X, ref, A.LS, pool)
    Rk = X - A.healthy_curve(X, ref)
    Zk = Rk / (Rk[ref].std(0) + 1e-9)
    Zg = (X - mu) / sd
    h = np.flatnonzero(A.USE & (A.y == 0) & ~slow)
    unb = {c: np.flatnonzero(A.USE & (A.y == c) & ~slow) for c in range(1, A.K)}
    hs = np.flatnonzero(A.USE & (A.y == 0) & slow)
    thr_c2, _ = null_threshold(Zg[ref], True, rng)
    out = {"cut_rpm": round(float(60 * A.CUT)), "n_ref": int(ref.sum()), "n_healthy_fast": len(h)}
    refi = np.flatnonzero(ref)
    for name, Z, thr in (("K (a)", Zk, None), ("G (a)", Zg, None), ("G (c2)", Zg, thr_c2)):
        sc = (Z ** 2).mean(1)
        th = float(np.percentile(sc[refi], 95)) if thr is None else thr
        out[name] = {"threshold": round(th, 4), "auroc_fast": aucs(sc, h, unb), "fast": apply(sc, th, h, unb),
                     "slow healthy (inside the run-up's range)": apply(sc, th, hs, {})}
    return out


# ------------------------------------------------------------------ drawing data: one feature, both references
def drawn(H, theta, aux):
    s0, s, ym, ys, Y = aux
    j = 0                                                        # hertz band 0-50 Hz, first accelerometer (as M_runup_method)
    grid = np.geomspace(600, 2400, 160)
    lg = np.log10(grid)
    m_, v_ = gp.predict(theta[j], s, Y[:, j], lg - s0)
    sr, xr = S.LS[S.REF], H[S.REF, j]
    kc = []
    for g in lg:                                                 # fh_study.healthy_curve on the grid
        w = np.exp(-0.5 * ((sr - g) / S.BW) ** 2)
        P = np.c_[np.ones(len(sr)), sr - g]
        PW = P.T * w
        kc.append(float(np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ xr)[0]))
    pts = lambda m: {"rpm": [round(float(v)) for v in S.rpm[m]], "x": [round(float(v), 4) for v in H[m, j]]}
    return {"feature": "hertz band 0-50 Hz, accelerometer 1, log10", "grid_rpm": [round(float(v), 1) for v in grid],
            "gp_mu": [round(float(ym[j] + ys[j] * v), 4) for v in m_],
            "gp_sd": [round(float(ys[j] * np.sqrt(v)), 4) for v in v_], "kernel": [round(v, 4) for v in kc],
            "theta": [round(float(v), 4) for v in np.exp(theta[j])],
            "runup": pts(S.REF), "pass2": pts(H2), "eval_healthy": pts(S.ev & (S.cls == 0)),
            "eval_unbalanced": {str(c): pts(S.ev & (S.cls == c)) for c in range(1, 5)}}


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"alpha": ALPHA, "ks": list(KS), "n_draws": N_DRAWS, "n_bins": N_BINS, "workers": WORKERS,
           "gp_bounds": {"lo": np.exp(gp.LO).round(4).tolist(), "hi": np.exp(gp.HI).round(4).tolist(), "starts_ell": list(gp.STARTS)}}
    gc = test_gp.gradient_errors()
    print(f"{time.time() - t0:5.0f}s  gradient check, 20 toy problems: max rel err {gc:.1e}", flush=True)

    with Pool(WORKERS) as pool:
        H = S.RAW["hertz bands"]
        fh_gp = {r: gp_reference(S.RAW[r], S.REF, S.LS, pool) for r in ("hertz bands", "shaft orders")}
        print(f"{time.time() - t0:5.0f}s  second-rig GPs", flush=True)
        mf_gp = {r: gp_reference(X, A.REF, A.LS, pool) for r, X in A.RECIPES.items()}
        print(f"{time.time() - t0:5.0f}s  MAFAULDA GPs", flush=True)
        # gradient check on real run-up data (second rig, hertz bands), at the optimizer's starting points. Not at
        # the fitted theta: there the free components are ~0 and some sit on the box, so a relative error is noise.
        _, _, th, _, (s0, s, ym, ys, Y) = fh_gp["hertz bands"]
        real = max(test_gp.grad_check(lambda t: gp.log_ml(t, s, Y[:, j])[0], np.log([1.0, 1.0, 0.5, ell, 0.3]),
                                      lambda t: gp.log_ml(t, s, Y[:, j])[1]) for j in (0, 20, 40) for ell in gp.STARTS)
        conv = {}
        for nm, (_, _, th_, _, (_, s_, _, _, Y_)) in [*(("second rig, " + r, v) for r, v in fh_gp.items()),
                                                       *(("MAFAULDA, " + r, v) for r, v in mf_gp.items())]:
            conv[nm] = float(f"{max(np.abs(gp.projected_grad(th_[j], s_, Y_[:, j])).max() for j in range(len(th_))):.2e}")
        out["gradient_check"] = {"toy_max_rel_err": float(f"{gc:.2e}"), "fh_runup_max_rel_err": float(f"{real:.2e}"),
                                 "max_projected_gradient_at_fit": conv, "stencil": "five-point central difference, eps 1e-3"}
        out["oracle"] = sk_oracle(s, Y, th)
        out["gp_hyper"] = {"second rig, " + r: theta_summary(v[2], v[3]) for r, v in fh_gp.items()}
        out["gp_hyper"].update({"MAFAULDA, " + r: theta_summary(v[2], v[3]) for r, v in mf_gp.items()})
        out["extrap"] = {"second rig": fh_extrap(H, pool, rng), "MAFAULDA": mf_extrap(A.RECIPES["hertz bands"], pool, rng)}
        print(f"{time.time() - t0:5.0f}s  extrapolation block", flush=True)

    # Q1 matrices
    fhm = {}
    for r, (mu, sd, *_rest) in fh_gp.items():
        fhm[f"{r} - run-up (kernel line)"] = S.RAW[r] - S.healthy_curve(S.RAW[r], S.REF)
        fhm[f"{r} - GP mean"] = S.RAW[r] - mu
        fhm[f"{r}, GP z"] = (S.RAW[r] - mu) / sd
    mfm = {}
    for r, (mu, sd, *_rest) in mf_gp.items():
        X = A.RECIPES[r]
        mfm[r + " | kernel line"] = X - A.healthy_curve(X, A.REF)
        mfm[r + " | GP mean"] = X - mu
        mfm[r + " | GP z"] = (X - mu) / sd
    mats = {**fhm, **mfm}
    fh_jobs = [(t, r, s) for t in S.TASKS for r in fhm for s in EVAL_SPLITS]
    variants = ("kernel line", "GP mean", "GP z")
    mf_jobs = ([("six-way", r, v, s, m) for r in A.RECIPES for v in variants for s in A.SPLITS for m in A.FZ.MODELS]
               + [("imbalance", r, v, s, m) for r in ("hertz bands", "shaft orders", "order ratios")
                  for v in variants for s in A.SPLITS for m in A.ZO.MODELS])
    with Pool(WORKERS, initializer=_init, initargs=(mats,)) as pool:
        fres = dict(pool.imap_unordered(_fh_job, fh_jobs))
        print(f"{time.time() - t0:5.0f}s  Q1 second rig", flush=True)
        mres = dict(pool.imap_unordered(_mf_job, mf_jobs, chunksize=2))
        print(f"{time.time() - t0:5.0f}s  Q1 MAFAULDA", flush=True)
    out["q1"] = {"second rig": {t: {r: {s: fres[(t, r, s)] for s in EVAL_SPLITS} for r in fhm} for t in S.TASKS}}
    q1m = {}
    for task, recs, models in (("six-way", list(A.RECIPES), A.FZ.MODELS), ("imbalance", ["hertz bands", "shaft orders", "order ratios"], A.ZO.MODELS)):
        q1m[task] = {r: {v: {s: summarize({m: mres[(task, r, v, s, m)] for m in models}) for s in A.SPLITS} for v in variants}
                     for r in recs}
    out["q1"]["MAFAULDA"] = q1m

    # Q2 and Q3
    mu, sd, th, _, aux = fh_gp["hertz bands"]
    out["q2"] = fh_thresholds(H, mu, sd, rng)
    out["q2"]["ablation_post_hoc"] = fh_ablation(H, mu, sd)
    print(f"{time.time() - t0:5.0f}s  Q2", flush=True)
    mmu, msd, *_ = mf_gp["hertz bands"]
    out["q3"] = mf_thresholds(A.RECIPES["hertz bands"], mmu, msd, rng)
    out["q3"]["auroc_by_recipe"] = {}
    for r, X in A.RECIPES.items():                               # ranking only, every recipe: kernel line vs GP z
        Rk = X - A.healthy_curve(X, A.REF)
        sk = ((Rk / (Rk[A.REF].std(0) + 1e-9)) ** 2).mean(1)
        sg = (((X - mf_gp[r][0]) / mf_gp[r][1]) ** 2).mean(1)
        out["q3"]["auroc_by_recipe"][r] = {"K": aucs(sk, MF_H, MF_F), "G": aucs(sg, MF_H, MF_F)}
    print(f"{time.time() - t0:5.0f}s  Q3", flush=True)
    out["drawn"] = drawn(H, th, aux)
    out["seconds"] = round(time.time() - t0)
    (HERE.parent / "calibdata.js").write_text("window.CALIB = " + json.dumps(out) + ";\n", encoding="utf-8")
    report(out)


def report(out):
    print(f"\nwrote calibdata.js in {out['seconds']}s. Gradient check: {out['gradient_check']}")
    print("\nQ1 second rig: median of 7 [lowest, highest model]")
    for t, R in out["q1"]["second rig"].items():
        print(f"  {t}")
        for r, d in R.items():
            print(f"    {r:40}" + "".join(f"  {s}: {c['median']:.2f} [{min(c['acc'].values()):.2f}-{max(c['acc'].values()):.2f}]"
                                         for s, c in d.items()))
    print("\nQ1 MAFAULDA: median of 7 [lowest, highest model]")
    for t, R in out["q1"]["MAFAULDA"].items():
        print(f"  {t}")
        for r, V in R.items():
            for v, d in V.items():
                print(f"    {r:26} {v:12}" + "".join(f"  {s}: {c['median']:.2f} [{c['min']:.2f}-{c['max']:.2f}]" for s, c in d.items()))
    for q, lab in (("q2", "Q2 second rig"), ("q3", "Q3 MAFAULDA")):
        print(f"\n{lab}")
        for name, d in out[q]["detectors"].items():
            print(f"  detector {name}: AUROC {d['auroc']}  exchangeability {d['exchangeability']}")
            for k, v in d["thresholds"].items():
                print(f"    {k:44} FA {v.get('false_alarm', '-')}  {v.get('fa_ci', '')}  flagged {v.get('flagged', v.get('note', ''))}")
            if "fa_by_speed_quartile" in d:
                print(f"    (a) FA by speed quartile {d['fa_by_speed_quartile']}  by pass {d['fa_by_pass']}")
            for k, v in d["few_shot"].items():
                print(f"    few-shot k={k:>2}: " + "  ".join(f"{vv}: FA {x['fa_mean']:.3f} {x['fa_p5_p95']} flag {list(x['flagged'].values())}"
                                                       for vv, x in v.items() if isinstance(x, dict)) + f"  AUROC re-centered {v['auroc_after_re-center']}")
            if "few_shot_pass1_to_pass2" in d:
                for k, v in d["few_shot_pass1_to_pass2"].items():
                    print(f"    pass1->pass2 k={k:>2}: " + "  ".join(f"{vv}: FA {x['fa_mean']:.3f}" for vv, x in v.items() if isinstance(x, dict)))
    print("\nQ2 post-hoc ablation (threshold (a) everywhere): AUROC, FA, flagged")
    for k, v in out["q2"]["ablation_post_hoc"].items():
        print(f"  {k:54} AUROC {v['auroc_all']:.3f}  FA {v['false_alarm']:.3f} {v['fa_ci']}  flagged {v['flagged']}")
    print("\nQ3 AUROC by recipe (K = kernel line, G = GP z):")
    for r, v in out["q3"]["auroc_by_recipe"].items():
        print(f"  {r:26} K {v['K']['all']:.3f}  G {v['G']['all']:.3f}")
    print("\nExtrapolation (run-up and calibration from slow speeds only):")
    for rig, d in out["extrap"].items():
        for k, v in d.items():
            if isinstance(v, dict):
                rows = {t: (x["false_alarm"], x["flagged"]) for t, x in v.items() if isinstance(x, dict) and "false_alarm" in x}
                auc_ = v.get("auroc_eval_fast", v.get("auroc_fast"))["all"]
                print(f"  {rig:10} {k:7} thr {v['threshold']:.2f}  AUROC {auc_:.3f}  " + "  ".join(f"{t}: FA {a:.2f} flag {list(b.values())}" for t, (a, b) in rows.items()))


if __name__ == "__main__":
    main()
