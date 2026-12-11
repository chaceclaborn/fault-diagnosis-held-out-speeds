"""Cross-machine transfer: can a classifier trained on machine A diagnose machine B, given only B's healthy run-up?

Run:  .venv/Scripts/python.exe Project/vibration/cross_machine.py
Reads Project/data/features_all.npz (MAFAULDA), fh_features.npz (Fraunhofer), ottawa_features.npz (Ottawa).
Writes Project/crossdata.js (window.CROSS). About 2-4 minutes with 4 workers.

The ladder so far was new speed -> new session. This is the next rung: new machine. Machine A gives fault labels.
Machine B gives nothing but one healthy run-up recording (healthy, swept across its speed range) and, for some
baselines, its unlabeled test batch. No fault label from B is ever used to train, tune or pick anything.

PRE-REGISTRATION. Every choice below was written before any classifier was scored. Before writing it I looked at
one thing only: per-class medians of the residual features on each rig (scratch probe, no classifier, no score).
Nothing below was changed after the first scored run.

Machines and their healthy run-ups (the run-up rows are never scored, by any method)
  MAFAULDA (MF)  51.2 kHz, 6 accelerometers (under-hang and over-hang bearing housings, 3 axes each), 12-62 Hz.
                 Run-up: every other healthy run by speed, 25 of 49 (attempts.REF's rule). Speed: tach shaft_hz.
  Fraunhofer (FH) 4,096 Hz, 3 accelerometers, 10.5-39 Hz. Run-up: development configuration 0, first pass,
                 161 steps (fh_study.REF). Speed: Measured_RPM / 60.
  Ottawa (OT)    200 kHz, 1 accelerometer on the bearing housing, 10-29 Hz. Run-up: the healthy monotonic sweep
                 (profile A or B) with the widest log10 speed span over all trials, H-B-2 (ottawa_study.pick_runup's
                 rule), all of its windows. Speed: encoder.

Machine-agnostic features. Every feature is defined by shaft order or by bearing-defect order, so it means the
same thing on any machine, and channels are averaged so a 1-, 3- or 6-sensor machine gives one vector of one length.
  U  (unbalance)   log10 peak at shaft orders 1x, 2x, 3x, 4x, 5x, per channel.                       5 features
  B  (bearings)    per envelope band (2-5, 5-10, 10-20 kHz, the same three bands on MF and OT): log10 envelope
                   peak at each machine's OWN FTF, BSF, 2xBSF, BPFO, 2xBPFO, BPFI, 2xBPFI and 1x, plus log10
                   envelope RMS (27); plus log10 RMS, kurtosis and crest factor of the raw signal (3). 30 features
                   Defect orders: MF from the UFRJ page (8 balls, 7.145 mm, pitch 28.519 mm: FTF 0.375, BSF 1.871,
                   BPFO 2.998, BPFI 5.002; verified 2026-11-14), OT from Huang & Baddour Table 1 (9 balls, 7.94 mm,
                   pitch 38.52 mm: FTF 0.397, BSF 2.323, BPFO 3.572, BPFI 5.428). Both were already in the stored
                   features (features_all.ENV_ORDERS, ottawa_features.DEFECT); nothing is recomputed from signals.
  Channel aggregation: the mean over channels of the per-channel value (after the per-channel reference step).
  The max over channels was rejected up front: on MF it sits above zero for healthy rows (max of 6) and on OT it
  can't (1 channel), which would bias every MF->OT comparison.

Methods. Each machine is transformed with its OWN data only, then the seven models train on A and predict B.
  raw                   channel mean of the log values; z-score with A's training rows. Needs nothing from B.
  raw + per-machine z   each machine z-scored with its own rows (B: its whole unlabeled test batch).
  raw + CORAL           per-machine z, then A re-coloured to B's covariance (Sun et al. 2016, +I; baselines.coral).
  healthy centering     subtract the mean of the machine's own run-up rows (no speed model); z with A's rows.
  minus own run-up      PRIMARY. Per channel and feature, the run-up's local-line curve against log10 speed
                        (Gaussian, 0.04 decades, every rig's bandwidth) read at the row's speed, subtracted. The
                        residual is in decades above healthy, so it has the same units on every machine. z with A's.
  minus run-up, scaled  the residual divided by the run-up's own leave-one-out residual spread (per channel and
                        feature) before the channel mean: "how many healthy spreads above healthy".
  PCA projection        SHM (Yan et al. 2005, baselines_shm): standardise with the run-up's mean and spread, remove
                        the run-up's top principal directions (smallest k reaching 90% of its variance). No speed.
  run-up + per-machine z, run-up + CORAL   minus own run-up, then the per-machine z / CORAL step.
  References, not transfer:
  B's run-up alone      a healthy-only novelty detector on B, no A at all (detect tasks only): score = mean squared
                        scaled residual, each feature standardised by the run-up's LOO spread; fault if the score
                        exceeds the 95th percentile of the run-up rows' own LOO scores. One detector, not seven.
  B's own labels        ceiling: minus own run-up, trained on B's own labels, 2-fold over B's bootstrap blocks
                        (alternate blocks within class), predictions pooled. What crossing machines costs.
  The run-up curve's leave-one-out leaves out the row itself; on OT also every run-up window that overlaps it
  (same recording, start within 16 revolutions), since OT run-up windows overlap by 75%.

Tasks and directions (binary everywhere, chance 0.50, balanced accuracy)
  unbalance detect    MF healthy vs imbalance (6-35 g) <-> FH configuration 0 vs 1-4. MF -> FH is scored on FH's
                      development rows (same session as FH's run-up) and on its evaluation rows (a later session)
                      separately; FH as source trains on every FH row except the run-up.
  bearing detect      healthy vs {outer race, ball}: MF (both bearings, 0 g added mass) <-> OT (H vs O, B).
  outer vs ball       fault rows only: MF outer race vs ball (0 g) <-> OT O vs B.
  Secondary (reported, not headline):
  bearing detect, every fault type   MF adds cage, OT adds inner race and combined, on both sides.
  bearing tasks with every MF added mass (0, 6, 20, 35 g) instead of 0 g only. MF's bearing runs carry extra
                      unbalance masses that OT never has, which is why 0 g is primary.
  A uses every labelled row it has except its run-up. B's scored rows are every non-run-up row of the task classes.

Models: fh_study.MODELS, the seven from-scratch NumPy models (Assignments/_shared), hyper-parameters as fixed there.
Score: balanced accuracy of each model, median of the seven, min-max model.
Bootstrap (by recording): 2,000 draws resampling B's blocks within class, every method of a cell on the same draws,
  so method minus "minus own run-up" is paired. Blocks: OT one recording; MF 5 consecutive-speed runs of one
  fault-severity folder; FH 5 consecutive speed steps of one recording, both passes (baselines_shm's blocks; FH
  has one recording per configuration and set, so whole recordings can't be resampled). 95% percentile interval.
  "Above chance" = lower bound > 0.50. Paired "above/below" = paired interval excludes 0. No multiplicity correction:
  read the paired calls as descriptive.
Diagnostics (B's labels used only here, after scoring, never by a model): along A's class-mean axis (A's class-0
  mean at 0, class-1 mean at 1, in A's z units), where B's class-0 and class-1 means land; and the cosine between
  A's and B's class-mean difference vectors. They say WHY a transfer works or fails.
Seed 6630. BLAS capped at 2 threads per worker.

POST-HOC (added after the first scored run, which it does not change; labelled "post-hoc" everywhere it appears)
  Batch-mix sensitivity. On outer vs ball, run-up + per-machine z and run-up + CORAL beat minus own run-up, and
  there B's unlabeled batch is exactly 50/50, the same mix as A's. So those two are re-scored with B's batch
  statistics (mean, spread, covariance) taken from a class-skewed subsample of B's scored rows, 25% or 75% ball
  (the largest such subsample, drawn without replacement within class, seed 6630), and applied to every B row.
  Scored on all of B's rows as before. Same for raw + per-machine z.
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
import fh_study as FS                                            # noqa: E402  the seven models, unchanged

SEED = 6630
BW = 0.04
N_BOOT = 2000
BLOCK = 5
PCA_VAR = 0.90
NOVELTY_Q = 0.95
WORKERS = 4
DATA = HERE.parent / "data"


# ----------------------------------------------------------------------------- the healthy curve (from scratch)

def curve(X, s, ref, excl=None, bw=BW):
    """(n, d) run-up curve of every feature at every row's log10 speed. Local straight line in s, Gaussian weights,
    through the run-up rows ref (n,) bool. Leave-one-out: a run-up row is left out of its own curve, and so is any
    run-up row marked in excl (n, m) bool. Per row i with dl_j = s_ref_j - s_i, solve
    [[S0, S1], [S1, S2]] [a, b] = [T0, T1], S_p = sum w dl^p (+1e-6 on the diagonal), T_p = sum w dl^p x; value a.
    Same algebra as ottawa_study.healthy_curve, which was checked against fh_study's per-row solve."""
    ri = np.flatnonzero(ref)                                     # (m,)
    dl = s[ri][None, :] - s[:, None]                             # (n, m)
    W = np.exp(-0.5 * (dl / bw) ** 2)                            # (n, m)
    W[ri, np.arange(len(ri))] = 0.0                              # leave each run-up row out of its own curve
    if excl is not None:
        W[excl] = 0.0
    s0, s1, s2 = W.sum(1) + 1e-6, (W * dl).sum(1), (W * dl ** 2).sum(1) + 1e-6   # (n,)
    t0, t1 = W @ X[ri], (W * dl) @ X[ri]                         # (n, d)
    return (s2[:, None] * t0 - s1[:, None] * t1) / (s0 * s2 - s1 ** 2)[:, None]  # (n, d)


def zself(A):
    return (A - A.mean(0)) / (A.std(0) + 1e-12)


def mpow(C, p):
    e, V = np.linalg.eigh(C)                                     # (d,) (d, d)
    return (V * np.maximum(e, 1e-12) ** p) @ V.T


def coral(A, B, lam=1.0):
    """baselines.coral: A (na, d) re-coloured to B's covariance, A Cs^-1/2 Ct^1/2, both + lam I."""
    d = A.shape[1]
    Cs = np.cov(A, rowvar=False) + lam * np.eye(d)
    Ct = np.cov(B, rowvar=False) + lam * np.eye(d)
    return A @ mpow(Cs, -0.5) @ mpow(Ct, 0.5)


# ----------------------------------------------------------------------------- the three machines

LINES = ["FTF", "BSF", "2BSF", "BPFO", "2BPFO", "BPFI", "2BPFI", "1x", "env RMS"]
BANDS = ["2-5 kHz", "5-10 kHz", "10-20 kHz"]
FEAT = {"U": ["1x", "2x", "3x", "4x", "5x"],
        "B": [f"{b} {l}" for b in BANDS for l in LINES] + ["log RMS", "log kurtosis", "log crest"]}


def _blocks_by_sweep(sweep, step, idx):
    """(m,) block label for rows idx: within each sweep, the rows' speed steps in order, cut into runs of BLOCK."""
    out = np.empty(len(idx), object)
    sw = sweep[idx]
    for u in np.unique(sw):
        m = sw == u
        st = step[idx[m]]
        pos = np.searchsorted(np.unique(st), st)
        out[m] = [f"{u}#{q // BLOCK}" for q in pos]
    return out.astype(str)


def load_mf():
    D = np.load(DATA / "features_all.npz")
    n = len(D["fault"])
    hz = D["shaft_hz"].astype(float)
    fault, sub, sev = D["fault"].astype(str), D["subtype"].astype(str), D["severity"].astype(float)
    h = np.flatnonzero(fault == "normal")
    h = h[np.argsort(hz[h])]
    ref = np.isin(np.arange(n), h[::2])                          # attempts.REF: 25 of 49 healthy runs
    E = D["envelope"].reshape(n, 6, 3, 8)                        # log10 envelope peak: channel, band, line
    R = D["env_rms"].reshape(n, 6, 3, 1)                         # log10 envelope RMS
    T = np.log10(D["time"].reshape(n, 6, 3))                     # log10 RMS, kurtosis, crest
    folder = np.array([os.path.dirname(p) for p in D["path"].astype(str)])
    step = np.zeros(n, int)
    for fo in np.unique(folder):
        m = np.flatnonzero(folder == fo)
        step[m[np.argsort(hz[m], kind="stable")]] = np.arange(len(m))
    label = np.array(["healthy" if f == "normal" else f"imbalance {v:g} g" if f == "imbalance"
                      else f"{f} {u}" for f, u, v in zip(fault, sub, sev)])
    return dict(name="MAFAULDA", n=n, s=np.log10(hz), ref=ref, excl=None,
                U=D["order"].reshape(n, 6, 20)[:, :, [1, 3, 5, 7, 9]],          # (n, 6, 5)
                B=np.concatenate([np.concatenate([E, R], 3).reshape(n, 6, 27), T], 2),   # (n, 6, 30)
                fault=fault, sub=sub, sev=sev, label=label, sweep=folder, step=step,
                env_orders=D["env_orders"].tolist())


def load_fh():
    D = np.load(DATA / "fh_features.npz")
    n = len(D["cls"])
    cls = D["cls"].astype(int)
    st = D["set"].astype(str)
    rpm = D["rpm"].astype(float)
    ref = (st == "D") & (cls == 0) & (D["pass"] == 1)            # fh_study.REF
    nm = D["name"].astype(str)
    step = np.zeros(n, int)
    for u in np.unique(nm):
        for ps in (1, 2):
            m = np.flatnonzero((nm == u) & (D["pass"] == ps))
            step[m[np.argsort(rpm[m], kind="stable")]] = np.arange(len(m))
    return dict(name="Fraunhofer", n=n, s=np.log10(rpm / 60.0), ref=ref, excl=None,
                U=D["order"].reshape(n, 3, 20)[:, :, [1, 3, 5, 7, 9]],          # (n, 3, 5)
                cls=cls, set=st, label=np.char.add(np.char.add("config ", cls.astype(str)),
                                                   np.where(st == "D", " dev", " eval")),
                sweep=nm, step=step)


def load_ot():
    D = np.load(DATA / "ottawa_features.npz")
    n = len(D["cls"])
    nm = D["name"].astype(str)
    s = np.log10(D["speed"].astype(float))
    pool = sorted({r for r in nm if r[0] == "H" and r[2] in "AB"})
    ru = max(pool, key=lambda r: float(s[nm == r].max() - s[nm == r].min()))   # ottawa_study.pick_runup, all trials
    ref = nm == ru
    ri = np.flatnonzero(ref)
    sr = D["start_rev"].astype(int)
    excl = np.zeros((n, len(ri)), bool)                          # run-up windows that overlap a run-up row
    excl[ri] = np.abs(sr[ri][:, None] - sr[ri][None, :]) < int(D["revs"])
    return dict(name="Ottawa", n=n, s=s, ref=ref, excl=excl, runup=ru,
                B=np.concatenate([D["env"].reshape(n, 1, 27), D["time"].reshape(n, 1, 3)], 2),   # (n, 1, 30)
                cls=D["cls"].astype(int), scored_win=D["scored"].astype(bool),
                label=np.array(["healthy", "inner race", "outer race", "ball", "combined"])[D["cls"].astype(int)],
                sweep=nm, step=np.zeros(n, int), env_orders=D["env_orders"].tolist())


def views(M, fam):
    """Every machine-agnostic view of feature family fam for machine M. -> dict name: (n, k), plus info."""
    X3 = M[fam]                                                  # (n, ch, k)
    n, ch, k = X3.shape
    Xf = X3.reshape(n, ch * k)                                   # (n, ch*k)
    ref = M["ref"]
    Rf = Xf - curve(Xf, M["s"], ref, M["excl"])                  # (n, ch*k) residual, decades
    sd = Rf[ref].std(0) + 1e-12                                  # (ch*k,) run-up's LOO residual spread
    mu_r, sg_r = Xf[ref].mean(0), Xf[ref].std(0) + 1e-12
    Z = (Xf - mu_r) / sg_r                                       # (n, ch*k) run-up-standardised
    Zr = Z[ref] - Z[ref].mean(0)
    sv = np.linalg.svd(Zr, compute_uv=False)
    var = sv ** 2 / (sv ** 2).sum()
    kk = int(np.searchsorted(np.cumsum(var), PCA_VAR) + 1)
    Vt = np.linalg.svd(Zr, full_matrices=False)[2][:kk]          # (kk, ch*k)
    Zp = Z - (Z @ Vt.T) @ Vt                                     # (n, ch*k) run-up's top directions removed
    cm = lambda A: A.reshape(n, ch, k).mean(1)                   # (n, k) channel mean
    V = {"raw": cm(Xf), "center": cm(Xf - mu_r), "runup": cm(Rf), "runup_scaled": cm(Rf / sd), "pca": cm(Zp)}
    zs = V["runup_scaled"] / (V["runup_scaled"][ref].std(0) + 1e-12)
    score = (zs ** 2).mean(1)                                    # (n,) novelty score
    info = {"pca_k": kk, "pca_dims": ch * k, "pca_share": round(float(np.cumsum(var)[kk - 1]), 3),
            "n_runup": int(ref.sum()), "channels": ch,
            "runup_spread_channel_mean": [round(float(v), 4) for v in sd.reshape(ch, k).mean(0)],
            "novelty_threshold": float(np.quantile(score[ref], NOVELTY_Q))}
    return V, score, info


MF, FH, OT = load_mf(), load_fh(), load_ot()
MACH = {"MF": MF, "FH": FH, "OT": OT}
VIEWS, NOV, INFO = {}, {}, {}
for _m, _fams in (("MF", "UB"), ("FH", "U"), ("OT", "B")):
    for _f in _fams:
        VIEWS[(_m, _f)], NOV[(_m, _f)], INFO[(_m, _f)] = views(MACH[_m], _f)


# ----------------------------------------------------------------------------- tasks: (y, rows) per machine

def task(mk, tk):
    """-> y (n,) int, rows (n,) bool (scored, non-run-up rows of the task's classes), family."""
    M = MACH[mk]
    sc = ~M["ref"]
    if mk == "OT":
        sc = sc & M["scored_win"]
    if tk == "unbalance detect":
        if mk == "MF":
            return (M["fault"] == "imbalance").astype(int), sc & np.isin(M["fault"], ["normal", "imbalance"]), "U"
        return (M["cls"] > 0).astype(int), sc, "U"
    all_mass = tk.endswith("every mass")
    every = "every fault type" in tk
    if mk == "MF":
        bear = np.isin(M["fault"], ["overhang", "underhang"]) & (all_mass | (M["sev"] == 0))
        kinds = ["outer_race", "ball_fault"] + (["cage_fault"] if every else [])
        fault_rows = bear & np.isin(M["sub"], kinds)
        if tk.startswith("outer vs ball"):
            return (M["sub"] == "ball_fault").astype(int), sc & fault_rows, "B"
        return fault_rows.astype(int), sc & (fault_rows | (M["fault"] == "normal")), "B"
    keep = [0, 1, 2, 3, 4] if every else [0, 2, 3]               # OT: H, I, O, B, C
    if tk.startswith("outer vs ball"):
        return (M["cls"] == 3).astype(int), sc & np.isin(M["cls"], [2, 3]), "B"
    return (M["cls"] > 0).astype(int), sc & np.isin(M["cls"], keep), "B"


#        (task, source, target, target subset)
CELLS = [("unbalance detect", "MF", "FH", "dev"), ("unbalance detect", "MF", "FH", "eval"),
         ("unbalance detect", "FH", "MF", "all"),
         ("bearing detect", "MF", "OT", "all"), ("bearing detect", "OT", "MF", "all"),
         ("outer vs ball", "MF", "OT", "all"), ("outer vs ball", "OT", "MF", "all"),
         ("bearing detect, every fault type", "MF", "OT", "all"), ("bearing detect, every fault type", "OT", "MF", "all"),
         ("bearing detect, every mass", "MF", "OT", "all"), ("bearing detect, every mass", "OT", "MF", "all"),
         ("outer vs ball, every mass", "MF", "OT", "all"), ("outer vs ball, every mass", "OT", "MF", "all")]
HEADLINE = CELLS[:7]
METHODS = {"raw": "raw (no reference)", "raw_dz": "raw + per-machine z", "raw_coral": "raw + CORAL",
           "center": "healthy centering (run-up mean)", "runup": "minus own run-up",
           "runup_scaled": "minus own run-up, scaled", "pca": "PCA projection, own run-up",
           "runup_dz": "run-up + per-machine z", "runup_coral": "run-up + CORAL"}
REFS = {"novelty": "B's run-up alone (no A)", "own": "B's own labels (ceiling)"}
NEEDS = {"raw": "nothing from B", "raw_dz": "B's unlabeled batch", "raw_coral": "B's unlabeled batch",
         "center": "B's run-up", "runup": "B's run-up + speed", "runup_scaled": "B's run-up + speed",
         "pca": "B's run-up", "runup_dz": "B's run-up + speed + unlabeled batch",
         "runup_coral": "B's run-up + speed + unlabeled batch", "novelty": "B's run-up + speed, no A",
         "own": "B's fault labels"}


def cell_rows(cell):
    tk, src, tgt, sub = cell
    ya, a, fam = task(src, tk)
    yb, b, _ = task(tgt, tk)
    if tgt == "FH" and sub != "all":
        b = b & (FH["set"] == ("D" if sub == "dev" else "E"))
    return ya, a, yb, b, fam


def blocks(mk, idx):
    M = MACH[mk]
    if mk == "OT":
        return M["sweep"][idx]
    return _blocks_by_sweep(M["sweep"], M["step"], idx)


def predict(cell, method):
    """(7, m) predictions on B's scored rows (1, m for the novelty detector)."""
    tk, src, tgt, _ = cell
    ya, a, yb, b, fam = cell_rows(cell)
    if method == "novelty":
        return (NOV[(tgt, fam)][b] > INFO[(tgt, fam)]["novelty_threshold"]).astype(int)[None, :]
    if method == "own":
        Vb = VIEWS[(tgt, fam)]["runup"]
        idx = np.flatnonzero(b)
        bl = blocks(tgt, idx)
        fold = np.zeros(len(idx), int)
        for c in np.unique(yb[idx]):                             # alternate blocks within class
            u = np.unique(bl[yb[idx] == c])
            fold[(yb[idx] == c)] = np.searchsorted(u, bl[yb[idx] == c]) % 2
        P = np.zeros((len(FS.MODELS), len(idx)), int)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            A, B = Vb[idx[tr]], Vb[idx[te]]
            mu, sd = A.mean(0), A.std(0) + 1e-12
            P[:, te] = np.stack([np.asarray(m((A - mu) / sd, yb[idx[tr]], (B - mu) / sd)).astype(int)
                                 for m in FS.MODELS.values()])
        return P
    base = "raw" if method.startswith("raw") else "runup" if method in ("runup_dz", "runup_coral") else method
    A, B = VIEWS[(src, fam)][base][a], VIEWS[(tgt, fam)][base][b]
    if method.endswith("_dz") or method.endswith("_coral"):
        A, B = zself(A), zself(B)
        if method.endswith("_coral"):
            A = coral(A, B)
    else:
        mu, sd = A.mean(0), A.std(0) + 1e-12                     # A's training rows only
        A, B = (A - mu) / sd, (B - mu) / sd
    return np.stack([np.asarray(m(A, ya[a], B)).astype(int) for m in FS.MODELS.values()])


MIX_SHARES = (0.25, 0.75)
MIX_METHODS = ("raw_dz", "runup_dz", "runup_coral")


def predict_mix(cell, method, share):
    """POST-HOC. As predict(), but B's batch statistics come from a subsample of B's rows with class-1 share
    `share` (the largest such subsample), then applied to all of B's scored rows. (7, m)."""
    ya, a, yb, b, fam = cell_rows(cell)
    tk, src, tgt, _ = cell
    idx = np.flatnonzero(b)
    i0, i1 = idx[yb[idx] == 0], idx[yb[idx] == 1]
    m = int(min(len(i0) / (1 - share), len(i1) / share))         # largest subsample with that mix
    rng = np.random.default_rng([SEED, int(100 * share)])
    sub = np.r_[rng.choice(i0, int(round(m * (1 - share))), replace=False),
                rng.choice(i1, int(round(m * share)), replace=False)]
    base = "raw" if method.startswith("raw") else "runup"
    Va, Vb = VIEWS[(src, fam)][base], VIEWS[(tgt, fam)][base]
    A = zself(Va[a])
    S = Vb[sub]
    B = (Vb[b] - S.mean(0)) / (S.std(0) + 1e-12)
    if method.endswith("_coral"):
        A = coral(A, (S - S.mean(0)) / (S.std(0) + 1e-12))
    return np.stack([np.asarray(mo(A, ya[a], B)).astype(int) for mo in FS.MODELS.values()])


def job(key):
    t0 = time.time()
    ci, method = key
    if "@" in method:
        m, share = method.split("@")
        return key, predict_mix(CELLS[ci], m, float(share)), time.time() - t0
    return key, predict(CELLS[ci], method), time.time() - t0


# ----------------------------------------------------------------------------- scoring

def bal(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def boot_design(t, blk, seed):
    """Per class: multinomial counts over its blocks (N_BOOT, nb_c) and the (nb_c, m_c) membership matrix."""
    rng = np.random.default_rng([SEED, seed])
    out = []
    for c in np.unique(t):
        ix = np.flatnonzero(t == c)
        bl = np.unique(blk[ix], return_inverse=True)[1]
        nb = bl.max() + 1
        Mem = np.zeros((nb, len(ix)))
        Mem[bl, np.arange(len(ix))] = 1
        W = rng.multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT).astype(float)   # (B, nb)
        out.append((ix, W, Mem))
    return out


def boot_medians(P, t, design):
    """(N_BOOT,) median over models of balanced accuracy on each draw. P (k, m)."""
    hit = (P.T == t[:, None]).astype(float)                      # (m, k)
    acc = np.mean([(W @ (Mem @ hit[ix])) / (W @ Mem.sum(1))[:, None] for ix, W, Mem in design], 0)   # (B, k)
    return np.median(acc, 1)


def diagnostics(cell, method):
    """Where B's class means land on A's class axis, in A's z units (B's labels used here only)."""
    ya, a, yb, b, fam = cell_rows(cell)
    tk, src, tgt, _ = cell
    base = "raw" if method.startswith("raw") else "runup" if method in ("runup_dz", "runup_coral") else method
    A, B = VIEWS[(src, fam)][base][a], VIEWS[(tgt, fam)][base][b]
    if method.endswith("_dz") or method.endswith("_coral"):
        A, B = zself(A), zself(B)
        if method.endswith("_coral"):
            A = coral(A, B)
    else:
        mu, sd = A.mean(0), A.std(0) + 1e-12
        A, B = (A - mu) / sd, (B - mu) / sd
    a0, a1 = A[ya[a] == 0].mean(0), A[ya[a] == 1].mean(0)
    b0, b1 = B[yb[b] == 0].mean(0), B[yb[b] == 1].mean(0)
    dA, dB = a1 - a0, b1 - b0
    proj = lambda v: float((v - a0) @ dA / (dA @ dA))
    return {"b0_on_A_axis": round(proj(b0), 3), "b1_on_A_axis": round(proj(b1), 3),
            "cos": round(float(dA @ dB / (np.linalg.norm(dA) * np.linalg.norm(dB) + 1e-12)), 3),
            "gap_ratio": round(float(np.linalg.norm(dB) / (np.linalg.norm(dA) + 1e-12)), 3)}


def recall_by_label(P, t, labels):
    """Per fine-grained B label: median over models of the share classified correctly."""
    hit = P == t[None, :]
    return {str(l): round(float(np.median(hit[:, labels == l].mean(1))), 3) for l in np.unique(labels)}


def class_medians():
    """Per machine, per fine label: median of each U / B feature, raw and minus own run-up (channel mean)."""
    out = {}
    for (mk, fam), V in VIEWS.items():
        M = MACH[mk]
        sc = ~M["ref"] & (M["scored_win"] if mk == "OT" else True)
        lab = M["label"]
        if mk == "MF":
            keep = np.isin(M["fault"], ["normal", "imbalance"]) if fam == "U" else \
                (M["fault"] == "normal") | (np.isin(M["fault"], ["overhang", "underhang"]) & (M["sev"] == 0))
            sc = sc & keep
        out[f"{mk} {fam}"] = {v: {str(l): [round(float(x), 3) for x in np.median(V[v][sc & (lab == l)], 0)]
                                  for l in np.unique(lab[sc])} for v in ("raw", "runup", "runup_scaled")}
        out[f"{mk} {fam}"]["n"] = {str(l): int((sc & (lab == l)).sum()) for l in np.unique(lab[sc])}
        out[f"{mk} {fam}"]["runup_raw_median"] = [round(float(x), 3) for x in np.median(V["raw"][M["ref"]], 0)]
    return out


# ----------------------------------------------------------------------------- checks (run before scoring)

def checks():
    out = {}
    # 1. curve == fh_study's per-row solve on FH hertz bands (non-run-up rows; fh_study has no leave-one-out)
    mine = curve(FS.RAW["hertz bands"], FH["s"], FH["ref"])
    ref = FS.healthy_curve(FS.RAW["hertz bands"], FS.REF)
    m = ~FH["ref"]
    out["curve_vs_fh_study_maxdiff"] = float(np.abs(mine[m] - ref[m]).max())
    assert out["curve_vs_fh_study_maxdiff"] < 1e-8, out
    assert np.array_equal(FH["ref"], FS.REF)
    # 2. leave-one-out on MF run-up rows == attempts.healthy_curve's loop (self excluded), 5 run-up rows by hand
    X = MF["U"].reshape(MF["n"], -1)
    c = curve(X, MF["s"], MF["ref"])
    ri = np.flatnonzero(MF["ref"])
    for i in ri[:5]:
        w = np.exp(-0.5 * ((MF["s"][ri] - MF["s"][i]) / BW) ** 2) * (ri != i)
        P = np.c_[np.ones(len(ri)), MF["s"][ri] - MF["s"][i]]
        PW = P.T * w
        assert np.allclose(np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ X[ri])[0], c[i], atol=1e-9)
    out["mf_loo_curve_by_hand"] = "ok"
    # 3. CORAL: without +I the re-coloured source has exactly the target covariance; sqrt vs scipy (reference oracle)
    rng = np.random.default_rng(SEED)
    A, B = rng.normal(size=(300, 5)) @ rng.normal(size=(5, 5)), rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
    Ar = coral(A - A.mean(0), B - B.mean(0), lam=0.0)
    out["coral_cov_err"] = float(np.abs(np.cov(Ar, rowvar=False) - np.cov(B, rowvar=False)).max())
    from scipy.linalg import sqrtm                               # reference oracle only
    C = np.cov(B, rowvar=False)
    out["mpow_vs_scipy_sqrtm"] = float(np.abs(mpow(C, 0.5) - np.real(sqrtm(C))).max())
    assert out["coral_cov_err"] < 1e-8 and out["mpow_vs_scipy_sqrtm"] < 1e-8, out
    # 4. machine set-up as registered
    assert MF["ref"].sum() == 25 and FH["ref"].sum() == 161 and OT["runup"] == "H-B-2", (MF["ref"].sum(), OT["runup"])
    assert np.allclose(MF["env_orders"][:7], [0.375, 1.871, 3.742, 2.998, 5.996, 5.002, 10.004], atol=2e-3)
    assert np.allclose(OT["env_orders"][:7], [0.397, 2.323, 4.645, 3.572, 7.145, 5.428, 10.855], atol=2e-3)
    # 5. toy: a machine whose fault is +0.5 decades at 1x at every speed, on two machines with different speed laws
    #    and gains. Minus own run-up puts both faults at 0.5; raw does not.
    s1, s2 = np.linspace(1.0, 1.8, 60), np.linspace(1.1, 1.5, 60)
    x1, x2 = 3.0 * s1 - 2, 4.5 * s2 + 1                          # healthy log 1x on each machine
    r1 = np.r_[x1, x1 + 0.5][:, None] - curve(np.r_[x1, x1][:, None], np.r_[s1, s1], np.r_[np.ones(60, bool), np.zeros(60, bool)])
    r2 = np.r_[x2, x2 + 0.5][:, None] - curve(np.r_[x2, x2][:, None], np.r_[s2, s2], np.r_[np.ones(60, bool), np.zeros(60, bool)])
    out["toy_fault_residual"] = [round(float(np.median(r1[60:])), 4), round(float(np.median(r2[60:])), 4)]
    assert np.allclose(out["toy_fault_residual"], 0.5, atol=1e-3)
    # 6. every scored row in exactly one block, and no block spans two recordings / folders
    for ci, cell in enumerate(CELLS):
        _, _, yb, b, _ = cell_rows(cell)
        bl = blocks(cell[2], np.flatnonzero(b))
        sw = MACH[cell[2]]["sweep"][np.flatnonzero(b)]
        for u in np.unique(bl):
            assert len(np.unique(sw[bl == u])) == 1
    out["blocks_partition"] = "ok"
    return out


# ----------------------------------------------------------------------------- main

def main():
    t0 = time.time()
    chk = checks()
    print("checks:", chk, flush=True)
    keys = [(ci, m) for ci in range(len(CELLS)) for m in list(METHODS) + ["own"]]
    keys += [(ci, "novelty") for ci, c in enumerate(CELLS) if "detect" in c[0]]
    MIX = [f"{m}@{sh}" for m in MIX_METHODS for sh in MIX_SHARES]                     # post-hoc
    keys += [(ci, mx) for ci, c in enumerate(CELLS) if c in HEADLINE and c[0] == "outer vs ball" for mx in MIX]
    with Pool(WORKERS) as pool:
        res = {}
        for k, P, dt in pool.imap_unordered(job, keys):
            res[k] = P
    print(f"{time.time() - t0:.0f}s predictions", flush=True)

    results, rows_info = {}, {}
    for ci, cell in enumerate(CELLS):
        tk, src, tgt, sub = cell
        ya, a, yb, b, fam = cell_rows(cell)
        idx = np.flatnonzero(b)
        t = yb[idx]
        design = boot_design(t, blocks(tgt, idx), ci)
        lab = MACH[tgt]["label"][idx]
        bm = {}
        cres = {}
        for m in [*METHODS, "novelty", "own", *MIX]:
            if (ci, m) not in res:
                continue
            P = res[(ci, m)]
            accs = [bal(p, t) for p in P]
            bm[m] = boot_medians(P, t, design)
            cres[m] = {"median": round(float(np.median(accs)), 4),
                       "ci": [round(float(v), 4) for v in np.percentile(bm[m], [2.5, 97.5])],
                       "min": round(float(min(accs)), 4), "max": round(float(max(accs)), 4),
                       "acc": [round(v, 4) for v in accs], "recall": recall_by_label(P, t, lab)}
        for m in cres:
            if m == "runup":
                continue
            d = bm[m] - bm["runup"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            cres[m]["minus_runup"] = {"diff": round(cres[m]["median"] - cres["runup"]["median"], 4),
                                      "ci": [round(float(lo), 4), round(float(hi), 4)],
                                      "call": "above" if lo > 0 else "below" if hi < 0 else "tied"}
        for m in METHODS:
            cres[m]["diag"] = diagnostics(cell, m)
        key = f"{tk} | {src} -> {tgt}" + ("" if sub == "all" else f" ({sub})")
        results[key] = cres
        rows_info[key] = {"task": tk, "source": src, "target": tgt, "subset": sub, "n_train": int(a.sum()),
                          "n_test": int(b.sum()), "train_by_class": [int((ya[a] == c).sum()) for c in (0, 1)],
                          "test_by_class": [int((t == c).sum()) for c in (0, 1)],
                          "n_blocks": int(len(np.unique(blocks(tgt, idx)))), "headline": cell in HEADLINE}

    out = {"date": "2026-11-14", "seed": SEED, "bw": BW, "n_boot": N_BOOT, "chance": 0.5, "posthoc_mix": MIX,
           "methods": METHODS, "refs": REFS, "needs": NEEDS, "features": FEAT, "cells": rows_info,
           "info": {f"{m} {f}": v for (m, f), v in INFO.items()}, "ot_runup": OT["runup"],
           "bearing_orders": {"MF": [round(v, 4) for v in MF["env_orders"]], "OT": [round(v, 4) for v in OT["env_orders"]]},
           "class_medians": class_medians(), "checks": chk, "results": results, "models": list(FS.MODELS),
           "runtime_s": round(time.time() - t0, 1)}
    (HERE.parent / "crossdata.js").write_text("window.CROSS = " + json.dumps(out) + ";\n", encoding="utf-8")

    for key, cres in results.items():
        ri = rows_info[key]
        print(f"\n== {key}   train {ri['train_by_class']} test {ri['test_by_class']} blocks {ri['n_blocks']}")
        for m, r in cres.items():
            nm = METHODS.get(m, REFS.get(m, f"post-hoc {METHODS[m.split('@')[0]]}, B batch {float(m.split('@')[1]):.0%} class 1" if "@" in m else m))
            pd_ = r.get("minus_runup")
            dg = r.get("diag", {})
            print(f"  {nm:34s} {r['median']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] ({r['min']:.2f}-{r['max']:.2f})"
                  + (f"  vs run-up {pd_['diff']:+.2f} {pd_['call']:5s}" if pd_ else " " * 24)
                  + (f"  B0 {dg['b0_on_A_axis']:+.2f} B1 {dg['b1_on_A_axis']:+.2f} cos {dg['cos']:+.2f}" if dg else ""))
        print("   recall (minus own run-up):", cres["runup"]["recall"])
    print(f"\n{time.time() - t0:.0f}s total; info:", json.dumps(out["info"]))


if __name__ == "__main__":
    main()
