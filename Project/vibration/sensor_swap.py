"""Sensor swap: train the fault detector on one sensor, test it on another sensor of the same machine.

Run:  .venv/Scripts/python.exe Project/vibration/sensor_swap.py
Reads Project/data/features_all.npz (MAFAULDA, through faults / attempts), fh_features.npz (Fraunhofer, through
fh_study) and Project/data/mic_features.npz (MAFAULDA microphone, built from the raw CSVs by this script on first run;
gitignored as *.npz). Writes Project/sensordata.js (window.SENSOR).

The project asks whether a fault detector learns the fault or the quirks of its training data. Each experiment
changes one thing between training and test. This one changes the SENSOR. Accelerometers get moved, remounted or
replaced, and plants put them in different spots on each machine. So: train on sensor i, test on sensor j of the same
machine, same runs' speed range, same session. Does the detector hold? Does each sensor's OWN healthy run-up (a short
healthy recording through the speed range, taken with that sensor) fix it?

PRE-REGISTRATION. Every choice below was written before any classifier was scored, and nothing was changed after the
first scored run. Before writing it I looked at the channel layout and array shapes only (no per-sensor value, no
class mean, no score). A timing run of single jobs, with no accuracy computed, came after.

Sensors
  MAFAULDA (MF)   7: under-hang bearing housing accelerometer axial / radial / tangential (CSV columns 1-3), over-hang
                  housing axial / radial / tangential (4-6), microphone (7). data.py's layout.
  Fraunhofer (FH) 3: Vibration_1, _2, _3. Mey et al. 2020 put the sensors on "both the bearing block and the motor
                  mounting" but do not say which channel is where, so they are "sensor 1, 2, 3" here.
Features (one recipe, fixed): hertz bands, the recipe behind every head-to-head headline. Per sensor, log10 band
  amplitude in 20 bands of 50 Hz, 0-1,000 Hz (features.hz_features / fh_features). Accelerometers from the stored
  features. The microphone has no stored features, so its column 7 is re-read from the raw CSVs and passed through the
  SAME function, features.hz_features; the under-hang axial column is recomputed alongside and must reproduce the
  stored features (check). A sensor's row is (20,); the model always sees 20 numbers, and which sensor made them is
  what changes.
Healthy run-up, per sensor (the same physical recordings, each sensor's own channel; run-up rows are never scored and
  never trained on):
  MF  every other healthy run by speed, 25 of 49 (attempts.REF). Speed: tach shaft_hz.
  FH  development configuration 0, first pass, 161 steps (fh_study.REF). Speed: Measured_RPM / 60.
Splits (only the sensor changes, unless stated)
  within session  2-fold by blocks. Block = 5 consecutive-speed scored runs of one fault-severity folder (MF), or 5
                  consecutive speed steps of one recording, both passes (FH development); blocks alternate between the
                  two folds inside each folder / recording, so both folds span every class, folder and speed. Train
                  on fold k with sensor i, predict fold 1-k with sensor j, pool the two folds' predictions. MF uses
                  every non-run-up run; FH uses every non-run-up development step.
  FH dev -> eval  train on every non-run-up development step with sensor i, test on every evaluation step with sensor
                  j. This changes the session AND the sensor (secondary; the same-sensor diagonal is the
                  session-only cost).
Tasks
  MF imbalance  healthy vs imbalance (6-35 g), zoo's binary models (baselines.py). Chance 0.50.
  MF six-way    healthy, imbalance, horizontal / vertical misalignment, under-hang / over-hang bearing, faults'
                models. Chance 1/6.
  FH detect     configuration 0 vs 1-4, fh_study's models. Chance 0.50.
  FH five-way   configuration 0-4, fh_study's models. Chance 0.20.
Pairs: every ordered pair (i, j), i != j, plus i == j (the same-sensor diagonal). MF categories:
  other housing, same axis (6 pairs); same housing, other axis (12); other housing, other axis (12);
  accelerometer -> microphone (6); microphone -> accelerometer (6). FH: 6 ordered pairs, one category.
Methods. V_s is sensor s's view of the 20 bands; every transform uses only sensor s's own data, then the seven models
  train on sensor i's training rows and predict sensor j's test rows.
  raw            V = X. z-score with sensor i's training rows, applied to sensor j. Needs nothing from j.
  per-sensor z   training rows z-scored with their own statistics, sensor j's test batch with ITS own (unlabeled,
                 label-free; the AdaBN-like fix). Test batch = the scored rows of the test fold (or the eval set).
  CORAL          per-sensor z, then sensor i's rows re-coloured to sensor j's test-batch covariance (Sun et al. 2016,
                 +I; baselines.coral).
  healthy centering   V = X - mean of sensor s's run-up rows (no speed model). z with sensor i's training rows.
  minus own run-up    PRIMARY. V = X - g_s(speed): g_s is sensor s's healthy curve, a Gaussian-weighted local line in
                 log10 speed through s's run-up rows, bandwidth 0.04 decades (every rig's smoother). z with i's rows.
  minus own run-up, scaled   the residual divided by sensor s's run-up leave-one-out residual spread, per band.
  PCA projection, own run-up  SHM (Yan et al. 2005, baselines_shm): standardise with s's run-up mean and spread
                 (ddof 1), remove the top k principal directions of s's run-up (smallest k reaching 90% of its
                 variance). No speed reading.
  run-up + per-sensor z   minus own run-up, then the per-sensor z step.
  References, not transfer:
  same sensor    the diagonal i == j of each method. The CEILING for target j is the same-sensor raw model (what the
                 ordinary detector scores on sensor j when nothing changes); recipe-matched diagonals are reported too.
  target run-up alone   a healthy-only novelty detector on sensor j, no fault labels at all (binary tasks only):
                 score = mean over bands of the squared scaled residual, each band standardised by the run-up's
                 leave-one-out spread; fault if above the 95th percentile of the run-up rows' own leave-one-out
                 scores (cross_machine's detector, unchanged). One detector, not seven.
Models: baselines.py's sets, hyper-parameters as fixed there. MF imbalance zoo.MODELS, MF six-way faults.MODELS,
  FH fh_study.MODELS. Seven from-scratch NumPy models (Assignments/_shared).
Score: balanced accuracy per model, median of the seven, worst-best model.
Bootstrap (by recording block): 2,000 draws resampling blocks within class, every method and pair of a cell on the
  same draws, so differences are paired. Blocks are the fold blocks above (MF folder runs of 5; FH 5 steps x both
  passes of one recording; FH eval the same on the evaluation recordings). 95% percentile intervals.
  Paired calls: "above / below" = the paired interval excludes 0. No multiplicity correction: descriptive.
Summaries, fixed in advance:
  per category: mean over its ordered pairs of the median-of-7, with a block-bootstrap interval of that mean; the
  range over pairs; the swap cost = mean over pairs of (ceiling of target j - method's i -> j).
  "Recovered": a pair whose method score is within 0.05 of target j's ceiling (method >= ceiling - 0.05).
  Primary comparison: minus own run-up against raw (does the run-up fix the swap?) and against the ceiling
  (how much of the gap does it close?), per category, MF imbalance and six-way and FH within-session.
Diagnostics (labels used only here, after scoring, never by a model):
  sensor offset   per pair, mean over bands of |run-up mean of j - run-up mean of i|, decades.
  fault signature per sensor and fault class, the class mean minus the healthy mean of the scored rows (20 bands,
                  decades), raw and minus own run-up. Per pair: cosine between i's and j's signatures and the norm
                  ratio |j| / |i|. If the fault looks the same on both sensors after referencing, a healthy reference
                  can fix the swap; if not, no healthy reference can.
  class axis      binary tasks: where sensor j's class means land on sensor i's class axis (i's healthy at 0, i's
                  fault at 1, in i's z units), raw and minus own run-up.
Seed 6630. BLAS capped at 2 threads per worker, 4 workers.

POST-HOC (added after the first scored run; it re-uses that run's predictions, fits nothing new, and changes no
pre-registered number; stored under "posthoc" and labelled post-hoc wherever it appears)
  pred_share     multi-class cells, raw and minus own run-up: per pair, the share of the target's scored rows
                 predicted as each class (median over the seven models). Asks whether a swapped model reads the new
                 sensor as a particular fault, e.g. a bearing fault on the other housing.
  transverse     MF: the 12 ordered pairs among the four radial / tangential accelerometers (the plane a rotating
                 unbalance force acts in) against the 18 accelerometer pairs that involve an axial sensor.
  matched cost   per category, mean over pairs of (the method's own same-sensor score on j - the method's i -> j):
                 the swap cost against the recipe-matched diagonal instead of the raw ceiling.
  novelty vs swap  binary cells: target run-up alone minus the swapped minus-own-run-up classifier, paired, per
                 category: do the old sensor's fault labels add anything once the new sensor's run-up exists?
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
import attempts as AT                                             # noqa: E402  MF rows, run-up, labels (faults.y)
import faults as FZ                                               # noqa: E402  six-way models
import fh_study as FS                                             # noqa: E402  FH rows, run-up, models
import zoo as ZO                                                  # noqa: E402  binary models

SEED = 6630
BW = 0.04
N_BOOT = 2000
BLOCK = 5
PCA_VAR = 0.90
NOVELTY_Q = 0.95
RECOVER = 0.05
WORKERS = 4
DATA = HERE.parent / "data"
MIC_CACHE = DATA / "mic_features.npz"
ANCHOR = "runup"                                                  # the primary method


# ----------------------------------------------------------------------------- microphone features (one-time)

def build_mic():
    """Column 7 (microphone) of every MAFAULDA CSV -> 20 log10 hertz bands with features.hz_features, the function
    behind the stored accelerometer features. Column 1 is recomputed alongside as a check. Serial, about 2 min."""
    import pandas as pd
    from data import ROOT
    from features import hz_features
    paths = FZ.D["path"].astype(str)
    hz = np.empty((len(paths), 20))                               # (n, 20)
    chk = np.empty(len(paths))                                    # (n,)
    t0 = time.time()
    for k, p in enumerate(paths):
        sig = pd.read_csv(ROOT / p, header=None, dtype=np.float64, engine="c").to_numpy()   # (250000, 8)
        hz[k] = hz_features(sig[:, 7])
        chk[k] = np.abs(hz_features(sig[:, 1]) - FZ.D["hz"][k, :20]).max()
        if k % 200 == 0:
            print(f"  mic {k}/{len(paths)} {time.time() - t0:.0f}s", flush=True)
    np.savez(MIC_CACHE, hz=hz, path=paths, uh_axial_recompute_maxdiff=chk)


if not MIC_CACHE.exists():
    if __name__ != "__main__":
        raise RuntimeError("mic_features.npz missing; run this script directly once to build it")
    print("building", MIC_CACHE, flush=True)
    build_mic()
_MIC = np.load(MIC_CACHE)
assert np.array_equal(_MIC["path"].astype(str), FZ.D["path"].astype(str)), "mic cache rows out of order"


# ----------------------------------------------------------------------------- the healthy curve and friends

def curve(X, s, ref, bw=BW):
    """(n, d) run-up curve of every feature at every row's log10 speed: Gaussian-weighted local line through the
    run-up rows ref (n,) bool, each run-up row left out of its own curve. cross_machine.curve, unchanged algebra:
    per row i, dl_j = s_ref_j - s_i, solve [[S0, S1], [S1, S2]] [a, b] = [T0, T1], S_p = sum w dl^p (+1e-6 on the
    diagonal), T_p = sum w dl^p x; the value is a."""
    ri = np.flatnonzero(ref)                                      # (m,)
    dl = s[ri][None, :] - s[:, None]                              # (n, m)
    W = np.exp(-0.5 * (dl / bw) ** 2)                             # (n, m)
    W[ri, np.arange(len(ri))] = 0.0
    s0, s1, s2 = W.sum(1) + 1e-6, (W * dl).sum(1), (W * dl ** 2).sum(1) + 1e-6   # (n,)
    t0, t1 = W @ X[ri], (W * dl) @ X[ri]                          # (n, d)
    return (s2[:, None] * t0 - s1[:, None] * t1) / (s0 * s2 - s1 ** 2)[:, None]


def zself(A):
    return (A - A.mean(0)) / (A.std(0) + 1e-12)


def mpow(C, p):
    e, V = np.linalg.eigh(C)                                      # (d,) (d, d)
    return (V * np.maximum(e, 1e-12) ** p) @ V.T


def coral(A, B, lam=1.0):
    """baselines.coral: A (na, d) re-coloured to B's covariance, A Cs^-1/2 Ct^1/2, both + lam I."""
    d = A.shape[1]
    Cs = np.cov(A, rowvar=False) + lam * np.eye(d)
    Ct = np.cov(B, rowvar=False) + lam * np.eye(d)
    return A @ mpow(Cs, -0.5) @ mpow(Ct, 0.5)


def pca_basis(Xr):
    """baselines_shm.pca_basis: run-up rows (m, d) -> mean, spread (ddof 1), eigenvectors and eigenvalues of their
    correlation matrix, descending."""
    mu, sd = Xr.mean(0), Xr.std(0, ddof=1) + 1e-12
    Z = (Xr - mu) / sd                                            # (m, d)
    lam, V = np.linalg.eigh(Z.T @ Z / (len(Z) - 1))               # ascending
    o = np.argsort(lam)[::-1]
    return mu, sd, V[:, o], np.maximum(lam[o], 0.0)


def views(X, s, ref):
    """Every per-sensor view of one sensor's (n, 20) bands. -> dict name: (n, 20), novelty score (n,), info."""
    R = X - curve(X, s, ref)                                      # (n, 20) residual, decades
    sd = R[ref].std(0) + 1e-12                                    # (20,) run-up's LOO residual spread
    mu, sg, V, lam = pca_basis(X[ref])
    k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), PCA_VAR - 1e-12) + 1)
    Z = (X - mu) / sg                                             # (n, 20)
    Vk = V[:, :k]                                                 # (20, k)
    out = {"raw": X, "center": X - X[ref].mean(0), "runup": R, "runup_scaled": R / sd, "pca": Z - (Z @ Vk) @ Vk.T}
    zs = out["runup_scaled"] / (out["runup_scaled"][ref].std(0) + 1e-12)
    score = (zs ** 2).mean(1)                                     # (n,) novelty score
    info = {"pca_k": k, "pca_share": round(float(lam[:k].sum() / lam.sum()), 3), "n_runup": int(ref.sum()),
            "runup_mean_level": round(float(X[ref].mean()), 3),
            "runup_loo_spread_mean": round(float(sd.mean()), 4),
            "novelty_threshold": float(np.quantile(score[ref], NOVELTY_Q))}
    return out, score, info


# ----------------------------------------------------------------------------- the two rigs

SENS = {"MF": ["UH axial", "UH radial", "UH tangential", "OH axial", "OH radial", "OH tangential", "microphone"],
        "FH": ["sensor 1", "sensor 2", "sensor 3"]}


def _mf():
    n = AT.n
    X = np.concatenate([FZ.D["hz"].reshape(n, 6, 20), _MIC["hz"][:, None, :]], 1)   # (n, 7, 20)
    folder = np.array([os.path.dirname(p) for p in FZ.D["path"].astype(str)])
    use = AT.USE
    blk = np.empty(n, object)
    for fo in np.unique(folder):
        m = np.flatnonzero((folder == fo) & use)
        q = np.empty(len(m), int)
        q[np.argsort(AT.hz[m], kind="stable")] = np.arange(len(m))   # speed rank among the folder's scored runs
        blk[m] = [f"{fo}#{v // BLOCK}" for v in q]
    blk[~use] = "runup"
    fold = np.full(n, -1)
    fold[use] = [int(b.split("#")[1]) % 2 for b in blk[use]]
    return {"n": n, "X": X, "s": AT.LS, "ref": AT.REF, "block": blk.astype(str), "fold": fold, "y": AT.y,
            "label": np.array(FZ.NAMES)[AT.y]}


def _fh():
    n = FS.n
    X = FS.D["hz"].reshape(n, 3, 20)                              # (n, 3, 20)
    nm = FS.D["name"].astype(str)
    step = np.zeros(n, int)
    for u in np.unique(nm):
        for ps in (1, 2):
            m = np.flatnonzero((nm == u) & (FS.D["pass"] == ps))
            step[m[np.argsort(FS.rpm[m], kind="stable")]] = np.arange(len(m))   # speed rank within the pass
    blk = np.array([f"{u}#{v // BLOCK}" for u, v in zip(nm, step)])
    fold = np.where(FS.REF, -1, (step // BLOCK) % 2)
    return {"n": n, "X": X, "s": np.log10(FS.rpm / 60.0), "ref": FS.REF, "block": blk, "fold": fold, "y": FS.cls,
            "label": np.char.add("config ", FS.cls.astype(str)), "dev": FS.dev, "ev": FS.ev}


RIG = {"MF": _mf(), "FH": _fh()}
VIEW, NOV, INFO = {}, {}, {}
for _r, _R in RIG.items():
    for _k, _nm in enumerate(SENS[_r]):
        VIEW[(_r, _k)], NOV[(_r, _k)], INFO[(_r, _k)] = views(_R["X"][:, _k], _R["s"], _R["ref"])

#        (rig, task, split)
CELLS = [("MF", "imbalance", "within session"), ("MF", "six-way", "within session"),
         ("FH", "detect", "within session"), ("FH", "five-way", "within session"),
         ("FH", "detect", "dev -> eval"), ("FH", "five-way", "dev -> eval")]
PRIMARY = CELLS[:4]
METHODS = {"raw": "raw", "dz": "per-sensor z (test batch)", "coral": "CORAL", "center": "healthy centering",
           "runup": "minus own run-up", "runup_scaled": "minus own run-up, scaled", "pca": "PCA projection, own run-up",
           "runup_dz": "run-up + per-sensor z"}
NEEDS = {"raw": "nothing from the new sensor", "dz": "new sensor's unlabeled test batch",
         "coral": "new sensor's unlabeled test batch", "center": "new sensor's healthy run-up",
         "runup": "new sensor's healthy run-up + speed", "runup_scaled": "new sensor's healthy run-up + speed",
         "pca": "new sensor's healthy run-up", "runup_dz": "new sensor's run-up + speed + unlabeled batch",
         "novelty": "new sensor's healthy run-up + speed, no fault labels at all"}
TARGET_FREE = [m for m in METHODS if m != "coral"]               # one fit per source predicts every target


def cell_info(ci):
    """-> y (n,), list of (train mask, test mask) folds, scored mask (union of test masks), models, chance."""
    rig, task, split = CELLS[ci]
    R = RIG[rig]
    y = R["y"]
    if rig == "MF":
        rows = (y <= 1) if task == "imbalance" else np.ones(R["n"], bool)
        models = ZO.MODELS if task == "imbalance" else FZ.MODELS
        y = y if task == "six-way" else y.astype(int)
    else:
        rows = np.ones(R["n"], bool)
        models = FS.MODELS
        if task == "detect":
            y = (y > 0).astype(int)
    if split == "within session":
        base = rows & (R["fold"] >= 0) & (R["dev"] if rig == "FH" else True)
        folds = [(base & (R["fold"] != k), base & (R["fold"] == k)) for k in (0, 1)]
    else:
        folds = [(rows & R["dev"] & ~R["ref"], rows & R["ev"])]
    scored = np.zeros(R["n"], bool)
    for _, te in folds:
        scored |= te
    return y, folds, scored, models, 1.0 / len(np.unique(y[scored]))


def design(rig, method, i, a, b_list):
    """Training block A (|a|, 20) for source sensor i, and the list of test blocks for each (target j, test rows)."""
    Va = VIEW[(rig, i)]["runup" if method == "runup_dz" else "raw" if method in ("dz", "coral") else method]
    A = Va[a]
    if method in ("dz", "coral", "runup_dz"):
        A = zself(A)
        Bs = [zself(VIEW[(rig, j)]["runup" if method == "runup_dz" else "raw"][b]) for j, b in b_list]
        if method == "coral":
            A = coral(A, Bs[0])                                   # coral jobs carry one target
        return A, Bs
    mu, sd = A.mean(0), A.std(0) + 1e-12                          # sensor i's training rows only
    return (A - mu) / sd, [(VIEW[(rig, j)][method][b] - mu) / sd for j, b in b_list]


def job(key):
    """key = (cell, method, source i, target j or -1 for every target, fold). -> {j: (7, |test fold|) int}."""
    t0 = time.time()
    ci, method, i, j, k = key
    rig = CELLS[ci][0]
    y, folds, _, models, _ = cell_info(ci)
    a, b = folds[k]
    targets = range(len(SENS[rig])) if j < 0 else [j]
    A, Bs = design(rig, method, i, a, [(t, b) for t in targets])
    Bcat = np.concatenate(Bs)                                     # (T * |b|, 20) every target in one predict call
    P = np.stack([np.asarray(m(A, y[a], Bcat)).astype(int) for m in models.values()])   # (7, T * |b|)
    nb = int(b.sum())
    return key, {t: P[:, q * nb:(q + 1) * nb] for q, t in enumerate(targets)}, time.time() - t0


def all_keys():
    keys = []
    for ci, (rig, _, _) in enumerate(CELLS):
        nf = len(cell_info(ci)[1])
        S = len(SENS[rig])
        for k in range(nf):
            for i in range(S):
                keys += [(ci, m, i, -1, k) for m in TARGET_FREE]
                keys += [(ci, "coral", i, j, k) for j in range(S)]
    return keys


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


def boot_medians(P, t, design_):
    """(N_BOOT,) median over models of balanced accuracy on each draw. P (k, m)."""
    hit = (P.T == t[:, None]).astype(float)                       # (m, k)
    acc = np.mean([(W @ (Mem @ hit[ix])) / (W @ Mem.sum(1))[:, None] for ix, W, Mem in design_], 0)   # (B, k)
    return np.median(acc, 1)


def category(rig, i, j):
    if i == j:
        return "same sensor"
    if rig == "FH":
        return "other sensor"
    if SENS["MF"][j] == "microphone":
        return "accelerometer -> microphone"
    if SENS["MF"][i] == "microphone":
        return "microphone -> accelerometer"
    (hi, ai), (hj, aj) = divmod(i, 3), divmod(j, 3)
    if hi != hj:
        return "other housing, same axis" if ai == aj else "other housing, other axis"
    return "same housing, other axis"


CATS = {"MF": ["same sensor", "other housing, same axis", "same housing, other axis", "other housing, other axis",
               "accelerometer -> microphone", "microphone -> accelerometer"],
        "FH": ["same sensor", "other sensor"]}


def ci95(v):
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


def call(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return "above" if lo > 0 else "below" if hi < 0 else "tied"


# ----------------------------------------------------------------------------- diagnostics (after scoring)

def signatures(ci, view):
    """Per sensor: (classes, 20) class mean minus healthy mean on the scored rows, in decades."""
    rig = CELLS[ci][0]
    y, _, sc, _, _ = cell_info(ci)
    cl = [c for c in np.unique(y[sc]) if c != 0]
    out = {}
    for k in range(len(SENS[rig])):
        V = VIEW[(rig, k)][view]
        h = V[sc & (y == 0)].mean(0)
        out[k] = np.stack([V[sc & (y == c)].mean(0) - h for c in cl])
    return out


def diagnostics(ci):
    rig, task, _ = CELLS[ci]
    S = len(SENS[rig])
    y, _, sc, _, _ = cell_info(ci)
    sig = {v: signatures(ci, v) for v in ("raw", "runup")}
    mu = {k: RIG[rig]["X"][RIG[rig]["ref"], k].mean(0) for k in range(S)}
    out = {}
    for i in range(S):
        for j in range(S):
            if i == j:
                continue
            d = {"offset_decades": round(float(np.abs(mu[j] - mu[i]).mean()), 3)}
            for v in ("raw", "runup"):
                a, b = sig[v][i], sig[v][j]                       # (classes, 20)
                cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
                d[f"sig_cos_{v}"] = round(float(cos.mean()), 3)
                d[f"sig_norm_ratio_{v}"] = round(float(np.mean(np.linalg.norm(b, axis=1) / (np.linalg.norm(a, axis=1) + 1e-12))), 3)
                if task in ("imbalance", "detect"):
                    A, B = VIEW[(rig, i)][v][sc], VIEW[(rig, j)][v][sc]
                    m_, s_ = A.mean(0), A.std(0) + 1e-12
                    A, B = (A - m_) / s_, (B - m_) / s_
                    t = y[sc]
                    a0, a1 = A[t == 0].mean(0), A[t == 1].mean(0)
                    dA = a1 - a0
                    pr = lambda w: round(float((w - a0) @ dA / (dA @ dA)), 3)
                    d[f"axis_{v}"] = [pr(B[t == 0].mean(0)), pr(B[t == 1].mean(0))]
            out[f"{i}->{j}"] = d
    per_sensor = {SENS[rig][k]: {"sig_norm_runup": round(float(np.linalg.norm(sig["runup"][k], axis=1).mean()), 3),
                                 "runup_mean_level": INFO[(rig, k)]["runup_mean_level"]} for k in range(S)}
    return out, per_sensor


# ----------------------------------------------------------------------------- checks (before scoring)

def checks():
    out = {}
    # 1. vectorised LOO curve == attempts.healthy_curve's per-row loop (MF, under-hang radial bands)
    X = RIG["MF"]["X"][:, 1]
    c1, c2 = curve(X, AT.LS, AT.REF), AT.healthy_curve(X, AT.REF)
    out["curve_vs_attempts_maxdiff"] = float(np.abs(c1 - c2).max())
    assert out["curve_vs_attempts_maxdiff"] < 1e-8, out
    # 2. ... and == fh_study.healthy_curve on FH non-run-up rows (fh_study has no leave-one-out; run-up rows differ)
    X = RIG["FH"]["X"][:, 0]
    m = ~FS.REF
    out["curve_vs_fh_study_maxdiff"] = float(np.abs(curve(X, FS.LS, FS.REF)[m] - FS.healthy_curve(X, FS.REF)[m]).max())
    assert out["curve_vs_fh_study_maxdiff"] < 1e-8, out
    # 3. the stored accelerometer bands are the per-channel blocks of fh_study / faults' recipes
    assert np.array_equal(RIG["FH"]["X"].reshape(FS.n, -1), FS.RAW["hertz bands"])
    assert np.array_equal(RIG["MF"]["X"][:, :6].reshape(AT.n, -1), FZ.RECIPES["hertz bands"])
    # 4. microphone pipeline: the under-hang axial column recomputed from the CSVs reproduces the stored features
    out["mic_pipeline_uh_axial_maxdiff"] = float(_MIC["uh_axial_recompute_maxdiff"].max())
    assert out["mic_pipeline_uh_axial_maxdiff"] < 1e-9, out
    # 5. PCA basis vs sklearn.decomposition.PCA, a reference oracle only: same axes (up to sign) and variance shares
    from sklearn.decomposition import PCA                         # reference oracle only
    Xr = RIG["MF"]["X"][AT.REF, 4]
    mu, sd, V, lam = pca_basis(Xr)
    sk = PCA().fit((Xr - mu) / sd)
    out["pca_vs_sklearn_axes"] = float(np.abs(np.abs(sk.components_[:5]) - np.abs(V[:, :5].T)).max())
    out["pca_vs_sklearn_share"] = float(np.abs(sk.explained_variance_ratio_ - lam / lam.sum()).max())
    assert out["pca_vs_sklearn_axes"] < 1e-8 and out["pca_vs_sklearn_share"] < 1e-10, out
    # 6. CORAL without +I reproduces the target covariance exactly; matrix sqrt vs scipy (reference oracle only)
    rng = np.random.default_rng(SEED)
    A, B = rng.normal(size=(300, 5)) @ rng.normal(size=(5, 5)), rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
    Ar = coral(A - A.mean(0), B - B.mean(0), lam=0.0)
    out["coral_cov_err"] = float(np.abs(np.cov(Ar, rowvar=False) - np.cov(B, rowvar=False)).max())
    from scipy.linalg import sqrtm                                # reference oracle only
    C = np.cov(B, rowvar=False)
    out["mpow_vs_scipy_sqrtm"] = float(np.abs(mpow(C, 0.5) - np.real(sqrtm(C))).max())
    assert out["coral_cov_err"] < 1e-8 and out["mpow_vs_scipy_sqrtm"] < 1e-8, out
    # 7. toy: two sensors see the same +0.5-decade fault, but sensor 2 reads 1.3 decades higher with a different
    #    speed slope (a gain and transfer-path change). Each sensor minus its own run-up reads the fault at 0.5.
    s = np.linspace(1.0, 1.8, 60)
    x1, x2 = 3.0 * s - 2, 2.2 * s - 0.7
    ref = np.r_[np.ones(60, bool), np.zeros(60, bool)]
    r1 = np.r_[x1, x1 + 0.5][:, None] - curve(np.r_[x1, x1][:, None], np.r_[s, s], ref)
    r2 = np.r_[x2, x2 + 0.5][:, None] - curve(np.r_[x2, x2][:, None], np.r_[s, s], ref)
    out["toy_fault_residual"] = [round(float(np.median(r1[60:])), 4), round(float(np.median(r2[60:])), 4)]
    assert np.allclose(out["toy_fault_residual"], 0.5, atol=1e-3)
    # 8. folds and blocks: every scored row in exactly one test fold; train and test never share a row or a block;
    #    each fold has every class; every block lies inside one folder / recording
    for ci in range(len(CELLS)):
        y, folds, sc, _, _ = cell_info(ci)
        R = RIG[CELLS[ci][0]]
        tot = np.zeros(R["n"], int)
        for a, b in folds:
            assert not (a & b).any() and not (a & R["ref"]).any() and not (b & R["ref"]).any()
            assert not set(R["block"][a]) & set(R["block"][b]) or CELLS[ci][2] != "within session"
            assert set(np.unique(y[a])) == set(np.unique(y[b])) == set(np.unique(y[sc]))
            tot += b
        assert (tot[sc] == 1).all()
    out["folds_blocks"] = "ok"
    # 9. run-up sizes as registered
    assert AT.REF.sum() == 25 and FS.REF.sum() == 161
    return out


# ----------------------------------------------------------------------------- main

def main():
    t0 = time.time()
    chk = checks()
    print("checks:", chk, flush=True)
    keys = all_keys()
    preds = {}
    with Pool(WORKERS) as pool:
        for n_done, (key, P, dt) in enumerate(pool.imap_unordered(job, keys, chunksize=2)):
            preds[key] = P
            if n_done % 50 == 0:
                print(f"  {n_done}/{len(keys)} jobs, {time.time() - t0:.0f}s", flush=True)
    t_fit = time.time() - t0
    print(f"{t_fit:.0f}s predictions ({len(keys)} jobs)", flush=True)

    results, summary, novelty, cells, diag, posthoc = {}, {}, {}, {}, {}, {}
    for ci, (rig, task, split) in enumerate(CELLS):
        ck = f"{rig} {task} | {split}"
        S = len(SENS[rig])
        y, folds, sc, models, chance = cell_info(ci)
        idx = np.flatnonzero(sc)
        t = y[idx]
        pos = {r: q for q, r in enumerate(idx)}
        dsg = boot_design(t, RIG[rig]["block"][idx], ci)
        lab = RIG[rig]["label"][idx]
        # assemble pooled predictions (7, |scored|) per method and pair
        P = {}
        for m in METHODS:
            for i in range(S):
                for j in range(S):
                    M = np.zeros((len(models), len(idx)), int)
                    for k, (_, b) in enumerate(folds):
                        cols = [pos[r] for r in np.flatnonzero(b)]
                        M[:, cols] = preds[(ci, m, i, -1 if m != "coral" else j, k)][j]
                    P[(m, i, j)] = M
        bm, cres = {}, {}
        for (m, i, j), M in P.items():
            accs = [bal(p, t) for p in M]
            bm[(m, i, j)] = boot_medians(M, t, dsg)
            hit = M == t[None, :]
            cres.setdefault(m, {})[f"{i}->{j}"] = {
                "median": round(float(np.median(accs)), 4), "ci": ci95(bm[(m, i, j)]),
                "min": round(float(min(accs)), 4), "max": round(float(max(accs)), 4), "acc": [round(v, 4) for v in accs],
                "recall": {str(l): round(float(np.median(hit[:, lab == l].mean(1))), 3) for l in np.unique(lab)}}
        ceil = {j: (cres["raw"][f"{j}->{j}"]["median"], bm[("raw", j, j)]) for j in range(S)}
        for (m, i, j) in P:
            r = cres[m][f"{i}->{j}"]
            r["cat"] = category(rig, i, j)
            if (m, i, j) != ("raw", i, j):
                r["minus_raw"] = {"diff": round(r["median"] - cres["raw"][f"{i}->{j}"]["median"], 4),
                                  "call": call(bm[(m, i, j)] - bm[("raw", i, j)])}
            r["minus_ceiling"] = {"diff": round(r["median"] - ceil[j][0], 4), "call": call(bm[(m, i, j)] - ceil[j][1])}
            if m != ANCHOR:
                r["minus_runup"] = {"diff": round(r["median"] - cres[ANCHOR][f"{i}->{j}"]["median"], 4),
                                    "call": call(bm[(m, i, j)] - bm[(ANCHOR, i, j)])}
        # novelty detector on the target sensor (binary tasks)
        if task in ("imbalance", "detect"):
            novelty[ck] = {}
            for j in range(S):
                pn = (NOV[(rig, j)][idx] > INFO[(rig, j)]["novelty_threshold"]).astype(int)[None, :]
                bn = boot_medians(pn, t, dsg)
                novelty[ck][SENS[rig][j]] = {"bal": round(bal(pn[0], t), 4), "ci": ci95(bn),
                                             "minus_ceiling": {"diff": round(bal(pn[0], t) - ceil[j][0], 4),
                                                               "call": call(bn - ceil[j][1])},
                                             "recall": {str(l): round(float((pn[0][lab == l] == t[lab == l]).mean()), 3)
                                                        for l in np.unique(lab)}}
        # category summaries
        summ = {}
        for m in METHODS:
            summ[m] = {}
            for cat in CATS[rig]:
                prs = [(i, j) for i in range(S) for j in range(S) if category(rig, i, j) == cat]
                vals = np.array([cres[m][f"{i}->{j}"]["median"] for i, j in prs])
                cvals = np.array([ceil[j][0] for _, j in prs])
                draws = np.mean([bm[(m, i, j)] for i, j in prs], 0)              # (N_BOOT,)
                cdraws = np.mean([ceil[j][1] for _, j in prs], 0)
                rdraws = np.mean([bm[("raw", i, j)] for i, j in prs], 0)
                e = {"mean": round(float(vals.mean()), 4), "ci": ci95(draws), "min": round(float(vals.min()), 4),
                     "max": round(float(vals.max()), 4), "n_pairs": len(prs),
                     "ceiling_mean": round(float(cvals.mean()), 4),
                     "cost": round(float((cvals - vals).mean()), 4), "cost_ci": ci95(cdraws - draws),
                     "recovered": int((vals >= cvals - RECOVER).sum())}
                if m != "raw":
                    e["minus_raw"] = round(float(vals.mean() - np.mean([cres["raw"][f"{i}->{j}"]["median"] for i, j in prs])), 4)
                    e["minus_raw_ci"] = ci95(draws - rdraws)
                    e["pairs_vs_raw"] = {c: sum(cres[m][f"{i}->{j}"]["minus_raw"]["call"] == c for i, j in prs)
                                         for c in ("above", "tied", "below")}
                e["pairs_vs_ceiling"] = {c: sum(cres[m][f"{i}->{j}"]["minus_ceiling"]["call"] == c for i, j in prs)
                                         for c in ("above", "tied", "below")}
                summ[m][cat] = e
        # POST-HOC (see header): re-uses P and bm, fits nothing
        ph = {}
        if task in ("six-way", "five-way"):
            cl = np.unique(t)
            ph["pred_share"] = {m: {f"{i}->{j}": [round(float(np.median((P[(m, i, j)] == c).mean(1))), 3) for c in cl]
                                    for i in range(S) for j in range(S)} for m in ("raw", ANCHOR)}
            ph["classes"] = [str(l) for l in (np.array(FZ.NAMES) if rig == "MF" else [f"config {c}" for c in cl])]
        groups = {c: [(i, j) for i in range(S) for j in range(S) if category(rig, i, j) == c] for c in CATS[rig][1:]}
        if rig == "MF":
            tv = [1, 2, 4, 5]
            groups["transverse plane (radial / tangential)"] = [(i, j) for i in tv for j in tv if i != j]
            groups["involves an axial sensor"] = [(i, j) for i in range(6) for j in range(6) if i != j and (i in (0, 3) or j in (0, 3))]
        ph["groups"] = {}
        for g, prs in groups.items():
            ph["groups"][g] = {}
            for m in METHODS:
                v = np.mean([bm[(m, i, j)] for i, j in prs], 0)
                ph["groups"][g][m] = {
                    "mean": round(float(np.mean([cres[m][f"{i}->{j}"]["median"] for i, j in prs])), 4), "ci": ci95(v),
                    "matched_cost": round(float(np.mean([cres[m][f"{j}->{j}"]["median"] - cres[m][f"{i}->{j}"]["median"]
                                                         for i, j in prs])), 4),
                    "matched_cost_ci": ci95(np.mean([bm[(m, j, j)] for i, j in prs], 0) - v)}
            if task in ("imbalance", "detect"):
                nov = {j: boot_medians((NOV[(rig, j)][idx] > INFO[(rig, j)]["novelty_threshold"]).astype(int)[None, :], t, dsg)
                       for j in range(S)}
                d = np.mean([nov[j] - bm[(ANCHOR, i, j)] for i, j in prs], 0)
                ph["groups"][g]["novelty_minus_swap_runup"] = {
                    "diff": round(float(np.mean([novelty[ck][SENS[rig][j]]["bal"] - cres[ANCHOR][f"{i}->{j}"]["median"]
                                                 for i, j in prs])), 4), "ci": ci95(d), "call": call(d)}
        results[ck], summary[ck] = cres, summ
        posthoc[ck] = ph
        diag[ck] = diagnostics(ci)
        cells[ck] = {"rig": rig, "task": task, "split": split, "chance": round(chance, 4), "n_test": int(len(idx)),
                     "test_by_class": {str(c): int((t == c).sum()) for c in np.unique(t)},
                     "n_train_per_fold": [int(a.sum()) for a, _ in folds], "n_blocks": int(len(np.unique(RIG[rig]["block"][idx]))),
                     "primary": (rig, task, split) in PRIMARY}

    out = {"date": "2026-11-14", "seed": SEED, "bw": BW, "n_boot": N_BOOT, "recover_margin": RECOVER,
           "sensors": SENS, "methods": METHODS, "needs": NEEDS, "categories": CATS, "cells": cells,
           "info": {f"{r} {SENS[r][k]}": v for (r, k), v in INFO.items()}, "checks": chk,
           "results": results, "summary": summary, "novelty": novelty, "posthoc": posthoc,
           "diag": {k: v[0] for k, v in diag.items()}, "diag_sensor": {k: v[1] for k, v in diag.items()},
           "models": {"MF imbalance": list(ZO.MODELS), "MF six-way": list(FZ.MODELS), "FH": list(FS.MODELS)},
           "runtime_s": round(time.time() - t0, 1), "fit_s": round(t_fit, 1), "n_jobs": len(keys)}
    (HERE.parent / "sensordata.js").write_text("window.SENSOR = " + json.dumps(out) + ";\n", encoding="utf-8")

    for ck, summ in summary.items():
        c = cells[ck]
        print(f"\n== {ck}   chance {c['chance']:.2f}  test {c['test_by_class']}  blocks {c['n_blocks']}")
        print(f"   {'method':28s}" + "".join(f"{cat[:26]:>28s}" for cat in CATS[c['rig']]))
        for m in METHODS:
            print(f"   {METHODS[m]:28s}" + "".join(
                f"   {summ[m][cat]['mean']:.2f} [{summ[m][cat]['ci'][0]:.2f},{summ[m][cat]['ci'][1]:.2f}] r{summ[m][cat]['recovered']:>2d}/{summ[m][cat]['n_pairs']:<2d}"
                for cat in CATS[c['rig']]))
        if ck in novelty:
            print("   target run-up alone:", {k: v["bal"] for k, v in novelty[ck].items()})
    print(f"\n{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
