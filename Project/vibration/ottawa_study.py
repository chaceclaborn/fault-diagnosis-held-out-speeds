"""Third rig, first bearing faults: does healthy run-up subtraction carry over from unbalance to bearing defects?

Run:  .venv/Scripts/python.exe Project/vibration/ottawa_study.py
Reads Project/data/ottawa_features.npz (ottawa_features.py). Writes Project/ottawadata.js (window.OTTAWA).

Data: University of Ottawa bearing rig (Huang & Baddour, Data in Brief 2018; Mendeley v43hmbwxpm v2, CC BY 4.0).
60 recordings of 10 s: 5 health states (H, I inner race, O outer race, B ball, C combined) x 4 speed profiles (A up,
B down, C up then down, D down then up) x 3 trials, 10-29 Hz. One row per 16-revolution window; 700 scored windows,
10-14 per recording. Every recording is its own session, and each health state is a different bearing, so a class
is also a set of sessions (the DC control below measures how much that alone is worth).

Tasks
  detect     healthy (H) vs any fault (I, O, B, C). Balanced accuracy, chance 0.50.
  five-way   which health state. Balanced accuracy, chance 0.20.
Recipes
  time stats         log10 RMS, kurtosis, crest
  hertz bands        30 log-spaced bands, 10 Hz - 25 kHz: the raw recipe, no encoder needed
  order spectrum     the order-tracked spectrum: 30 order bands 0.5 - 1,250, peaks at 1x-10x and at the 7 defect
                     orders. Fixes WHERE a fault line sits as speed changes.
  envelope orders    envelope order spectrum in 3 bands: peaks at the 7 defect orders and 1x, plus envelope RMS
  X - run-up         healthy run-up subtraction (attempts.py / fh_study.py): one healthy recording plays the run-up.
                     Each feature's healthy curve against log10 speed is a local line with Gaussian weights
                     (bandwidth 0.04 decades) through that recording's windows, and every row is described by its
                     difference from the curve at its own speed. Targets HOW BIG the vibration gets with speed.
                     The run-up is the healthy profile-A or -B recording (a monotonic sweep) with the widest
                     log10 speed span among the training trials (H-B-2 or H-B-3: profile B, 0.28-0.30 decades,
                     against 0.20-0.28 for profile A and less for C and D, which double back). Its overlapping
                     windows (every 4 revolutions) draw the curve. It is never scored, by any recipe.
  X + run-up         the fair-data control: the raw recipe with the run-up's windows added to training as healthy,
                     so it gets exactly the data the subtraction gets.
  X, detrended       label-free speed detrending: regress each feature on log10 speed over all training rows pooled
                     (every class), subtract the line from train and test. Needs no healthy recording.
  DC offset (control) the accelerometer's mean over the window. No vibration; whatever it separates is the session.
Splits (train -> test). Windows of one recording are never on both sides, except in the first, on purpose.
  shuffled windows (leaky)        stratified 70/30 over windows: what most papers on this data report
  held-out trial                  train on two trials, test on the third, all speeds; 3 folds pooled
  held-out trial, slow -> fast    ... and train on windows at or below the median speed (20.3 Hz), test above it
  held-out trial, fast -> slow    the reverse
  In every held-out-trial fold the run-up comes from the training trials, so the test trial contributes nothing.
Models: the seven from-scratch NumPy models of fh_study.MODELS (Assignments/_shared), hyper-parameters fixed up front,
z-scoring on training rows only. Each cell reports the median of the seven models' balanced accuracy over the pooled
test windows, the min and max model, the per-fold medians, and a 95% bootstrap interval. The bootstrap resamples whole
recordings within each class (windows of one recording are not independent), scoring the seven models on the same
draw, so it is wider than fh_study's row bootstrap. Nothing here is tuned: every setting was fixed before scoring.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import fh_study as FS                                           # noqa: E402  the seven models and bal(), unchanged

SEED = 6630
BW = 0.04
D = np.load(HERE.parent / "data" / "ottawa_features.npz")
n = len(D["cls"])
cls = D["cls"].astype(int)                                      # (n,) 0 H, 1 I, 2 O, 3 B, 4 C
name = D["name"].astype(str)                                    # (n,) recording, e.g. "O-B-3"
trial = D["trial"].astype(int)                                  # (n,) 1-3
speed = D["speed"].astype(float)                                # (n,) Hz, mean over the window
LS = np.log10(speed)
SCORED = D["scored"].astype(bool)                               # (n,) non-overlapping windows; the rest only draw curves
CUT = float(np.median(speed[SCORED]))
STATES = ["H", "I", "O", "B", "C"]
TASKS = {"detect": (cls > 0).astype(int), "five-way": cls}
FAMILIES = {"time stats": D["time"], "hertz bands": D["hz"], "order spectrum": D["order"],
            "envelope orders": D["env"], "DC offset (control)": D["dc"][:, None]}
MAIN = ("hertz bands", "order spectrum", "envelope orders")
RECIPES = (["time stats", *MAIN] + [f"{f} - run-up" for f in MAIN] + [f"{f} + run-up" for f in MAIN]
           + [f"{f}, detrended" for f in MAIN] + ["DC offset (control)"])
TRIALS = (1, 2, 3)
RECS = sorted(set(name))


def span(r):
    """log10 speed range swept by recording r's windows, decades."""
    s = LS[name == r]
    return float(s.max() - s.min())


def pick_runup(trials, rule="widest A/B"):
    """The run-up recording among the healthy recordings of the given trials.
    widest A/B (main): the monotonic sweep (profile A up or B down) covering the most log10 speed."""
    prof = "AB" if "A/B" in rule else "CD"
    pool = [r for r in RECS if r[0] == "H" and r[2] in prof and int(r[-1]) in trials]
    return (max if rule.startswith("widest") else min)(pool, key=span)


def make_folds(split, rule="widest A/B"):
    """-> list of (train (n,), test (n,), run-up recording). Scored windows only; the run-up is out of both sides."""
    if split == "shuffled windows (leaky)":
        ru = pick_runup(TRIALS, rule)
        rng = np.random.default_rng(SEED)
        tr = np.zeros(n, bool)
        for c in range(5):                                      # stratified 70/30 over windows
            idx = np.flatnonzero(SCORED & (name != ru) & (cls == c))
            tr[rng.choice(idx, int(round(0.7 * len(idx))), replace=False)] = True
        return [(tr, SCORED & (name != ru) & ~tr, ru)]
    out = []
    for k in TRIALS:
        ru = pick_runup(set(TRIALS) - {k}, rule)
        tr, te = SCORED & (trial != k) & (name != ru), SCORED & (trial == k)
        if split.endswith("slow -> fast"):
            tr, te = tr & (speed <= CUT), te & (speed > CUT)
        elif split.endswith("fast -> slow"):
            tr, te = tr & (speed > CUT), te & (speed <= CUT)
        out.append((tr, te, ru))
    return out


SPLITS = ["shuffled windows (leaky)", "held-out trial", "held-out trial, slow -> fast", "held-out trial, fast -> slow"]
FOLDS = {s: make_folds(s) for s in SPLITS}


def healthy_curve(X, ref, bw=BW):
    """(n, d) healthy value of every feature at every row's speed: local line in log10 speed, Gaussian weights,
    through the run-up rows ref (n,) bool. fh_study.healthy_curve, vectorised over rows (checked in _check_curve).
    Per row i, with d_j = LS_ref_j - LS_i and weights w_j, solve [[S0, S1], [S1, S2]] [a, b] = [T0, T1] where
    S_p = sum w d^p (+1e-6 on the diagonal), T_p = sum w d^p x; the curve value is the intercept a."""
    Xr, sr = X[ref], LS[ref]                                    # (m, d), (m,)
    dl = sr[None, :] - LS[:, None]                              # (n, m)
    W = np.exp(-0.5 * (dl / bw) ** 2)                           # (n, m)
    s0, s1, s2 = W.sum(1) + 1e-6, (W * dl).sum(1), (W * dl ** 2).sum(1) + 1e-6   # (n,)
    t0, t1 = W @ Xr, (W * dl) @ Xr                              # (n, d)
    return (s2[:, None] * t0 - s1[:, None] * t1) / (s0 * s2 - s1 ** 2)[:, None]  # (n, d)


def _check_curve():
    """The vectorised curve equals the fh_study loop (2x2 solve per row) on real rows."""
    X, ref = D["hz"], name == FOLDS["held-out trial"][0][2]
    fast = healthy_curve(X, ref)
    for i in np.random.default_rng(SEED).choice(n, 25, replace=False):
        w = np.exp(-0.5 * ((LS[ref] - LS[i]) / BW) ** 2)
        P = np.c_[np.ones(ref.sum()), LS[ref] - LS[i]]          # (m, 2)
        PW = P.T * w                                            # (2, m)
        assert np.allclose(np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ X[ref])[0], fast[i], atol=1e-9)


def detrend(X, tr):
    """Label-free: one line per feature against log10 speed through every training row, subtracted everywhere."""
    P = np.c_[np.ones(n), LS]                                   # (n, 2)
    W = np.linalg.lstsq(P[tr], X[tr], rcond=None)[0]            # (2, d)
    return X - P @ W


def family(recipe):
    return recipe.split(" - ")[0].split(" + ")[0].split(", ")[0]


def build(recipe, tr, ref, bw=BW):
    """-> (X (n, d), training rows (n,)) for one fold."""
    X = FAMILIES[family(recipe)]
    if recipe.endswith("- run-up"):
        return X - healthy_curve(X, ref, bw), tr
    if recipe.endswith("+ run-up"):
        return X, tr | ref
    if recipe.endswith(", detrended"):
        return detrend(X, tr), tr
    return X, tr


def fit_predict(X, y, a, b):
    """z-score on training rows, then the seven models -> (7, m) predictions on the test rows."""
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
    A, B = (X[a] - mu) / sd, (X[b] - mu) / sd
    return np.stack([np.asarray(m(A, y[a], B)).astype(int) for m in FS.MODELS.values()])


def job(args):
    task, recipe, split, f = args
    tr, te, ru = FOLDS[split][f]
    X, a = build(recipe, tr, name == ru)
    return args, fit_predict(X, TASKS[task], a, te), np.flatnonzero(te)


#        variation: (run-up rule, bandwidth, run-up rows: all windows or the scored ones only)
ROBUST = {"as reported": ("widest A/B", BW, False),
          "bandwidth 0.02 decades": ("widest A/B", 0.02, False),
          "bandwidth 0.08 decades": ("widest A/B", 0.08, False),
          "narrowest A/B sweep as run-up": ("narrowest A/B", BW, False),
          "widest C/D profile as run-up": ("widest C/D", BW, False),
          "run-up from its 11-13 non-overlapping windows only": ("widest A/B", BW, True)}
ROBUST_SPLITS = ("held-out trial, slow -> fast", "held-out trial, fast -> slow")


def robust_job(args):
    """X - run-up under one variation, held-out-trial speed splits. Training rows exclude that fold's run-up."""
    var, task, fam, split, f = args
    rule, bw, scored_only = ROBUST[var]
    tr, te, ru = make_folds(split, rule)[f]
    ref = (name == ru) & (SCORED if scored_only else True)
    X, a = build(f"{fam} - run-up", tr, ref, bw)
    return args, fit_predict(X, TASKS[task], a, te), np.flatnonzero(te)


def boot(P, t, rec, reps=1000):
    """95% interval of the median-of-7 balanced accuracy. Resamples whole recordings within each class.
    P (7, m) predictions, t (m,) truth, rec (m,) recording of each test window."""
    rng = np.random.default_rng(SEED)
    per = []
    for c in np.unique(t):
        rs = np.unique(rec[t == c])
        cnt = np.array([(rec == r).sum() for r in rs])                                   # (R_c,)
        cor = np.stack([[(p[rec == r] == c).sum() for r in rs] for p in P])             # (7, R_c)
        per.append((cnt, cor))
    meds = np.empty(reps)
    for b in range(reps):
        acc = np.zeros(len(P))
        for cnt, cor in per:
            s = rng.integers(0, len(cnt), len(cnt))
            acc += cor[:, s].sum(1) / cnt[s].sum()
        meds[b] = np.median(acc / len(per))
    return [round(float(v), 4) for v in np.percentile(meds, [2.5, 97.5])]


def cell(parts, task):
    """parts: list of (P (7, m_f), test idx (m_f,)) over folds -> the reported numbers."""
    y = TASKS[task]
    P = np.concatenate([p for p, _ in parts], 1)                # (7, m)
    idx = np.concatenate([i for _, i in parts])                 # (m,)
    t = y[idx]
    accs = [FS.bal(p, t) for p in P]
    rec = {}                                                    # share of each health state classified correctly
    for c in range(5):
        m = cls[idx] == c
        want = (int(c > 0) if task == "detect" else c)
        rec[STATES[c]] = round(float(np.median([(p[m] == want).mean() for p in P])), 4) if m.any() else None
    return {"median": round(float(np.median(accs)), 4), "min": round(min(accs), 4), "max": round(max(accs), 4),
            "acc": dict(zip(FS.MODELS, [round(v, 4) for v in accs])), "ci": boot(P, t, name[idx]),
            "folds": [round(float(np.median([FS.bal(p, y[i]) for p in Pf])), 4) for Pf, i in parts],
            "recall_by_state": rec, "n_test": int(len(idx)), "n_test_recordings": int(len(set(name[idx])))}


def paired(parts_a, parts_b, task, reps=1000):
    """Recipe a minus recipe b on the same test windows: difference of the medians of 7, with a 95% interval from
    one recording bootstrap applied to both (whole recordings resampled within each class)."""
    y = TASKS[task]
    Pa, Pb = (np.concatenate([p for p, _ in parts], 1) for parts in (parts_a, parts_b))   # (7, m) each
    idx = np.concatenate([i for _, i in parts_a])
    assert np.array_equal(idx, np.concatenate([i for _, i in parts_b]))
    t, rec = y[idx], name[idx]
    per = []
    for c in np.unique(t):
        rs = np.unique(rec[t == c])
        cnt = np.array([(rec == r).sum() for r in rs])
        per.append((cnt, *(np.stack([[(p[rec == r] == c).sum() for r in rs] for p in P]) for P in (Pa, Pb))))
    rng = np.random.default_rng(SEED)
    diffs = np.empty(reps)
    for b in range(reps):
        acc_a, acc_b = np.zeros(len(Pa)), np.zeros(len(Pb))
        for cnt, ca, cb in per:
            s = rng.integers(0, len(cnt), len(cnt))
            acc_a += ca[:, s].sum(1) / cnt[s].sum()
            acc_b += cb[:, s].sum(1) / cnt[s].sum()
        diffs[b] = np.median(acc_a / len(per)) - np.median(acc_b / len(per))
    point = np.median([FS.bal(p, t) for p in Pa]) - np.median([FS.bal(p, t) for p in Pb])
    return {"diff": round(float(point), 4), "ci": [round(float(v), 4) for v in np.percentile(diffs, [2.5, 97.5])]}


def auc(s0, s1):
    """P(a faulty window scores above a healthy one), ties counted half."""
    d = np.asarray(s1)[:, None] - np.asarray(s0)[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def physics():
    """The checks behind the claims."""
    ru = pick_runup(TRIALS)
    ref, heal = name == ru, SCORED & (cls == 0) & (name != ru)
    out = {"runup_all": ru}
    H = FAMILIES["hertz bands"][SCORED]
    Z = (H - H.mean(0)) / H.std(0)
    u, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    pc1 = u[:, 0] * s[0]
    out["pc1_var"] = round(float(s[0] ** 2 / (s ** 2).sum()), 3)
    out["pc1_corr_speed"] = round(float(abs(np.corrcoef(pc1, LS[SCORED])[0, 1])), 3)
    out["pc1_corr_fault"] = round(float(abs(np.corrcoef(pc1, cls[SCORED] > 0)[0, 1])), 3)
    g = [pc1[cls[SCORED] == c] for c in range(5)]                 # correlation ratio: share of PC1 variance by state
    out["pc1_eta_state"] = round(float(np.sqrt(sum(len(v) * (v.mean() - pc1.mean()) ** 2 for v in g)
                                               / ((pc1 - pc1.mean()) ** 2).sum())), 3)
    # how much of each feature log10 speed explains, on held-out healthy windows (11 recordings, run-up excluded):
    # raw, and after subtracting the run-up's healthy curve
    r2 = {}
    for f in (*MAIN, "time stats"):
        X = FAMILIES[f]
        res = {}
        for v, Y in (("raw", X), ("minus run-up", X - healthy_curve(X, ref))):
            Yh, sh = Y[heal], LS[heal]
            P = np.c_[np.ones(len(sh)), sh]
            fit = P @ np.linalg.lstsq(P, Yh, rcond=None)[0]
            r2j = 1 - ((Yh - fit) ** 2).sum(0) / ((Yh - Yh.mean(0)) ** 2).sum(0)       # (d,)
            res[v] = {"median_r2": round(float(np.median(r2j)), 3), "share_r2_over_0.5": round(float((r2j > 0.5).mean()), 3),
                      "median_sd": round(float(np.median(Yh.std(0))), 4)}      # spread across healthy windows
        r2[f] = res
    out["speed_r2_healthy"] = r2
    # RMS against speed: log10 RMS = slope * log10 speed + c, per health state (all scored windows of the state)
    rms = FAMILIES["time stats"][:, 0]
    out["rms_slope_vs_speed"] = {STATES[c]: round(float(np.polyfit(LS[SCORED & (cls == c)], rms[SCORED & (cls == c)], 1)[0]), 2)
                                 for c in range(5)}
    out["runup_spans"] = {r: round(span(r), 3) for r in RECS if r[0] == "H"}
    out["dc_by_recording"] = {r: round(float(D["dc"][name == r].mean()), 5) for r in RECS}
    out["speed_range_hz"] = [round(float(speed[SCORED].min()), 2), round(float(speed[SCORED].max()), 2)]
    out["within_window_speed_change"] = round(float(np.median(np.abs(D["speed_last"] - D["speed_first"])[SCORED]
                                                              / speed[SCORED])), 4)
    return out


def detector():
    """No fault data at all: score = mean squared z-distance from the healthy reference (the run-up's mean, or its
    curve at the window's speed), spread from the run-up's own residuals. AUROC, held-out healthy windows against
    each fault state, every scored window outside the run-up."""
    ru = pick_runup(TRIALS)
    ref, use = name == ru, SCORED & (name != ru)
    out = {}
    for f in MAIN:
        X = FAMILIES[f]
        out[f] = {}
        for v, R in (("distance from the healthy mean", X - X[ref].mean(0)), ("minus run-up", X - healthy_curve(X, ref))):
            sc = ((R / (R[ref].std(0) + 1e-9)) ** 2).mean(1)
            out[f][v] = {STATES[c]: round(auc(sc[use & (cls == 0)], sc[use & (cls == c)]), 4) for c in range(1, 5)}
    return out


def main():
    t0 = time.time()
    _check_curve()
    jobs = [(t, r, s, f) for t in TASKS for r in RECIPES for s in SPLITS for f in range(len(FOLDS[s]))]
    rjobs = [(v, t, fam, s, f) for v in ROBUST for t in TASKS for fam in MAIN for s in ROBUST_SPLITS for f in range(3)]
    with Pool(4) as pool:                                       # other experiments share this PC: 4 workers max
        raw = {a: (P, i) for a, P, i in pool.imap_unordered(job, jobs, chunksize=4)}
        print(f"{time.time() - t0:.0f}s main grid", flush=True)
        rraw = {a: (P, i) for a, P, i in pool.imap_unordered(robust_job, rjobs, chunksize=4)}
    print(f"{time.time() - t0:.0f}s robustness", flush=True)
    res = {t: {r: {s: cell([raw[(t, r, s, f)] for f in range(len(FOLDS[s]))], t) for s in SPLITS} for r in RECIPES}
           for t in TASKS}
    rob = {v: {t: {fam: {s: cell([rraw[(v, t, fam, s, f)] for f in range(3)], t) for s in ROBUST_SPLITS}
                   for fam in MAIN} for t in TASKS} for v in ROBUST}
    get = lambda t, r, s: [raw[(t, r, s, f)] for f in range(len(FOLDS[s]))]
    pair = {t: {fam: {s: {other: paired(get(t, f"{fam} - run-up", s), get(t, o, s), t)
                          for other, o in (("raw", fam), ("+ run-up", f"{fam} + run-up"), ("detrended", f"{fam}, detrended"))}
                      for s in SPLITS[1:]} for fam in MAIN} for t in TASKS}
    pair_ot = {t: {s: paired(get(t, "order spectrum - run-up", s), get(t, "hertz bands - run-up", s), t)
                   for s in SPLITS[1:]} for t in TASKS}            # does order tracking add anything on top?
    folds = {s: [{"runup": ru, "runup_span_decades": round(span(ru), 3),
                  "n_train": int(tr.sum()), "n_test": int(te.sum()),
                  "test_inside_runup_range": round(float(((speed[te] >= speed[name == ru].min())
                                                          & (speed[te] <= speed[name == ru].max())).mean()), 3)}
                 for tr, te, ru in FOLDS[s]] for s in SPLITS}
    out = {"cut_hz": round(CUT, 2), "bw": BW, "n_windows": n, "n_scored": int(SCORED.sum()), "states": STATES,
           "models": list(FS.MODELS), "recipes": RECIPES, "splits": SPLITS, "tasks": list(TASKS), "folds": folds,
           "defect_orders": {k: round(float(v), 3) for k, v in zip(D["defect_names"], D["defect_orders"])},
           "window_revs": int(D["revs"]), "physics": physics(), "detector": detector(),
           "results": res, "paired": pair, "paired_order_vs_hertz_minus_runup": pair_ot, "robust": rob,
           "seconds": round(time.time() - t0)}
    (HERE.parent / "ottawadata.js").write_text("window.OTTAWA = " + json.dumps(out) + ";\n", encoding="utf-8")

    print(f"{time.time() - t0:.0f}s, cut at {CUT:.1f} Hz, {SCORED.sum()} scored windows")
    for s in SPLITS:
        print(f"  {s}: " + ", ".join(f"run-up {d['runup']} ({d['runup_span_decades']}), train {d['n_train']}, "
                                    f"test {d['n_test']}, test inside run-up range {d['test_inside_runup_range']}"
                                    for d in folds[s][:3]))
    for t in TASKS:
        print(f"\n== {t}: median of 7 models [95% recording bootstrap]  (min-max model)")
        print(f"{'':30}" + "".join(f"{s[:30]:>34}" for s in SPLITS))
        for r in RECIPES:
            print(f"{r:30}" + "".join(f"{c['median']:>8.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}] ({c['min']:.2f}-{c['max']:.2f})"
                                      for c in (res[t][r][s] for s in SPLITS)))
    print("\nper health state, held-out trial speed splits (median model):")
    for t in TASKS:
        for r in ("hertz bands", "hertz bands - run-up", "order spectrum", "order spectrum - run-up",
                  "envelope orders", "envelope orders - run-up"):
            print(f"  {t:9} {r:28}" + "  ".join(f"{s[-12:]}: {res[t][r][s]['recall_by_state']}" for s in ROBUST_SPLITS))
    print("\npaired: X - run-up minus the comparator, difference of medians of 7 [95% recording bootstrap]")
    for t in TASKS:
        for fam in MAIN:
            print(f"  {t:9} {fam:16}" + "  ".join(
                f"{s[16:] or 'same speeds'}: " + ", ".join(f"vs {o} {pair[t][fam][s][o]['diff']:+.2f} [{pair[t][fam][s][o]['ci'][0]:+.2f},{pair[t][fam][s][o]['ci'][1]:+.2f}]"
                                                         for o in pair[t][fam][s]) for s in SPLITS[1:]))
        print(f"  {t:9} order - run-up vs hertz - run-up: " + "  ".join(
            f"{s[16:] or 'same speeds'} {pair_ot[t][s]['diff']:+.2f} [{pair_ot[t][s]['ci'][0]:+.2f},{pair_ot[t][s]['ci'][1]:+.2f}]" for s in SPLITS[1:]))
    print("\nper-fold medians (test trial 1/2/3), held-out speed splits:")
    for t in TASKS:
        for r in ("hertz bands", "hertz bands - run-up", "hertz bands + run-up", "hertz bands, detrended"):
            print(f"  {t:9} {r:28}" + "  ".join(f"{s[16:]}: {res[t][r][s]['folds']}" for s in ROBUST_SPLITS))
    print("\nrobustness, X - run-up (median of 7):")
    for v in ROBUST:
        print(f"  {v:42}" + "  ".join(f"{t[:6]} {fam[:5]} " + "/".join(f"{rob[v][t][fam][s]['median']:.2f}" for s in ROBUST_SPLITS)
                                      for t in TASKS for fam in MAIN))
    print("\nphysics:", json.dumps({k: v for k, v in out["physics"].items() if k not in ("dc_by_recording",)}))
    print("\ndetector AUROC:", json.dumps(out["detector"]))


if __name__ == "__main__":
    main()
