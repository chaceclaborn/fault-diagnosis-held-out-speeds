"""Second rig, physics: why unbalance severity doesn't travel across recording sessions, and whether 1x vectors fix it.

Run:  .venv/Scripts/python.exe Project/vibration/rotor_physics.py
Reads Project/data/fraunhofer/*.npy (fh_data.py) and, through fh_study, Project/data/fh_features.npz. Writes
Project/data/fh_vectors.npz (a cache of the complex 1x vectors; delete it to re-extract) and Project/physicsdata.js
(window.PHYS). At most four worker processes.

The question. Five-way severity, development -> evaluation, tops out at 0.62 (fh_study, hertz bands). Configuration 1
in the evaluation set has the 1x of healthy; in development it has 2.5x healthy. The rig was "completely dismantled and
reassembled" between the two sets (Mey et al. 2020). Hypothesis: the added unbalance adds as a vector to the rotor's
own residual unbalance, at whatever angle the disc went back on, so |1x| ranks severity differently in each session.

Part 1, Measured_RPM. Does it hold a once-per-revolution pulse that could serve as a phase reference? It is checked
for how often it changes and whether the change instants follow the rotor or the sample clock.

Part 2, complex 1x vectors. Each 20 s step is cut as in fh_features (first 2 s and last 1 s dropped), into 4 s Hann
windows with 50% overlap. The shaft frequency f1 comes from the vibration itself: the peak of the summed power of the
three channels within +-1.5 Hz of Measured_RPM/60, on a zero-padded spectrum of the whole step, refined by a parabola
on log power. Each window gives X (3,), the amplitude-correct DFT at f1. Its phase is arbitrary (no keyphasor) but
common to the three channels, so the cross-spectral matrix G = mean_w X X^H (3, 3) is meaningful. A_k = sqrt(G_kk),
R_k = G_k1 / G_11 (channel k over channel 1, the H1 estimate), V_k = G_k1 / sqrt(G_11) (channel k's 1x vector with
channel 1's phase set to zero).

Part 3, identification from the healthy development run-up (fh_study.REF, 161 steps, channel 1).
  Jeffcott (Laval) rotor, one plane, isotropic:  M z'' + C z' + K z = U W^2 e^{iWt},  U = m e (g*mm, complex).
  Steady state z = (U/M) W^2 / (Wn^2 - W^2 + 2i zeta Wn W) e^{iWt};  accelerometer a = -W^2 z, so
      |a1x|(f) = g |U| f^n / sqrt((fn^2 - f^2)^2 + (2 zeta fn f)^2),   n = 4 in theory.
  Below resonance |a| ~ f^4, far above it ~ f^2. Fitted in log amplitude by Levenberg-Marquardt with the analytic
  Jacobian (checked by central differences; scipy.optimize.least_squares is a labelled reference oracle only).
  Fits: n = 4 over all speeds; n free over all speeds; n = 4 over 1,250-1,750 RPM (the main resonance); a three-mode
  modal sum f^4 |sum_m c_m / (fm^2 - f^2 + 2i zeta_m fm f)| for the whole curve. Then the power-law slope a straight
  line in log-log would report over the development (630-2,330) and evaluation (1,050-1,950) windows, for the data
  and for each model. The same local fit is repeated on all ten recordings.
  Residual unbalance. With one plane, |X_c| / |X_0| = |U_r e^{i phi} + U_c| / U_r = |e^{i phi} + U_c/U_r| at every
  speed: the mounting angle phi sets it, the speed doesn't. The observed ratio (median, 1,400-1,600 RPM, channel 1,
  each set against its own healthy recording) for the 8 unbalanced recordings gives a likelihood for U_r with phi
  uniform; the maximum, a 95% likelihood interval, the implied phi of each recording, and a leave-one-out check.

Part 4, simulation. The Jeffcott above with the fitted fn, zeta, gain and U_r. Each recording draws its own mounting
  angle, uniform. Reported: (a) how often magnitude misranks the five levels in one session, swaps them between two
  sessions, or puts configuration 1 within 15% of healthy; (b) a configuration-1-looks-healthy case; (c) a classifier
  trained on one simulated session and tested on another: nearest class mean (5,000 draws) and the seven fh_study
  models (100 draws), on raw [log speed, log |1x|] and on |1x| minus the healthy run-up; (d) the best any
  session-independent rule on |1x| can do (Bayes, angles uniform); (e) what a keyphasor would buy (|vector change|);
  (f) identifiability: with one plane, the channel ratio X_k/X_1 = H_k/H_1 cannot see the unbalance at all; with a
  second 1x source it can, but it moves with the mounting angle too (illustrative two-mode, two-source model).

Part 5, the vector features on the real data, fh_study protocol (same splits, seven models, score(), healthy run-up
  REF never scored). Defined before any evaluation number was seen:
    1x magnitude - run-up        log10 A_k minus its healthy curve, k = 1..3 (3)
    (a) 1x channel ratios        log10 |R_k|, cos and sin of arg R_k, k = 2, 3 (6)
    (a) 1x channel ratios - run-up   the same on R_k / R_k,healthy(speed) (6); R's healthy curve smooths Re and Im
    (b) 1x vectors - healthy run-up  (V_k - V_k,healthy(speed)) / |V_1,healthy(speed)|: Re for k = 1..3, Im for
        k = 2, 3 (5); influence-coefficient style, in channel 1's phase frame
    and each of (a), (b) appended to hertz bands and to hertz bands - run-up. Baselines re-scored to check the
    pipeline reproduces fhdata.js (five-way dev -> eval 0.62, detect dev slow -> eval fast 0.96).
    The healthy value of a 1x feature at a step's speed is linear interpolation in ln f1 through the run-up steps, not
    fh_study's Gaussian kernel: the kernel (0.04 decades, about +-10% in speed) is wider than the resonance (half-power
    bandwidth about 0.03 decades) and flattens it. This was fixed from the run-up alone, before any evaluation score of
    these features existed; the kernel versions of (a) - run-up and (b) are scored too, as a check.
  Diagnostics: is R_2 the same for every recording at the same speed (one plane says it must be)? Is |X_c|/|X_0| flat
  across speed (one plane says it must be)?
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from math import erf
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import fh_data as F                                              # noqa: E402
import fh_features as FF                                         # noqa: E402
import fh_study as S                                             # noqa: E402

SEED = 6630
WORKERS = 4
FS = F.FS
WIN, HOP = 4 * FS, 2 * FS                                        # 4 s Hann windows, 50% overlap
NPAD = 2 ** 18                                                   # zero padding for the f1 search (0.016 Hz bins)
VEC = HERE.parent / "data" / "fh_vectors.npz"
OUT = HERE.parent / "physicsdata.js"
U_GMM = np.array(F.UNBALANCE_GMM)                                # (5,) 0, 45.9, 60.7, 75.5, 152.1 g*mm
DEV_WIN, EVAL_WIN = (630.0, 2330.0), (1050.0, 1950.0)
BAND = (1400.0, 1600.0)
_w = np.hanning(WIN)
_t = np.arange(WIN) / FS


# ----------------------------------------------------------------------------------------------- part 1, Measured_RPM
def rpm_check_one(name):
    a = F.load(name)
    r = np.asarray(a[:, 1])                                      # (N,) float32
    d = np.flatnonzero(np.diff(r) != 0) + 1                      # first sample of each new reading
    iv = np.diff(d)
    f1 = []
    for s, e, V, p in FF.steps(a)[::20]:                         # shaft frequency at a few steps, for revs per update
        f1.append(float(np.median(a[s:e, 1])) / 60.0)
    return name, {"n_samples": int(len(r)), "n_changes": int(len(d)),
                  "share_intervals_multiple_of_4096": round(float(np.mean(iv % FS == 0)), 4),
                  "n_changes_off_grid": int(np.sum(d % FS != FS - 1)),
                  "change_index_mod_4096": sorted({int(x) for x in np.unique(d % FS)}),
                  "median_interval_s": float(np.median(iv) / FS),
                  "revs_per_update_range": [round(min(f1), 1), round(max(f1), 1)]}


# ------------------------------------------------------------------------------------------- part 2, complex 1x vectors
def tone(x, f):
    """x (WIN, 3), f Hz -> (3,) complex amplitude at f: Hann, amplitude-correct, phase at the window start."""
    e = np.exp(-2j * np.pi * f * _t) * _w                        # (WIN,)
    return 2.0 * (e @ x) / _w.sum()                              # (3,)


def vectors_one(name):
    a = F.load(name)
    f_pad = np.fft.rfftfreq(NPAD, 1.0 / FS)
    f_win = np.fft.rfftfreq(WIN, 1.0 / FS)
    rows = []
    for s, e, V, p in FF.steps(a):
        seg = np.asarray(a[s + FF.SKIP:e - FF.TAIL]).astype(float)   # (m, 5)
        x = seg[:, 2:5] - seg[:, 2:5].mean(0)                        # (m, 3)
        rpm = float(np.median(seg[:, 1]))
        X = np.fft.rfft(x * np.hanning(len(x))[:, None], n=NPAD, axis=0)
        m = (f_pad > rpm / 60 - 1.5) & (f_pad < rpm / 60 + 1.5)
        P = (np.abs(X[m]) ** 2).sum(1)                               # summed power of the three channels
        i = int(P.argmax())
        d = 0.0
        if 0 < i < len(P) - 1:                                       # parabola through log power at the peak
            la, lb, lc = np.log(P[i - 1:i + 2])
            d = 0.5 * (la - lc) / (la - 2 * lb + lc)
        f1 = float(f_pad[m][i] + d * (f_pad[1] - f_pad[0]))
        nw = (len(x) - WIN) // HOP + 1
        wins = [x[k * HOP:k * HOP + WIN] for k in range(nw)]
        X1 = np.stack([tone(w, f1) for w in wins])                   # (nw, 3)
        X2 = np.stack([tone(w, 2 * f1) for w in wins])               # (nw, 3)
        fl = []
        for w in wins:                                               # spectral floor 0.6-2.0 Hz either side of 1x
            Aw = 2 * np.abs(np.fft.rfft(w * _w[:, None], axis=0)) / _w.sum()
            mm = (np.abs(f_win - f1) > 0.6) & (np.abs(f_win - f1) < 2.0)
            fl.append(np.median(Aw[mm], 0))
        rows.append(dict(name=name, V=V, pass_=p, f1=f1, nw=nw,
                         G1=np.einsum("wi,wj->ij", X1, X1.conj()) / nw,     # (3, 3) Hermitian
                         A2=np.sqrt((np.abs(X2) ** 2).mean(0)),             # (3,)
                         floor=np.mean(fl, 0)))                             # (3,)
    return rows


def vectors():
    if VEC.exists():
        z = np.load(VEC)
        if len(z["f1"]) == S.n and (z["name"] == S.D["name"]).all():
            return {k: z[k] for k in z.files}
    with Pool(WORKERS) as pool:
        rows = [r for part in pool.map(vectors_one, F.NAMES) for r in part]
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    cols["pass"] = cols.pop("pass_")
    assert (cols["name"] == S.D["name"]).all() and np.allclose(cols["V"], S.D["V"]) and (cols["pass"] == S.D["pass"]).all()
    np.savez(VEC, **cols)
    return cols


# ------------------------------------------------------------------------------------------- part 3, identification
def logD(th, f):
    """ln of the squared denominator, D = (fn^2 - f^2)^2 + (2 zeta fn f)^2.  f (m,) -> (m,)"""
    fn, z = th[1], th[2]
    return np.log((fn ** 2 - f ** 2) ** 2 + (2 * z * fn * f) ** 2)


def jeff(th, f):
    """ln |a1x| of the one-plane Jeffcott. th = (ln g, fn [Hz], zeta[, n]); n = 4 if absent.  f (m,) -> (m,)"""
    n = th[3] if len(th) > 3 else 4.0
    return th[0] + n * np.log(f) - 0.5 * logD(th, f)


def jeff_jac(th, f):
    """d jeff / d th, analytic.  (m, p).  With D as above:
       d/d ln g = 1;  d/d fn = -(2 fn (fn^2 - f^2) + 4 zeta^2 fn f^2) / D;  d/d zeta = -4 zeta fn^2 f^2 / D;  d/d n = ln f"""
    fn, z = th[1], th[2]
    D = (fn ** 2 - f ** 2) ** 2 + (2 * z * fn * f) ** 2
    cols = [np.ones_like(f), -(2 * fn * (fn ** 2 - f ** 2) + 4 * z ** 2 * fn * f ** 2) / D, -(4 * z * fn ** 2 * f ** 2) / D]
    if len(th) > 3:
        cols.append(np.log(f))
    return np.stack(cols, 1)


def numjac(res, th, eps=1e-6):
    """Central differences of a residual function.  (m, p)"""
    return np.stack([(res(th + eps * e) - res(th - eps * e)) / (2 * eps) for e in np.eye(len(th))], 1)


def runup_interp(Y, f, ref):
    """Healthy value of Y at every row's speed: linear interpolation in ln f1 through the run-up rows `ref`, sorted
    by speed (clamped at the ends). Y (n,) or (n, d), real or complex (Re and Im separately). Used instead of
    fh_study.healthy_curve for the 1x features: its Gaussian kernel (sigma 0.04 decades, about +-10% in speed) is
    wider than the resonance (half-power bandwidth 2 zeta, about 0.03 decades), so it flattens the peak."""
    Y = np.asarray(Y)
    flat = Y.ndim == 1
    Y2 = Y.reshape(len(Y), -1)
    o = np.flatnonzero(ref)[np.argsort(f[ref])]
    x, xq = np.log(f[o]), np.log(f)
    cols = []
    for j in range(Y2.shape[1]):
        yj = Y2[o, j]
        v = np.interp(xq, x, yj.real)
        if np.iscomplexobj(Y2):
            v = v + 1j * np.interp(xq, x, yj.imag)
        cols.append(v)
    out = np.stack(cols, 1)
    return out[:, 0] if flat else out


def lm(res, jac, th, iters=300):
    """Levenberg-Marquardt on 0.5 * sum res^2. Returns (theta, residuals)."""
    th = np.asarray(th, float)
    r, lam = res(th), 1e-3
    for _ in range(iters):
        J = jac(th)                                              # (m, p)
        H, g = J.T @ J, J.T @ r                                  # (p, p), (p,)
        while True:
            step = -np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * np.eye(len(th)), g)
            r2 = res(th + step)
            if np.all(np.isfinite(r2)) and (r2 ** 2).sum() < (r ** 2).sum():
                th, r, lam = th + step, r2, lam / 3
                break
            lam *= 4
            if lam > 1e12:
                return th, r
        if np.abs(step).max() < 1e-11:
            break
    return th, r


def fit_jeff(f, y, free_n=False, starts=np.arange(11.0, 40.0, 1.0)):
    """Multi-start fit of jeff to log amplitudes y (m,) at f (m,) Hz. Returns dict."""
    best = None
    for fn0 in starts:
        for z0 in (0.02, 0.05, 0.1):
            th0 = [0.0, fn0, z0] + ([4.0] if free_n else [])
            th0[0] = float(np.median(y - jeff(np.array(th0), f)))
            th, r = lm(lambda t: jeff(t, f) - y, lambda t: jeff_jac(t, f), th0)
            if best is None or (r ** 2).sum() < best[1]:
                best = (th, float((r ** 2).sum()))
    th = best[0].copy()
    th[2] = abs(th[2])
    out = {"ln_g": float(th[0]), "fn_hz": float(th[1]), "fn_rpm": float(th[1] * 60), "zeta": float(th[2]),
           "n": float(th[3]) if free_n else 4.0, "r2_log": float(1 - best[1] / ((y - y.mean()) ** 2).sum()),
           "rms_log10": float(np.sqrt(best[1] / len(y)) / np.log(10)), "theta": th.tolist()}
    return out


def modal(th, f):
    """ln |a1x| of a modal sum: f^4 |sum_m c_m / (fm^2 - f^2 + 2i zeta_m fm f)|, fm in 10-40 Hz, zeta in 0.005-0.3.
    th (3M,) = (c_m, logit fm, logit zeta) per mode."""
    s = np.zeros(len(f), complex)
    for k in range(len(th) // 3):
        c, p, q = th[3 * k:3 * k + 3]
        fm = 10 + 30 / (1 + np.exp(-p))
        z = 0.005 + 0.295 / (1 + np.exp(-q))
        s = s + c / (fm ** 2 - f ** 2 + 2j * z * fm * f)
    return 4 * np.log(f) + np.log(np.abs(s) + 1e-300)


def modal_params(th):
    return [{"c": float(th[3 * k]), "fn_hz": float(10 + 30 / (1 + np.exp(-th[3 * k + 1]))),
             "zeta": float(0.005 + 0.295 / (1 + np.exp(-th[3 * k + 2])))} for k in range(len(th) // 3)]


def fit_modal(f, y, modes=3, starts=150):
    rng = np.random.default_rng(SEED)
    best = None
    scale = float(np.exp(np.median(y - 4 * np.log(f))))          # rough size of c / (fn^2 ...)
    for _ in range(starts):
        th0 = []
        for fm in np.sort(rng.uniform(11, 39, modes)):
            z0 = rng.uniform(0.01, 0.1)
            th0 += [rng.choice([-1, 1]) * scale * rng.uniform(50, 500), np.log((fm - 10) / (40 - fm)),
                    np.log((z0 - 0.005) / (0.3 - z0))]
        res = lambda t: modal(t, f) - y                          # noqa: E731
        try:
            th, r = lm(res, lambda t: numjac(res, t), np.array(th0), iters=200)
        except np.linalg.LinAlgError:
            continue
        if np.all(np.isfinite(r)) and (best is None or (r ** 2).sum() < best[1]):
            best = (th, float((r ** 2).sum()))
    th = best[0]
    return {"modes": modal_params(th), "r2_log": float(1 - best[1] / ((y - y.mean()) ** 2).sum()),
            "rms_log10": float(np.sqrt(best[1] / len(y)) / np.log(10)), "theta": th.tolist()}


def chord(f, y, lo, hi):
    """Slope of a straight line through (ln f, ln |a|) for f*60 in [lo, hi]: the 'speed exponent' a power law reports."""
    m = (f * 60 >= lo) & (f * 60 <= hi)
    return float(np.polyfit(np.log(f[m]), y[m], 1)[0])


def lik_ratio(x, u, sigma, phi):
    """p(x | u) for x = ln(|X_c|/|X_0|) observed, u = U_c/U_r, mounting angle uniform, Gaussian noise sigma.
    x (k,), u (k,) -> (k,).  ln|e^{i phi} + u| over a phi grid (P,)."""
    mu = 0.5 * np.log(1 + u[:, None] ** 2 + 2 * u[:, None] * np.cos(phi[None, :]))       # (k, P)
    return np.exp(-0.5 * ((x[:, None] - mu) / sigma) ** 2).mean(1) / (sigma * np.sqrt(2 * np.pi))


def residual_mle(x, uc, sigma):
    """Profile likelihood of U_r (g*mm) from observed log ratios x (k,) of recordings with added unbalance uc (k,)."""
    grid = np.exp(np.linspace(np.log(3), np.log(400), 600))     # (G,)
    phi = np.linspace(0, np.pi, 3601)                            # cos is symmetric: [0, pi] covers it
    ll = np.array([np.log(lik_ratio(x, uc / Ur, sigma, phi) + 1e-300).sum() for Ur in grid])   # (G,)
    i = int(ll.argmax())
    inside = grid[ll >= ll[i] - 1.92]                            # 95% likelihood-ratio interval
    return grid, ll, float(grid[i]), [float(inside.min()), float(inside.max())]


def identification(Vc):
    A = np.sqrt(np.real(np.einsum("nii->ni", Vc["G1"])))         # (n, 3) 1x amplitude, g
    f = Vc["f1"]                                                 # (n,) Hz
    nm, ps = S.D["name"], S.D["pass"]
    ref = S.REF
    o = np.argsort(f[ref])
    fr, Ar = f[ref][o], A[ref][o]                                # healthy run-up, sorted by speed
    out = {"note": "fits are on the healthy development run-up (0D, pass 1), log amplitude, channel 1 unless named"}
    # gradient check of the analytic Jacobian, n fixed and n free
    y1 = np.log(Ar[:, 0])
    errs = []
    for th in (np.array([-3.0, 24.0, 0.04]), np.array([-2.0, 23.0, 0.07, 3.7])):
        Ja, Jn = jeff_jac(th, fr), numjac(lambda t: jeff(t, fr) - y1, th)
        errs.append(float((np.abs(Ja - Jn) / np.maximum(1e-8, np.abs(Ja) + np.abs(Jn))).max()))
    out["jacobian_check_max_rel_err"] = max(errs)
    fits = {}
    for ch in range(3):
        y = np.log(Ar[:, ch])
        lo = (fr * 60 > 1250) & (fr * 60 < 1750)
        fits[f"ch{ch + 1}"] = {"global_n4": fit_jeff(fr, y), "global_nfree": fit_jeff(fr, y, free_n=True),
                               "local_n4_1250_1750": fit_jeff(fr[lo], y[lo], starts=np.arange(20.0, 30.0, 0.5))}
    out["fits"] = fits
    # scipy as a reference oracle only: same model and data, does it land on the same local optimum?
    from scipy.optimize import least_squares                     # oracle, not part of the method
    for key, kw in (("global_n4", {}), ("global_nfree", {"free_n": True})):
        th = np.array(fits["ch1"][key]["theta"])
        ref_fit = least_squares(lambda t: jeff(t, fr) - y1, th * (1 + 0.02), method="lm", xtol=1e-14, ftol=1e-14)
        out[f"oracle_scipy_{key}"] = {"theta_scipy": ref_fit.x.tolist(), "max_abs_diff": float(np.abs(np.abs(ref_fit.x) - np.abs(th)).max())}
    md = fit_modal(fr, y1)
    out["modal3_ch1"] = md
    # chord slopes ("speed exponents") of the data and of each model, over the two windows
    fg = np.exp(np.linspace(np.log(DEV_WIN[0] / 60), np.log(DEV_WIN[1] / 60), 400))           # (400,) Hz
    slopes = {"data_0D_pass1": {w: chord(fr, y1, *rng) for w, rng in (("dev", DEV_WIN), ("eval", EVAL_WIN))}}
    for key in ("global_n4", "global_nfree", "local_n4_1250_1750"):
        yy = jeff(np.array(fits["ch1"][key]["theta"]), fg)
        slopes[key] = {w: chord(fg, yy, *rng) for w, rng in (("dev", DEV_WIN), ("eval", EVAL_WIN))}
    slopes["modal3"] = {w: chord(fg, modal(np.array(md["theta"]), fg), *rng) for w, rng in (("dev", DEV_WIN), ("eval", EVAL_WIN))}
    th = np.array(fits["ch1"]["local_n4_1250_1750"]["theta"])
    local = 4 - 0.5 * np.gradient(logD(th, fg), np.log(fg))      # d ln|a| / d ln f of the Jeffcott
    slopes["jeffcott_local_slope_range"] = {"below_0.8fn": [float(local[fg < 0.8 * th[1]].min()), float(local[fg < 0.8 * th[1]].max())],
                                            "above_1.3fn": [float(local[fg > 1.3 * th[1]].min()), float(local[fg > 1.3 * th[1]].max())]}
    rec = {}
    for name in F.NAMES:                                         # every recording, both passes: data chord + local fit
        m = nm == name
        oo = np.argsort(f[m])
        ff, yy = f[m][oo], np.log(A[m][oo][:, 0])
        lo = (ff * 60 > 1250) & (ff * 60 < 1750)
        lf = fit_jeff(ff[lo], yy[lo], starts=np.arange(20.0, 30.0, 0.5))
        rec[name] = {"slope_own_range": chord(ff, yy, 0, 1e9), "slope_eval_window": chord(ff, yy, *EVAL_WIN),
                     "local_fn_rpm": lf["fn_rpm"], "local_zeta": lf["zeta"], "local_r2": lf["r2_log"]}
    slopes["by_recording"] = rec
    out["slopes"] = slopes
    out["curves"] = {"f_hz": fg.tolist(),
                     "global_n4": np.exp(jeff(np.array(fits["ch1"]["global_n4"]["theta"]), fg)).tolist(),
                     "local_n4": np.exp(jeff(th, fg)).tolist(),
                     "modal3": np.exp(modal(np.array(md["theta"]), fg)).tolist()}
    m0e = nm == "0E"
    out["points"] = {"runup_f_hz": fr.tolist(), "runup_a1": Ar[:, 0].tolist(),
                     "0E_f_hz": f[m0e].tolist(), "0E_a1": A[m0e][:, 0].tolist()}
    # residual unbalance from the across-session spread of |X_c| / |X_0|, 1,400-1,600 RPM, channel 1
    lnA = np.log(A[:, [0]])                                      # (n, 1)
    ratio = np.full(S.n, np.nan)
    for st in "DE":
        refs = (nm == f"0{st}") & (ps == 1)
        hc = runup_interp(lnA[:, 0], f, refs)
        m = S.D["set"] == st
        ratio[m] = (lnA[:, 0] - hc)[m]
    band = (f * 60 > BAND[0]) & (f * 60 < BAND[1])
    obs, uc, names, dev_from_median = [], [], [], []
    for name in F.NAMES:
        c = int(name[0])
        m = (nm == name) & band
        med = float(np.median(ratio[m]))
        if c == 0:
            continue
        obs.append(med)
        uc.append(U_GMM[c])
        names.append(name)
        dev_from_median.append(ratio[m] - med)
    obs, uc = np.array(obs), np.array(uc)
    dv = np.concatenate(dev_from_median)
    sigma = float(1.4826 * np.median(np.abs(dv)))               # robust spread of steps about their recording's median
    grid, ll, Ur, ci = residual_mle(obs, uc, sigma)
    rho = np.exp(obs)
    cosphi = (rho ** 2 - 1 - (uc / Ur) ** 2) / (2 * uc / Ur)
    phi = np.degrees(np.arccos(np.clip(cosphi, -1, 1)))
    phi_grid = np.linspace(0, np.pi, 3601)
    pit = []
    for i in range(len(obs)):                                    # leave one recording out, refit, where does it fall?
        keep = np.arange(len(obs)) != i
        _, _, Ur_i, _ = residual_mle(obs[keep], uc[keep], sigma)
        mu = 0.5 * np.log(1 + (uc[i] / Ur_i) ** 2 + 2 * (uc[i] / Ur_i) * np.cos(phi_grid))
        pit.append(float(np.mean([0.5 * (1 + erf((obs[i] - m_) / (sigma * np.sqrt(2)))) for m_ in mu])))
    healthy_DE = float(np.median(lnA[(nm == "0E") & band, 0]) - np.median(lnA[(nm == "0D") & band, 0]))
    out["residual"] = {"band_rpm": list(BAND), "sigma_ln": sigma, "U_r_gmm": Ur, "U_r_ci95_gmm": ci,
                       "U_r_over_U1": Ur / U_GMM[1],
                       "by_recording": {n_: {"ratio": float(r_), "U_added_gmm": float(u_), "cos_phi": float(c_),
                                             "phi_deg": float(p_), "feasible": bool(abs(c_) <= 1), "loo_pit": float(t_)}
                                        for n_, r_, u_, c_, p_, t_ in zip(names, rho, uc, cosphi, phi, pit)},
                       "loglik_curve": {"U_r": grid[::6].tolist(), "ll": (ll[::6] - ll.max()).tolist()},
                       "healthy_E_over_D_ln": healthy_DE,
                       "gain_per_gmm": float(np.exp(fits["ch1"]["local_n4_1250_1750"]["ln_g"]) / Ur)}
    # pass-to-pass repeatability: the measurement noise of one step's ln |1x|
    d = []
    for name in F.NAMES:
        m1, m2 = (nm == name) & (ps == 1), (nm == name) & (ps == 2)
        v1, v2 = S.D["V"][m1], S.D["V"][m2]
        common = np.intersect1d(v1, v2)
        a1 = {v: x for v, x in zip(v1, lnA[m1, 0])}
        a2 = {v: x for v, x in zip(v2, lnA[m2, 0])}
        d += [a2[v] - a1[v] for v in common]
    d = np.array(d)
    out["pass_to_pass_sigma_ln"] = float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
    # does 2x carry its own rotor-fixed phase? only if it doesn't just follow 1x
    lA2 = np.log(Vc["A2"][:, 0])
    rows = band & ~S.REF
    by = {nm_: (float(np.median(lnA[(nm == nm_) & band, 0])), float(np.median(lA2[(nm == nm_) & band]))) for nm_ in F.NAMES}
    xs, ys = np.array([v[0] for v in by.values()]), np.array([v[1] for v in by.values()])
    out["two_x_vs_one_x"] = {"slope_ln2x_on_ln1x_across_recordings": float(np.polyfit(xs, ys, 1)[0]),
                             "corr": float(np.corrcoef(xs, ys)[0, 1]),
                             "median_2x_over_1x": float(np.exp(np.median(lA2[rows] - lnA[rows, 0])))}
    out["snr_1x_over_floor"] = {"p1": np.percentile(A / Vc["floor"], 1, axis=0).round(1).tolist(),
                                "median": np.median(A / Vc["floor"], 0).round(1).tolist()}
    return out


# ----------------------------------------------------------------------------------------------- part 4, simulation
def sim_rho(u, phi):
    """|e^{i phi} + u|: |1x| of a recording over the healthy residual's |1x|, one plane.  broadcasts."""
    return np.abs(np.exp(1j * phi) + u)


def rank_stats(Ur, n=200_000, seed=SEED, tol=0.15):
    """Mounting angle uniform and independent per recording. Healthy has no added mass, so its ratio is 1."""
    rng = np.random.default_rng(seed)
    u = U_GMM[1:] / Ur                                           # (4,)
    rA = sim_rho(u[None, :], rng.uniform(0, 2 * np.pi, (n, 4)))  # (n, 4) session A
    rB = sim_rho(u[None, :], rng.uniform(0, 2 * np.pi, (n, 4)))  # (n, 4) session B
    fullA = np.c_[np.ones(n), rA]                                # (n, 5) with healthy = 1
    fullB = np.c_[np.ones(n), rB]
    inorder = np.all(np.diff(fullA, axis=1) > 0, axis=1)
    return {"p_out_of_order_one_session": float(1 - inorder.mean()),
            "p_order_differs_between_sessions": float(np.mean(np.any(np.argsort(fullA, 1) != np.argsort(fullB, 1), 1))),
            "p_config1_within_15pct_of_healthy": float(np.mean(np.abs(np.log(rA[:, 0])) < np.log(1 + tol))),
            "p_below_healthy": {str(c): float(np.mean(rA[:, c - 1] < 1)) for c in range(1, 5)},
            "p_adjacent_swap": {f"{c}>{c + 1}": float(np.mean(fullA[:, c] > fullA[:, c + 1])) for c in range(4)},
            "range_ratio": {str(c): [float(abs(u[c - 1] - 1)), float(u[c - 1] + 1)] for c in range(1, 5)}}


def bayes_ceiling(Ur, sigma):
    """Best five-way balanced accuracy of any rule that sees only ln(|X|/|X_healthy run-up|) and doesn't know the
    session's angles (uniform), with Gaussian noise sigma. Equal priors.  Also detection (healthy vs 1-4)."""
    x = np.linspace(-7, np.log(U_GMM[4] / Ur + 1) + 1, 6001)     # (L,) ln ratio grid, past configuration 4's top
    phi = np.linspace(0, np.pi, 721)
    dens = [np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))]
    for c in range(1, 5):
        mu = np.log(np.maximum(sim_rho(U_GMM[c] / Ur, phi), 1e-3))   # (P,)
        dens.append(np.exp(-0.5 * ((x[:, None] - mu[None, :]) / sigma) ** 2).mean(1) / (sigma * np.sqrt(2 * np.pi)))
    P = np.stack(dens)                                           # (5, L)
    dx = x[1] - x[0]
    five = float((P.max(0).sum() * dx) / 5)
    healthy, faulty = P[0], P[1:].mean(0)                        # detection: two classes, equal priors
    detect = float(0.5 * np.maximum(healthy, faulty).sum() * dx)
    return five, detect


def nearest_mean_mc(Ur, sigma, draws=5000, seed=SEED, n_te=84, gain_sd=0.0):
    """Train on one simulated session, test on another, nearest class mean on ln(|X|/|X_run-up|).
    Returns per-draw five-way and detect balanced accuracies (draws,)."""
    rng = np.random.default_rng(seed)
    u = U_GMM / Ur                                               # (5,) healthy u = 0
    def session(n_steps):
        phi = rng.uniform(0, 2 * np.pi, (draws, 5))
        mu = np.log(sim_rho(u[None, :], phi))                    # (draws, 5); healthy: ln 1 = 0
        mu = mu + gain_sd * rng.standard_normal((draws, 5))      # optional per-recording gain change
        return mu[:, :, None] + sigma * rng.standard_normal((draws, 5, n_steps))
    tr = session(161 * 2).mean(2)                                # (draws, 5) class means from training
    te = session(n_te)                                           # (draws, 5, n_te)
    pred = np.abs(te[..., None] - tr[:, None, None, :]).argmin(-1)   # (draws, 5, n_te)
    truth = np.arange(5)[None, :, None]
    five = (pred == truth).mean(2).mean(1)
    det = 0.5 * ((pred[:, 0] == 0).mean(1) + (pred[:, 1:] > 0).mean((1, 2)))
    return five, det


def keyphasor_mc(Ur, sigma, draws=5000, seed=SEED):
    """With a keyphasor, (X - X_healthy) / |X_healthy| = (U_c / U_r) e^{i alpha}: its magnitude is the severity
    whatever the angle. Nearest class mean on ln of that magnitude (healthy: noise only)."""
    rng = np.random.default_rng(seed)
    u = U_GMM / Ur
    def session(n_steps):
        alpha = rng.uniform(0, 2 * np.pi, (draws, 5, 1))
        noise = sigma * (rng.standard_normal((draws, 5, n_steps)) + 1j * rng.standard_normal((draws, 5, n_steps))) / np.sqrt(2)
        return np.log(np.abs(u[None, :, None] * np.exp(1j * alpha) + noise))
    tr = session(322).mean(2)
    te = session(84)
    pred = np.abs(te[..., None] - tr[:, None, None, :]).argmin(-1)
    return (pred == np.arange(5)[None, :, None]).mean(2).mean(1)


def sim_dataset(rng, th, Ur, sigma, f_dev, f_ev, gain_per_gmm):
    """One draw of a simulated development set and evaluation set, every recording its own mounting angle.
    Returns X_raw (m, 2) [log10 f, log10 |a|], X_rel (m, 1) log10 |a| - log10 |a_run-up|, y (m,), is_train (m,)."""
    fn, z = th[1], th[2]
    H = lambda f: f ** 4 / ((fn ** 2 - f ** 2) + 2j * z * fn * f)       # noqa: E731  (m,) complex
    rows = []
    for st, fgrid, train in (("D", f_dev, True), ("E", f_ev, False)):
        for c in range(5):
            phi = rng.uniform(0, 2 * np.pi)
            U = Ur * np.exp(1j * phi) + U_GMM[c]                 # residual at its angle plus the added mass
            for p in (1, 2):
                if st == "D" and c == 0 and p == 1:
                    continue                                     # the healthy run-up: never trained on or scored
                a = gain_per_gmm * np.abs(H(fgrid) * U) * np.exp(sigma * rng.standard_normal(len(fgrid)))
                ah = gain_per_gmm * np.abs(H(fgrid)) * Ur
                for fi, ai, hi in zip(fgrid, a, ah):
                    rows.append((np.log10(fi), np.log10(ai), np.log10(ai) - np.log10(hi), c, train))
    R = np.array(rows)
    return R[:, :2], R[:, [2]], R[:, 3].astype(int), R[:, 4].astype(bool)


def seven_job(args):
    """One Monte Carlo draw scored with the seven fh_study models (no bootstrap)."""
    k, th, Ur, sigma, f_dev, f_ev, g = args
    rng = np.random.default_rng(SEED + 1000 + k)
    Xraw, Xrel, y, tr = sim_dataset(rng, th, Ur, sigma, f_dev, f_ev, g)
    out = {}
    for nm_, X in (("raw", Xraw), ("minus_runup", Xrel)):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        A, B = (X[tr] - mu) / sd, (X[~tr] - mu) / sd
        for task in ("five-way", "detect"):
            yy = y if task == "five-way" else (y > 0).astype(int)
            accs = [S.bal(np.asarray(m(A, yy[tr], B)).astype(int), yy[~tr]) for m in S.MODELS.values()]
            out[(nm_, task)] = float(np.median(accs))
    return k, out


def identifiability_demo(th, Ur):
    """Inter-channel ratio R = X_2 / X_1 over mounting angles and added masses.
    One plane: X_k = H_k U, so R = H_2 / H_1 whatever U is. Two 1x sources (illustrative): disc U_d = U_r e^{i phi}
    + U_c and a second fixed source U_m acting through different transfer functions."""
    f = np.array([20.0, 24.0, 28.0])                             # Hz
    fn, z = th[1], th[2]
    mode = lambda f, fm, zz: f ** 4 / (fm ** 2 - f ** 2 + 2j * zz * fm * f)    # noqa: E731
    HA, HB = mode(f, fn, z), mode(f, 13.5, 0.05)                 # main mode, and a lower mode like channel 2's 800 RPM peak
    H1d, H2d = HA + 0.1 * HB, 0.2 * HA + 1.0 * HB                # sensor 1, sensor 2 as seen from the disc plane
    H1m, H2m = 0.3 * HA + 0.05 * HB, 0.1 * HA + 1.2 * HB         # sensor 1, sensor 2 as seen from the second source
    phis = np.linspace(0, 2 * np.pi, 361)[:-1]
    one, two = [], []
    for c in range(5):
        Ud = Ur * np.exp(1j * phis)[:, None] + U_GMM[c]           # (360, 1)
        one.append((H2d * Ud) / (H1d * Ud))
        Um = 20.0
        two.append((H2d * Ud + H2m * Um) / (H1d * Ud + H1m * Um))  # (360, 3)
    one, two = np.array(one), np.array(two)                      # (5, 360, 3)
    dev_one = float(np.abs(one - one[0, 0]).max() / np.abs(one[0, 0]).max())
    ang = np.degrees(np.unwrap(np.angle(two / two[0, 0]), axis=1))   # (5, 360, 3) relative to healthy at phi = 0
    spread_angle = {str(c): float(np.ptp(ang[c, :, 1])) for c in range(5)}     # over mounting angles, at 24 Hz
    mean_shift = {str(c): float(np.degrees(np.angle(np.mean(two[c, :, 1]) / np.mean(two[0, :, 1])))) for c in range(5)}
    return {"one_plane_max_rel_change_of_R": dev_one,
            "two_source_angle_spread_over_mountings_deg_at_24Hz": spread_angle,
            "two_source_mean_angle_shift_vs_healthy_deg_at_24Hz": mean_shift,
            "note": "two-source numbers are illustrative: transfer functions and a 20 g*mm second source are chosen, not fitted"}


def simulation(ident):
    res = ident["residual"]
    Ur, sigma_band, sigma = res["U_r_gmm"], res["sigma_ln"], ident["pass_to_pass_sigma_ln"]
    th = np.array(ident["fits"]["ch1"]["local_n4_1250_1750"]["theta"])
    g = res["gain_per_gmm"]
    out = {"params": {"fn_hz": float(th[1]), "zeta": float(th[2]), "U_r_gmm": Ur, "gain_g_per_gmm": g,
                      "sigma_step_ln": sigma, "sigma_band_ln": sigma_band,
                      "note": "one plane, isotropic; each recording draws its own mounting angle, uniform"}}
    out["rank_stats_at_Ur"] = rank_stats(Ur)
    out["rank_stats_at_Ur_ci"] = {f"{v:.1f}": rank_stats(v) for v in res["U_r_ci95_gmm"]}
    five_b, det_b = bayes_ceiling(Ur, sigma)
    five_b2, det_b2 = bayes_ceiling(Ur, sigma_band)
    out["bayes_ceiling"] = {"five_way": five_b, "detect": det_b, "five_way_band_noise": five_b2, "detect_band_noise": det_b2}
    five, det = nearest_mean_mc(Ur, sigma)
    five_g, det_g = nearest_mean_mc(Ur, sigma, gain_sd=abs(res["healthy_E_over_D_ln"]) / np.sqrt(2))
    kp = keyphasor_mc(Ur, sigma)
    q = lambda a: {"median": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90)),   # noqa: E731
                   "mean": float(a.mean())}
    out["nearest_mean_mc"] = {"draws": len(five), "five_way": q(five), "detect": q(det),
                              "p_five_way_below_0.62": float(np.mean(five < 0.62)),
                              "p_five_way_below_0.80": float(np.mean(five < 0.80)),
                              "p_detect_below_0.90": float(np.mean(det < 0.90)),
                              "with_session_gain_jitter": {"gain_sd_ln": abs(res["healthy_E_over_D_ln"]) / np.sqrt(2),
                                                           "five_way": q(five_g), "detect": q(det_g),
                                                           "p_five_way_below_0.62": float(np.mean(five_g < 0.62))},
                              "keyphasor_vector_change_five_way": q(kp)}
    # (b) without a keyphasor, in one plane, is a deterministic function of the magnitude ratio: check numerically
    rng = np.random.default_rng(SEED)
    phi = rng.uniform(0, 2 * np.pi, 1000)
    Uh, U = Ur, Ur * np.exp(1j * phi) + U_GMM[1]
    H1, H2 = 1.3 - 0.4j, 0.2 + 0.7j                              # two sensors, any transfer functions
    V2 = H2 * U * np.exp(-1j * np.angle(H1 * U))                 # channel 2 in channel 1's phase frame
    V2h = H2 * Uh * np.exp(-1j * np.angle(H1 * Uh))
    pred = H2 * np.exp(-1j * np.angle(H1)) * (np.abs(U) - Uh)    # what magnitude alone predicts
    out["tachfree_vector_change_equals_magnitude_change_max_err"] = float(np.abs((V2 - V2h) - pred).max())
    # sweep the residual: how the damage grows with U_r / U_1
    sweep = []
    for Ur_s in np.linspace(2, 90, 45):
        rs = rank_stats(Ur_s, n=40_000)
        fb, db = bayes_ceiling(Ur_s, sigma)
        fv, dv = nearest_mean_mc(Ur_s, sigma, draws=1500)
        sweep.append({"U_r": float(Ur_s), "U_r_over_U1": float(Ur_s / U_GMM[1]),
                      "p_out_of_order": rs["p_out_of_order_one_session"],
                      "p_order_differs": rs["p_order_differs_between_sessions"],
                      "p_c1_looks_healthy": rs["p_config1_within_15pct_of_healthy"],
                      "bayes_five": fb, "bayes_detect": db, "nm_five_median": float(np.median(fv)),
                      "nm_five_p10": float(np.percentile(fv, 10)), "nm_five_p90": float(np.percentile(fv, 90)),
                      "nm_detect_median": float(np.median(dv))})
    out["sweep"] = sweep
    # the configuration-1-looks-healthy case, using the angles inferred for 1D and 1E
    fg = np.exp(np.linspace(np.log(DEV_WIN[0] / 60), np.log(DEV_WIN[1] / 60), 300))
    H = fg ** 4 / ((th[1] ** 2 - fg ** 2) + 2j * th[2] * th[1] * fg)
    case = {"f_hz": fg.tolist(), "healthy": (g * Ur * np.abs(H)).tolist()}
    for nm_ in ("1D", "1E"):
        ph = np.radians(res["by_recording"][nm_]["phi_deg"])
        case[nm_] = {"phi_deg": res["by_recording"][nm_]["phi_deg"],
                     "curve": (g * np.abs(H * (Ur * np.exp(1j * ph) + U_GMM[1]))).tolist(),
                     "ratio": float(sim_rho(U_GMM[1] / Ur, ph))}
    out["config1_case"] = case
    out["identifiability"] = identifiability_demo(th, Ur)
    # seven models on simulated sessions
    f_dev = np.sort(S.rpm[S.REF]) / 60 * 0.9934                  # development speeds (Measured_RPM reads 0.66% high)
    f_ev = np.sort(S.rpm[(S.D["name"] == "0E") & (S.D["pass"] == 1)]) / 60 * 0.9934
    jobs = [(k, th, Ur, sigma, f_dev, f_ev, g) for k in range(100)]
    with Pool(WORKERS) as pool:
        res7 = dict(pool.imap_unordered(seven_job, jobs))
    seven = {}
    for key in res7[0]:
        a = np.array([res7[k][key] for k in range(len(jobs))])
        seven[f"{key[0]} / {key[1]}"] = {**q(a), "p_below_0.62": float(np.mean(a < 0.62))}
    out["seven_models_mc"] = {"draws": len(jobs), "results": seven}
    return out


# ------------------------------------------------------------------------------------- part 5, real-data vector features
def hc_complex(Z, ref):
    """Healthy curve of a complex feature (n,) or (n, d): Re and Im smoothed separately (fh_study.healthy_curve)."""
    Z = Z.reshape(len(Z), -1)
    d = Z.shape[1]
    H = S.healthy_curve(np.c_[Z.real, Z.imag], ref)
    return H[:, :d] + 1j * H[:, d:]


def build_recipes(Vc):
    G = Vc["G1"]                                                 # (n, 3, 3)
    f = Vc["f1"]                                                 # (n,) Hz, from the vibration
    A = np.sqrt(np.real(np.einsum("nii->ni", G)))                # (n, 3)
    R = G[:, 1:, 0] / G[:, [0], 0]                               # (n, 2) channels 2, 3 over channel 1
    V = G[:, :, 0] / np.sqrt(np.real(G[:, [0], 0]))              # (n, 3) channel 1's phase set to zero
    lA = np.log10(A)
    feats = lambda Z: np.c_[np.log10(np.abs(Z)), np.cos(np.angle(Z)), np.sin(np.angle(Z))]   # noqa: E731
    def rel(hc):
        Q = R / hc(R)                                            # (n, 2)
        Vh = hc(V)                                               # (n, 3)
        W = (V - Vh) / np.abs(Vh[:, [0]])                        # (n, 3)
        return Q, W, feats(Q), np.c_[W.real, W.imag[:, 1:]]      # ratios (n, 6), vectors (n, 5)
    interp = lambda Y: runup_interp(Y, f, S.REF)                 # noqa: E731
    Q, W, ratios_rel, vec = rel(interp)
    _, _, ratios_rel_k, vec_k = rel(lambda Y: hc_complex(Y, S.REF))
    mag = lA - interp(lA)                                        # (n, 3)
    ratios = feats(R)                                            # (n, 6)
    hz, hzr = S.RECIPES["hertz bands"], S.RECIPES["hertz bands - run-up"]
    rec = {"hertz bands": hz, "hertz bands - run-up": hzr,
           "1x magnitude - run-up": mag,
           "(a) 1x channel ratios": ratios,
           "(a) 1x channel ratios - run-up": ratios_rel,
           "(b) 1x vectors - healthy run-up": vec,
           "hertz bands + (a)": np.c_[hz, ratios],
           "hertz bands - run-up + (a)": np.c_[hzr, ratios_rel],
           "hertz bands + (b)": np.c_[hz, vec],
           "hertz bands - run-up + (b)": np.c_[hzr, vec],
           "(a) - run-up, kernel curve": ratios_rel_k,
           "(b), kernel curve": vec_k}
    return rec, {"A": A, "R": R, "Q": Q, "W": W, "f": f}


REAL_SPLITS = ("shuffled", "dev -> eval", "dev slow -> eval fast", "dev fast -> eval slow")
_REC = None


def _init(vec_path):
    global _REC
    z = np.load(vec_path)
    _REC, _ = build_recipes({k: z[k] for k in z.files})


def real_job(args):
    task, recipe, split = args
    a, b = S.SPLITS[split]
    return args, S.score(_REC[recipe], S.TASKS[task], a, b, task)


PAIRS = [(base, base + " + " + v) for v in ("(a)", "(b)") for base in ("hertz bands", "hertz bands - run-up")]
EVAL_ONLY = ("dev -> eval", "dev slow -> eval fast", "dev fast -> eval slow")


def preds_job(args):
    """The seven models' test predictions for one cell (deterministic, the same as fh_study.score makes)."""
    task, recipe, split = args
    X, y = _REC[recipe], S.TASKS[task]
    a, b = S.SPLITS[split]
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
    A, B = (X[a] - mu) / sd, (X[b] - mu) / sd
    return args, np.stack([np.asarray(m(A, y[a], B)).astype(int) for m in S.MODELS.values()])   # (7, n_test)


def paired(P0, P1, t, draws=1000):
    """Median-of-7 balanced accuracy, recipe 1 minus recipe 0, on the same bootstrap draws of the test rows
    (resampled within class, as fh_study.score)."""
    rng = np.random.default_rng(S.SEED)
    groups = [np.flatnonzero(t == c) for c in np.unique(t)]
    med = lambda P, s: float(np.median([S.bal(p[s], t[s]) for p in P]))     # noqa: E731
    obs = med(P1, np.arange(len(t))) - med(P0, np.arange(len(t)))
    d = []
    for _ in range(draws):
        s = np.concatenate([rng.choice(g, len(g)) for g in groups])
        d.append(med(P1, s) - med(P0, s))
    d = np.array(d)
    return {"diff": round(obs, 4), "ci": [round(float(v), 4) for v in np.percentile(d, [2.5, 97.5])],
            "p_not_better": round(float(np.mean(d <= 0)), 4),
            "models_better": int(sum(S.bal(p1, t) > S.bal(p0, t) for p0, p1 in zip(P0, P1)))}


def diagnostics(parts):
    """Is the channel ratio the same for every recording at the same speed (one plane says it must be)?
    Is |X_c| / |X_healthy| flat across speed (one plane says it must be)?"""
    nm, ps = S.D["name"], S.D["pass"]
    Q, A, f = parts["Q"], parts["A"], parts["f"]
    lr = np.log(A[:, 0]) - runup_interp(np.log(A[:, 0]), f, S.REF)
    out = {}
    for name in F.NAMES:
        for p in (1, 2):
            m = (nm == name) & (ps == p) & (f * 60 >= 700) & (f * 60 <= 2300)
            if name == "0D" and p == 1:
                continue                                         # the run-up itself: zero by construction
            out[f"{name} p{p}"] = {"median_abs_angle_Q2_deg": float(np.median(np.abs(np.degrees(np.angle(Q[m, 0]))))),
                                   "median_abs_log10_Q2": float(np.median(np.abs(np.log10(np.abs(Q[m, 0]))))),
                                   "sd_ln_ratio_across_speed": float(np.std(lr[m])),
                                   "median_ratio": float(np.exp(np.median(lr[m])))}
    return out


def realdata(Vc):
    recipes, parts = build_recipes(Vc)
    jobs = [(t, r, s) for t in S.TASKS for r in recipes for s in REAL_SPLITS]
    pjobs = sorted({(t, r, s) for t in S.TASKS for pr in PAIRS for r in pr for s in EVAL_ONLY})
    with Pool(WORKERS, initializer=_init, initargs=(str(VEC),)) as pool:
        res = dict(pool.imap_unordered(real_job, jobs))
        pred = dict(pool.imap_unordered(preds_job, pjobs))
    comp = {}
    for t in S.TASKS:
        for r0, r1 in PAIRS:
            for s in EVAL_ONLY:
                truth = S.TASKS[t][S.SPLITS[s][1]]
                comp[f"{t} | {r1} vs {r0} | {s}"] = paired(pred[(t, r0, s)], pred[(t, r1, s)], truth)
    fh = json.loads((HERE.parent / "fhdata.js").read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))
    base = {t: {r: {s: fh["results"][t][r][s]["median"] for s in REAL_SPLITS} for r in ("hertz bands", "hertz bands - run-up")}
            for t in S.TASKS}
    return {"recipes": list(recipes), "splits": list(REAL_SPLITS), "n_features": {r: int(X.shape[1]) for r, X in recipes.items()},
            "results": {t: {r: {s: res[(t, r, s)] for s in REAL_SPLITS} for r in recipes} for t in S.TASKS},
            "fhdata_baselines": base, "diagnostics": diagnostics(parts),
            "paired_vs_baseline": comp,
            "paired_note": "24 comparisons declared before scoring: each of (a), (b) appended to hertz bands and to "
                           "hertz bands - run-up, against that recipe alone, both tasks, the three evaluation splits. "
                           "No correction for multiplicity; at 95% about one in twenty clears by chance."}


# ------------------------------------------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    with Pool(WORKERS) as pool:
        rpm = dict(pool.map(rpm_check_one, F.NAMES))
    lo_r = min(v["revs_per_update_range"][0] for v in rpm.values())
    hi_r = max(v["revs_per_update_range"][1] for v in rpm.values())
    n_all = sum(v["n_changes"] for v in rpm.values())
    n_off = sum(v["n_changes_off_grid"] for v in rpm.values())
    rpm_out = {"by_file": rpm,
               "verdict": f"Measured_RPM changes on the sample clock, not the rotor: {n_all - n_off:,} of its {n_all:,} "
                          f"changes land at sample index 4,095 mod 4,096, once a second, whatever the speed ({n_off} "
                          f"off-grid changes in all ten files). It is a frequency-counter reading held for 1 s, "
                          f"{lo_r:.0f} to {hi_r:.0f} revolutions per update. No once-per-revolution pulse survives, so "
                          f"it can't serve as a phase reference."}
    print(f"[1] Measured_RPM checked ({time.time() - t0:.0f}s)", flush=True)
    Vc = vectors()
    print(f"[2] 1x vectors: {len(Vc['f1'])} steps ({time.time() - t0:.0f}s)", flush=True)
    ident = identification(Vc)
    print(f"[3] identification ({time.time() - t0:.0f}s)", flush=True)
    sim = simulation(ident)
    print(f"[4] simulation ({time.time() - t0:.0f}s)", flush=True)
    real = realdata(Vc)
    print(f"[5] real-data vector features ({time.time() - t0:.0f}s)", flush=True)
    out = {"rpm_check": rpm_out, "identification": ident, "simulation": sim, "real": real,
           "unbalance_gmm": U_GMM.tolist(), "seed": SEED}
    OUT.write_text("window.PHYS = " + json.dumps(out) + ";\n", encoding="utf-8")
    report(out)
    print(f"\n{time.time() - t0:.0f}s, wrote {OUT.name}")


def report(out):
    I, Sm, R = out["identification"], out["simulation"], out["real"]
    print("\n== Measured_RPM:", out["rpm_check"]["verdict"])
    for k, v in out["rpm_check"]["by_file"].items():
        print(f"  {k}: {v['n_changes']} changes, share every 4,096 samples {v['share_intervals_multiple_of_4096']}, "
              f"index mod 4096 {v['change_index_mod_4096']}, revs per update {v['revs_per_update_range']}")
    print(f"\n== Identification (healthy development run-up, channel 1). Jacobian check {I['jacobian_check_max_rel_err']:.1e}")
    for ch, d in I["fits"].items():
        for k, f in d.items():
            print(f"  {ch} {k:22} fn {f['fn_rpm']:6.0f} RPM ({f['fn_hz']:.2f} Hz)  zeta {f['zeta']:.3f}  n {f['n']:.2f}  "
                  f"R2(log) {f['r2_log']:.3f}  rms {f['rms_log10']:.3f} decades")
    print("  scipy oracle:", {k: round(v["max_abs_diff"], 6) for k, v in I.items() if k.startswith("oracle")})
    print("  three-mode fit:", [(round(m["fn_hz"] * 60), round(m["zeta"], 3)) for m in I["modal3_ch1"]["modes"]],
          f"R2(log) {I['modal3_ch1']['r2_log']:.3f}")
    sl = I["slopes"]
    for k in ("data_0D_pass1", "global_n4", "global_nfree", "local_n4_1250_1750", "modal3"):
        print(f"  chord slope {k:22} dev window {sl[k]['dev']:.2f}  eval window {sl[k]['eval']:.2f}")
    print("  Jeffcott local slope:", sl["jeffcott_local_slope_range"])
    for k, v in sl["by_recording"].items():
        print(f"  {k}: slope own range {v['slope_own_range']:.2f}, eval window {v['slope_eval_window']:.2f}, "
              f"local fn {v['local_fn_rpm']:.0f} RPM, zeta {v['local_zeta']:.3f} (R2 {v['local_r2']:.2f})")
    r = I["residual"]
    print(f"\n== Residual unbalance: U_r {r['U_r_gmm']:.1f} g*mm [{r['U_r_ci95_gmm'][0]:.1f}, {r['U_r_ci95_gmm'][1]:.1f}], "
          f"{r['U_r_over_U1']:.2f} x configuration 1; sigma {r['sigma_ln']:.3f}; healthy E/D ln {r['healthy_E_over_D_ln']:.3f}")
    for k, v in r["by_recording"].items():
        print(f"  {k}: |X|/|X0| {v['ratio']:.2f}  phi {v['phi_deg']:5.0f} deg  feasible {v['feasible']}  LOO PIT {v['loo_pit']:.2f}")
    print(f"  pass-to-pass sigma (ln) {I['pass_to_pass_sigma_ln']:.3f};  2x vs 1x: {I['two_x_vs_one_x']}")
    print("\n== Simulation at U_r:", json.dumps(Sm["rank_stats_at_Ur"]))
    print("  Bayes ceiling:", Sm["bayes_ceiling"])
    nmc = Sm["nearest_mean_mc"]
    print(f"  nearest mean, train one session test another ({nmc['draws']} draws): five-way {nmc['five_way']}, "
          f"P(<0.62) {nmc['p_five_way_below_0.62']:.2f}, P(<0.80) {nmc['p_five_way_below_0.80']:.2f}; detect {nmc['detect']}")
    print("  with session gain jitter:", nmc["with_session_gain_jitter"])
    print("  keyphasor vector change:", nmc["keyphasor_vector_change_five_way"])
    print("  tach-free (b) = magnitude, max err:", Sm["tachfree_vector_change_equals_magnitude_change_max_err"])
    print("  seven models:", json.dumps(Sm["seven_models_mc"]["results"]))
    print("  identifiability:", json.dumps(Sm["identifiability"]))
    print("\n== Real data, median of 7 [95% CI]:")
    for t in R["results"]:
        print(f"  {t}" + "".join(f"{s:>26}" for s in R["splits"]))
        for rc in R["recipes"]:
            cells = [R["results"][t][rc][s] for s in R["splits"]]
            print(f"  {rc:34}" + "".join(f"{c['median']:>9.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}]   " for c in cells))
    print("  fhdata.js baselines:", R["fhdata_baselines"])
    print("\n== Paired: recipe + feature minus recipe alone, median of 7 [95% CI], P(not better), models better of 7")
    for k, v in R["paired_vs_baseline"].items():
        print(f"  {k:70} {v['diff']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]  P {v['p_not_better']:.3f}  {v['models_better']}/7")
    print("\n== Diagnostics (700-2,300 RPM): median |angle Q2| deg, median |log10 |Q2||, sd ln ratio across speed")
    for k, v in R["diagnostics"].items():
        print(f"  {k}: {v['median_abs_angle_Q2_deg']:6.1f}  {v['median_abs_log10_Q2']:.3f}  {v['sd_ln_ratio_across_speed']:.3f}  ratio {v['median_ratio']:.2f}")


if __name__ == "__main__":
    main()
