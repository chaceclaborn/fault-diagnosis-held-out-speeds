"""One-evening proof: does the speed-transfer gap exist, and do order features close it?

Task A  classify normal vs imbalance.  Train on records with shaft speed in the
        low band, test on the high band the model never saw. Compare Hz-domain
        vs order-domain features, logistic regression and kNN, both from scratch.
Task B  regress imbalance mass from the 1x order amplitude. Physics says the
        imbalance force is m*r*w^2, so log(amp1x) ~ log(m) + 2 log(w) + c.
        Fit that with linear regression and read the speed exponent.

Run after build_features.py:
    .venv/Scripts/python.exe Assignments/Project/vibration/proof_speed_transfer.py
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "_shared"))
import linreg, logreg, knn                          # noqa: E402
from features import ORDERS                          # noqa: E402

rng = np.random.default_rng(6630)
D = np.load(HERE.parents[0] / "data" / "features.npz")
fault, sev, hz = D["fault"], D["severity"], D["hz_measured"]
keep = np.isin(fault, ["normal", "imbalance"])
fault, sev, hz = fault[keep], sev[keep], hz[keep]
y = (fault == "imbalance").astype(float)
feats = {"hz": D["hz"][keep], "order": D["order"][keep], "time": D["time"][keep]}
print(f"{keep.sum()} records | normal {int((y==0).sum())} imbalance {int((y==1).sum())} | speed {hz.min():.1f}-{hz.max():.1f} Hz")


def zscore_fit(X):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return lambda A: (A - mu) / sd


def evaluate(train, test, X, name):
    z = zscore_fit(X[train])
    Xtr, Xte = linreg.add_bias(z(X[train])), linreg.add_bias(z(X[test]))
    w = logreg.fit_gd(Xtr, y[train], lr=0.1, epochs=4000, ridge=1e-3)
    p_lr = logreg.predict(w, Xte)
    p_knn = knn.predict_classification(z(X[test]), z(X[train]), y[train].astype(int), k=5)
    print(f"  {name:<14} logreg acc {acc(p_lr, y[test]):.3f} bal {bal_acc(p_lr, y[test]):.3f}   knn5 acc {acc(p_knn, y[test]):.3f} bal {bal_acc(p_knn, y[test]):.3f}")


def acc(p, t):
    return (p == t).mean()


def bal_acc(p, t):
    """Mean of per-class recall. 0.5 = no better than guessing one class."""
    return np.mean([(p[t == c] == c).mean() for c in np.unique(t)])


print("\n== Task A: normal vs imbalance ==")
split = np.median(hz)
lo, hi = hz <= split, hz > split
print(f"majority-class accuracy is {max(y.mean(), 1-y.mean()):.3f}, so read the 'bal' column")
print(f"[in-distribution] random 70/30 split over all speeds")
perm = rng.permutation(len(y)); ntr = int(0.7 * len(y))
tr, te = np.zeros(len(y), bool), np.zeros(len(y), bool); tr[perm[:ntr]] = True; te[perm[ntr:]] = True
for k in ["hz", "order", "time"]:
    evaluate(tr, te, feats[k], k)
print(f"[speed transfer] train speeds <= {split:.1f} Hz ({lo.sum()} recs), test speeds > {split:.1f} Hz ({hi.sum()} recs)")
for k in ["hz", "order", "time"]:
    evaluate(lo, hi, feats[k], k)
print(f"[speed transfer, reversed] train high, test low")
for k in ["hz", "order", "time"]:
    evaluate(hi, lo, feats[k], k)

print("\n== Task B: imbalance mass from 1x amplitude (physics check) ==")
imb = y == 1
i1x = int(np.argmin(np.abs(ORDERS - 1.0)))
# order block is 6 channels x 20 orders; take the radial channels (uh_rad idx1, oh_rad idx4)
amp1x = np.mean([feats["order"][imb][:, c * len(ORDERS) + i1x] for c in (1, 4)], axis=0)   # log10 amp
X = linreg.add_bias(np.c_[np.log10(sev[imb]), np.log10(hz[imb])])
w = linreg.fit_closed_form(X, amp1x)
pred = X @ w
r2 = 1 - ((amp1x - pred) ** 2).sum() / ((amp1x - amp1x.mean()) ** 2).sum()
print(f"  log10(amp_1x) = {w[0]:.2f} + {w[1]:.2f} log10(mass_g) + {w[2]:.2f} log10(shaft_hz)    R^2 {r2:.3f}")
print(f"  physics expects mass exponent ~1 and speed exponent ~2 (F = m r w^2)")
# invert: predict mass at speeds never trained on
Xm = linreg.add_bias(np.c_[amp1x, np.log10(hz[imb])]); ym = np.log10(sev[imb])
lo_i, hi_i = hz[imb] <= split, hz[imb] > split
wm = linreg.fit_closed_form(Xm[lo_i], ym[lo_i])
err = np.abs(10 ** (Xm[hi_i] @ wm) - sev[imb][hi_i])
print(f"  mass regression trained at low speeds, tested at high: median abs error {np.median(err):.1f} g (masses {np.unique(sev[imb]).astype(int).tolist()})")
