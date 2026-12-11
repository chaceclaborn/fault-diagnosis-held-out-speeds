"""Redraw slides_figures/C_why.png: MAFAULDA hertz-band PCA, colored by speed and by label.

Same data and PCA as notebook section 12 (cell "pca_axes"): z-score the 120 hertz-band features of all
382 runs, take principal axes by SVD, correlate PC1 with log shaft speed and with the imbalance label.
The earlier version of this figure printed "PC1 is 40% of all variance" on top of the points; that number
now lives in the slide footer, and the legend sits outside the points.

Run from the repo root:  .venv/Scripts/python.exe Project/vibration/make_why_figure.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides_figures" / "C_why.png"

BG, INK, MUTED, RULE = "#F5F6F7", "#141C24", "#5B6A77", "#C9D0D6"
HEALTHY, FAULT = "#4C7FA8", "#D9752E"

F = np.load(ROOT / "data" / "features_nb.npz", allow_pickle=True)
X = F["hz"]                                      # (382, 120) hertz-band features
hz = F["shaft_hz"]                               # (382,) shaft speed, Hz
y = (F["fault"] == "imbalance").astype(float)    # (382,) 1 = imbalance

sd = X.std(0)
Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)
Zc = Z - Z.mean(0)
_, S, Vt = np.linalg.svd(Zc, full_matrices=False)
T = Zc @ Vt[:2].T                                # (382, 2) scores
var = S ** 2 / (S ** 2).sum()

# SVD signs are arbitrary: point PC1 up with speed and PC2 up for the healthy runs, as in the notebook figure
if np.corrcoef(T[:, 0], np.log(hz))[0, 1] < 0:
    T[:, 0] *= -1
if T[y == 0, 1].mean() < 0:
    T[:, 1] *= -1
c_speed = np.corrcoef(T[:, 0], np.log(hz))[0, 1]
c_label = np.corrcoef(T[:, 0], y)[0, 1]
print(f"PC1 {100 * var[0]:.0f}% of variance, corr speed {c_speed:+.2f}, corr label {c_label:+.2f}")

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13,
                     "axes.edgecolor": RULE, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.18, 4.48), dpi=200, facecolor=BG,
                             gridspec_kw=dict(wspace=0.32))
for a in (a1, a2):
    a.set_facecolor(BG)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_xlabel("PC1")
a1.set_ylabel("PC2")

sc = a1.scatter(T[:, 0], T[:, 1], c=60 * hz, cmap="cividis", s=14, linewidths=0)
cb = fig.colorbar(sc, ax=a1, fraction=0.05, pad=0.02)
cb.set_label("RPM", color=MUTED)
cb.outline.set_visible(False)
a1.set_title(f"colored by SPEED     corr {c_speed:+.2f}", color=INK, fontweight="bold", pad=12)

for v, lab, col in [(0, "healthy", HEALTHY), (1, "imbalance", FAULT)]:
    m = y == v
    a2.scatter(T[m, 0], T[m, 1], s=14, color=col, alpha=0.85, linewidths=0, label=lab)
a2.set_yticklabels([])
a2.set_title(f"colored by LABEL     corr {c_label:+.2f}", color=INK, fontweight="bold", pad=12)
a2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, handletextpad=0.2,
          markerscale=1.6, labelcolor=INK)

fig.savefig(OUT, facecolor=BG, bbox_inches="tight", pad_inches=0.15)
print("wrote", OUT)
