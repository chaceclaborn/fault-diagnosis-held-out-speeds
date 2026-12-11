"""Data for the "Retrain it yourself" playground in dataset_map.html (window.PLAY).

Run:  .venv/Scripts/python.exe Project/vibration/playdata.py
Reads Project/data/features_nb.npz (the notebook's 382 MAFAULDA healthy + imbalance runs).
Writes Project/playdata.js.

The page retrains small models in the browser, so it needs the raw feature rows, not results.
It also shows the Python each browser step mirrors; those function bodies are copied here from
the source files at build time, so the page never drifts from the code.
"""

import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PROJECT = HERE.parent
REPO = PROJECT.parent
F = np.load(PROJECT / "data" / "features_nb.npz", allow_pickle=True)


def source_of(path, name):
    """Text of top-level `def name(...)` in path, up to the next top-level statement."""
    text = (REPO / path).read_text(encoding="utf-8")
    m = re.search(rf"^def {name}\(.*?(?=^\S|\Z)", text, re.S | re.M)
    if not m:
        raise SystemExit(f"{name} not found in {path}")
    line = text[: m.start()].count("\n") + 1
    return {"file": f"{path}:{line}", "code": m.group(0).rstrip()}


def rows(a, nd=3):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


play = {
    "shaft_hz": rows(F["shaft_hz"], 4),                 # (382,) measured shaft speed
    "y": (F["fault"] != "normal").astype(int).tolist(),  # (382,) 0 healthy, 1 imbalance
    "mass": rows(F["severity"], 1),                     # (382,) bolted mass, g (0 for healthy)
    "recipes": {
        "hertz bands": rows(F["hz"]),                   # (382, 120) log10 band amplitude
        "shaft orders": rows(F["order"]),               # (382, 120) log10 amplitude at k x shaft
        "DC offsets (control)": rows(F["dc"], 5),       # (382, 8) sensor DC offset, no vibration in it
    },
    "code": {
        "healthy_curve": source_of("Project/vibration/attempts.py", "healthy_curve"),
        "logreg_grad": source_of("Assignments/_shared/logreg.py", "grad"),
        "logreg_fit_gd": source_of("Assignments/_shared/logreg.py", "fit_gd"),
        "knn": source_of("Assignments/_shared/knn.py", "predict_classification"),
        "nb_fit": source_of("Assignments/_shared/naive_bayes.py", "fit"),
        "nb_post": source_of("Assignments/_shared/naive_bayes.py", "log_posterior"),
    },
}

out = PROJECT / "playdata.js"
out.write_text("window.PLAY = " + json.dumps(play, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")
