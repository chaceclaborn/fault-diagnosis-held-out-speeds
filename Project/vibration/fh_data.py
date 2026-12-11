"""Second rig: the Fraunhofer EAS unbalance dataset. Loader and one-time CSV -> .npy conversion.

Run once:  .venv/Scripts/python.exe -I Project/vibration/fh_data.py
Reads Project/data/fraunhofer/fraunhofer_eas_dataset_for_unbalance_detection_v1.zip (2,671,806,282 bytes,
https://fordatis.fraunhofer.de/handle/fordatis/151.2, DOI 10.24406/fordatis/65.2). Writes one float32
.npy per CSV next to it (N, 5), so later scripts memory-map instead of parsing 11.8 GB of text.

Mey, Neudeck, Schneider, Enge-Rosenblatt, "Machine learning-based unbalance detection of a rotating shaft
using vibration data", ETFA 2020 (arXiv 2005.12742). A shaft driven by a DC motor, an unbalance disc on it,
three accelerometers, 4,096 Hz.

Ten files, one recording each:
    0D ... 4D   development set, speed stepped up through about 630-2,330 RPM
    0E ... 4E   evaluation set, recorded separately, about 1,060-1,900 RPM
    digit = unbalance configuration: 0 none, 1 45.9, 2 60.7, 3 75.5, 4 152.1 g*mm
Columns: V_in (motor drive voltage, the speed set point), Measured_RPM (frequency counter on the motor's
rotor-position signal, upsampled to 4,096 Hz), Vibration_1..3.

Unlike MAFAULDA there is no tach channel to time revolutions with: speed comes from Measured_RPM.
"""

import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

FS = 4096
ROOT = Path(__file__).resolve().parents[1] / "data" / "fraunhofer"
ZIP = ROOT / "fraunhofer_eas_dataset_for_unbalance_detection_v1.zip"
NAMES = [f"{u}{s}" for s in "DE" for u in range(5)]             # 0D..4D, 0E..4E
COLS = ["V_in", "Measured_RPM", "Vibration_1", "Vibration_2", "Vibration_3"]
UNBALANCE_GMM = [0.0, 45.9, 60.7, 75.5, 152.1]                    # g*mm per configuration digit


def load(name):
    """(N, 5) float32, memory-mapped: V_in, Measured_RPM, Vibration_1..3."""
    return np.load(ROOT / f"{name}.npy", mmap_mode="r")


def _convert(name):
    import pandas as pd
    out = ROOT / f"{name}.npy"
    if out.exists():
        return name, "exists"
    parts = []
    with zipfile.ZipFile(ZIP) as z, z.open(f"{name}.csv") as f:
        for chunk in pd.read_csv(f, dtype=np.float32, chunksize=2_000_000):
            assert list(chunk.columns) == COLS, chunk.columns
            parts.append(chunk.to_numpy())
    a = np.concatenate(parts)
    tmp = ROOT / f"{name}.tmp.npy"
    np.save(tmp, a)
    tmp.replace(out)                                              # never leave a half-written .npy behind
    return name, f"{a.shape[0]:,} rows ({a.shape[0] / FS / 60:.1f} min)"


if __name__ == "__main__":
    todo = sys.argv[1:] or NAMES
    with Pool(5) as p:
        for name, msg in p.imap_unordered(_convert, todo):
            print(name, msg, flush=True)
