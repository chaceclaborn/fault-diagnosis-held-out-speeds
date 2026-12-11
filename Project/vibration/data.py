"""MAFAULDA loader.

Layout on disk (after unzipping the per-class zips into data/mafaulda/):
    normal/<shaft_hz>.csv
    imbalance/<mass>g/<shaft_hz>.csv
    horizontal-misalignment/<mm>mm/<shaft_hz>.csv   (etc.)
    underhang/<defect>/<mass>g/<shaft_hz>.csv       (bearing faults: one level deeper)

Each CSV: 250,000 rows x 8 columns, no header, sampled at 51.2 kHz, so 4.88 s per run.
The UFRJ page says 50 kHz and 5 s, but the same page lists the NI 9234 at 51.2 kHz, and the data
agree with 51.2 kHz: every filename speed is a whole multiple of 51,200 / 250,000 = 0.2048 Hz
(the authors' own FFT bin; worst error 6e-14, against up to 0.5 bin at 50 kHz), and the mains
harmonic lands on 120.01 Hz only at 51.2 kHz (117.2 Hz at 50 kHz). So the filename is the
authors' measured shaft speed, to 0.2048 Hz.
Columns: 0 tachometer, 1-3 underhang accel (axial, radial, tangential),
         4-6 overhang accel (axial, radial, tangential), 7 microphone.
Source: https://www02.smt.ufrj.br/~offshore/mfs/page_01.html
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FS = 51_200
ROOT = Path(__file__).resolve().parents[1] / "data" / "mafaulda"
CHANNELS = ["tach", "uh_ax", "uh_rad", "uh_tan", "oh_ax", "oh_rad", "oh_tan", "mic"]


@dataclass(frozen=True)
class Record:
    path: Path
    fault: str          # 'normal', 'imbalance', ...
    severity: float     # grams for imbalance and bearing runs, mm for misalignment, 0 for normal
    shaft_hz_nominal: float
    subtype: str = ""   # bearing defect folder: 'ball_fault', 'cage_fault', 'outer_race'


def _severity(part):
    m = re.match(r"([\d.]+)\s*(g|mm)?$", part)
    return float(m.group(1)) if m else 0.0


def index(root=ROOT, faults=None):
    """Walk the data folder and return a list of Records."""
    recs = []
    for csv in sorted(Path(root).rglob("*.csv")):
        rel = csv.relative_to(root).parts
        fault = rel[0]
        if faults and fault not in faults:
            continue
        severity = _severity(rel[-2]) if len(rel) >= 3 else 0.0
        subtype = rel[1] if len(rel) == 4 else ""
        recs.append(Record(csv, fault, severity, float(csv.stem), subtype))
    return recs


def shaft_speed(tach, nominal_hz=None):
    """(shaft Hz, once-per-turn pulse sample indices, source) from the tach channel.

    Rising edges at a threshold halfway between the tach's 1st and 99th percentile. When their
    spacing is regular (varies by under 20%), speed = FS / median spacing and source = "tach".
    That covers 1,853 of the 1,951 runs, including every healthy and imbalance run.

    On the other 92 (bearing-fault runs) the tach line also carries narrow glitches: the real
    pulse is wide (the reflective mark takes ~15% of a turn to pass), the glitches ~20 samples
    wide wherever they land. Dropping every pulse narrower than 40% of the wide-pulse width
    (90th percentile of all widths) removes them, but the speed from what is left is still up to
    0.86 Hz off. The filename speed, on the other hand, sits within one FFT bin (0.2048 Hz) of
    the vibration's own 1x peak on all 1,951 runs: it is the dataset authors' FFT measurement.
    So for these runs speed = nominal_hz, source = "filename", and the pulses are laid on a
    regular grid at that speed, phased to the first wide pulse. Without nominal_hz the filtered
    tach speed is returned (source "tach, filtered").

    The same fallback applies when the edges look regular but give a speed more than one FFT bin
    (0.2048 Hz) from the filename: 6 bearing runs read 0.25-0.34 Hz low that way, while their
    vibration 1x agrees with the filename. No healthy or imbalance run is affected (max 0.151 Hz)."""
    t = np.asarray(tach, dtype=float)
    lo, hi = np.percentile(t, [1, 99])
    high = t > (lo + hi) / 2
    e = np.flatnonzero(~high[:-1] & high[1:])                          # (n_edges,)
    d = np.diff(e)
    if len(d) > 2 and d.std() < 0.2 * d.mean():
        hz = FS / np.median(d)
        if not nominal_hz or abs(hz - nominal_hz) <= FS / 250_000:      # within one FFT bin of the filename
            return hz, e, "tach"
    fall = np.flatnonzero(high[:-1] & ~high[1:])                       # falling edges
    nxt = np.searchsorted(fall, e)
    ok = nxt < len(fall)
    e, width = e[ok], fall[nxt[ok]] - e[ok]                            # pulse width, samples
    e = e[width >= 0.4 * np.percentile(width, 90)]                     # wide pulses only
    if not nominal_hz:
        return FS / np.median(np.diff(e)), e, "tach, filtered"
    grid = np.arange(e[0], len(t), FS / nominal_hz)
    return float(nominal_hz), np.round(grid).astype(int), "filename"


def load(rec):
    """(250000, 8) float64."""
    return np.loadtxt(rec.path, delimiter=",")
