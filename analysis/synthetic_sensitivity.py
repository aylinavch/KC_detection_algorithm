"""Sensitivity of the classifier to KC descriptors on synthetic windows.

A parametric KC-like waveform (descending half-cosine to the trough, rise to the
positive peak, decay to baseline) is placed at the centre of a 2-s window (200 Hz),
added to 1/f background noise and row-z-scored exactly like the model input. One
descriptor is varied at a time around defaults taken from the median true-positive
event (event_characterization.py, C4): negative peak 100 uV, positive peak 75 uV, trough-to-peak
0.45 s, descent 0.25 s, decay 0.5 s, prominence (peak-to-peak / background RMS) 7.4.
The SVM is the main model (RBF, C = 2, gamma = 'scale') trained on all 480 events.
For every setting, 200 noise realisations give the mean decision value and the
fraction classified as KC.
Output: results/synthetic_sensitivity/synthetic_sensitivity.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.svm import SVC

from common import SVM_PARAMS, load_candidates, out_dir, row_zscore, windows

FS, N = 200, 400
T = (np.arange(N) - N // 2) / FS
DEFAULT = dict(neg=100.0, pos=75.0, t_mm=0.45, t_desc=0.25, t_decay=0.5, prominence=7.4, shift=0.0)


def kc_wave(neg, pos, t_mm, t_desc, t_decay, shift=0.0, **_) -> np.ndarray:
    t = T - shift
    v = np.zeros(N)
    m = (t >= -t_desc) & (t < 0)
    v[m] = -neg * (1 - np.cos(np.pi * (t[m] + t_desc) / t_desc)) / 2
    m = (t >= 0) & (t < t_mm)
    v[m] = -neg + (neg + pos) * (1 - np.cos(np.pi * t[m] / t_mm)) / 2
    m = (t >= t_mm) & (t < t_mm + t_decay)
    v[m] = pos * (1 + np.cos(np.pi * (t[m] - t_mm) / t_decay)) / 2
    return v


def pink_noise(n_draws: int, rng) -> np.ndarray:
    """Unit-RMS 1/f noise, 0.3-35 Hz."""
    f = np.fft.rfftfreq(N, 1 / FS)
    amp = np.where((f >= 0.3) & (f <= 35), 1 / np.sqrt(np.maximum(f, 1e-9)), 0)
    spec = amp * np.exp(2j * np.pi * rng.random((n_draws, len(f))))
    x = np.fft.irfft(spec, n=N, axis=1)
    return x / x.std(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(out_dir("synthetic_sensitivity")))
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(31)
    d = load_candidates(); ms = d[d.in_model_set]
    clf = SVC(**SVM_PARAMS).fit(windows(ms), ms.y)
    noise = pink_noise(a.draws, rng)
    sweeps = {
        "t_mm": np.linspace(0.15, 1.0, 18),        # trough-to-peak interval (s)
        "pos_ratio": np.linspace(0.2, 2.0, 19),    # positive / negative peak amplitude
        "t_desc": np.linspace(0.05, 0.6, 12),      # descent duration (sharpness of the negative wave)
        "t_decay": np.linspace(0.1, 1.0, 10),      # decay of the positive wave (s)
        "prominence": np.array([1, 1.5, 2, 3, 4, 5, 6, 7.4, 9, 12, 16]),
        "amplitude_scale": np.array([0.25, 0.5, 1, 2, 4]),   # all amplitudes and noise scaled together
        "shift": np.linspace(-0.3, 0.3, 13),        # trough offset from the window centre (s)
    }
    rows = []
    for param, values in sweeps.items():
        for v in values:
            p = dict(DEFAULT)
            if param == "pos_ratio":
                p["pos"] = v * p["neg"]
            elif param == "amplitude_scale":
                p["neg"] *= v; p["pos"] *= v
            elif param in p:
                p[param] = v
            w = kc_wave(**p)
            bg_rms = (p["neg"] + p["pos"]) / p["prominence"]
            X = row_zscore(w[None, :] + noise * bg_rms)
            dec = clf.decision_function(X)
            rows.append(dict(parameter=param, value=v, mean_decision=dec.mean(), sd_decision=dec.std(),
                             frac_kc=100 * (dec > 0).mean()))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "synthetic_sensitivity.csv"), index=False)
    real = pd.Series(clf.decision_function(windows(ms)), index=ms.index)
    print("in-sample decision medians: KC", round(real[ms.y == 1].median(), 2), "non-KC", round(real[ms.y == 0].median(), 2))
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
