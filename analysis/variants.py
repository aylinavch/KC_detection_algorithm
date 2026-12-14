"""Input representations and feature-based baselines under the same localizer and
the same nested LOSO protocol as the main model.

Variants
  waveform_C4          z-scored 2-s C4 waveform (main model, nested)
  waveform_C3/F3/F4    same on other derivations (same event times)
  waveform_C4_100Hz/50Hz  decimated input (200 / 100 features)
  waveform+amplitude   z-scored waveform plus log peak-to-peak, log SD and log
                       prominence over the 30-s background
  features_morph       morphological features (inspired by Bankman et al.)
  features_statspec    statistical/spectral features (inspired by Al-Salman et al.)
  features_all         both feature sets
Each variant: outer LOSO over 10 subjects, inner grouped 9-fold grid search (F1)
on the 480-event model set; the fold model then predicts every candidate of the
held-out subject. A learning curve (2-9 training subjects) uses the main model.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import PAPER_ID, RESULTS, SUBJECTS, load_candidates, metrics, out_dir, row_zscore, subject_bootstrap

FS = 200
WAVE_GRID = {"svc__C": [0.5, 1, 2, 4, 8], "svc__gamma": [0.001, 0.0025, 0.005]}
FEAT_GRID = {"svc__C": [0.5, 1, 2, 4, 8, 16], "svc__gamma": ["scale", 0.01, 0.03, 0.1]}


def morph_features(w: np.ndarray) -> np.ndarray:
    """Morphological descriptors of a trough-centred 2-s window (uV)."""
    t0 = len(w) // 2
    neg = w[t0]; post = w[t0:t0 + FS]; ip = int(np.argmax(post)); pos = post[ip]
    pre = w[t0 - FS // 2:t0 + 1]; jm = int(np.argmax(pre))
    left = t0
    while left > 0 and w[left] < 0:
        left -= 1
    right = t0
    while right < len(w) - 1 and w[right] < 0:
        right += 1
    pr = right
    while pr < len(w) - 1 and w[pr] >= 0:
        pr += 1
    d = np.diff(w)
    return np.array([neg, pos, pos - neg, ip / FS,
                     (pre[jm] - neg) / max((len(pre) - 1 - jm) / FS, 1 / FS), (pos - neg) / max(ip / FS, 1 / FS),
                     (right - left) / FS, (pr - right) / FS, w[left:right].sum() / FS, w[right:pr].sum() / FS,
                     int((np.diff(np.sign(w)) != 0).sum()), np.abs(d).max() * FS, w.std()])


def statspec_features(w: np.ndarray) -> np.ndarray:
    """Statistical, Hjorth and relative band-power descriptors (uV)."""
    d1, d2 = np.diff(w), np.diff(w, 2)
    act = w.var(); mob = np.sqrt(d1.var() / act); comp = np.sqrt(d2.var() / d1.var()) / mob
    f, p = welch(w, FS, nperseg=len(w))
    tot = p[(f >= 0.5) & (f <= 30)].sum()
    bands = [(0.5, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 30)]
    rel = [p[(f >= lo) & (f < hi)].sum() / tot for lo, hi in bands]
    cum = np.cumsum(p[(f >= 0.5) & (f <= 30)]) / tot
    sef90 = f[(f >= 0.5) & (f <= 30)][np.searchsorted(cum, 0.9)]
    return np.array([w.mean(), w.std(), skew(w), kurtosis(w), np.log(act), mob, comp, *rel, sef90,
                     (np.diff(np.sign(w)) != 0).mean()])


def nested_predict(X: np.ndarray, df: pd.DataFrame, pipe, grid) -> tuple[np.ndarray, list]:
    """Outer LOSO; inner grid search on the model set; predict all held-out candidates."""
    m = df.in_model_set.to_numpy(); y = df.y.to_numpy(); g = df.Subject.to_numpy()
    pred = np.zeros(len(df), int); chosen = []
    for s in SUBJECTS:
        tr = m & (g != s); te = g == s
        gs = GridSearchCV(pipe, grid, scoring="f1", cv=GroupKFold(9), n_jobs=-1).fit(X[tr], y[tr], groups=g[tr])
        pred[te] = gs.predict(X[te]); chosen.append(gs.best_params_)
    return pred, chosen


def summarise(name: str, df: pd.DataFrame, pred: np.ndarray) -> dict:
    d = df.assign(p=pred)
    ms, both = d[d.in_model_set], d[d.scored_by_both]
    hard = d[(~d.in_model_set) & (d.category == "Disagreement") & (d.y == 0)]
    m480, ci = metrics(ms.y, ms.p), subject_bootstrap(ms, "y", "p", n_boot=2000)
    m476, mall = metrics(both.y, both.p), metrics(d.y, d.p)
    return dict(variant=name, recall=m480["recall"], specificity=m480["specificity"], accuracy=m480["accuracy"],
                f1=m480["f1"], f1_lo=ci["f1"][0], f1_hi=ci["f1"][1], f1_476=m476["f1"], acc_476=m476["accuracy"],
                precision_all=mall["precision"], f1_all=mall["f1"], hard_neg_spec=100 * (1 - hard.p.mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(out_dir("variants")))
    a = ap.parse_args()
    df = load_candidates()
    z = np.load(RESULTS / "extract_windows" / "windows_all.npz")
    W, chans, bg = z["windows"].astype(float), list(z["channels"]), z["bg_rms"]
    Wo = z["windows_own"].astype(float)   # per-channel trough centring for the derivation comparison
    c4 = W[:, chans.index("C4_1")]
    wave = lambda x: make_pipeline(SVC(kernel="rbf", class_weight="balanced"))
    feat = lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    morph = np.array([morph_features(w) for w in c4]); stat = np.array([statspec_features(w) for w in c4])
    amp = np.c_[np.log(np.ptp(c4, axis=1)), np.log(c4.std(axis=1)), np.log(np.ptp(c4, axis=1) / bg)]
    # amplitude terms are standardised inside each training fold (ColumnTransformer below)
    amp_pipe = make_pipeline(ColumnTransformer([("amp", StandardScaler(), slice(400, 460))], remainder="passthrough"),
                             SVC(kernel="rbf", class_weight="balanced"))
    variants = {
        "waveform_C4": (row_zscore(c4), wave(None), WAVE_GRID),
        "waveform_C3": (row_zscore(Wo[:, chans.index("C3_1")]), wave(None), WAVE_GRID),
        "waveform_F3": (row_zscore(Wo[:, chans.index("F3_1")]), wave(None), WAVE_GRID),
        "waveform_F4": (row_zscore(Wo[:, chans.index("F4_1")]), wave(None), WAVE_GRID),
        "waveform_C4_100Hz": (row_zscore(c4[:, ::2]), wave(None), {"svc__C": WAVE_GRID["svc__C"], "svc__gamma": [0.002, 0.005, 0.01]}),
        "waveform_C4_50Hz": (row_zscore(c4[:, ::4]), wave(None), {"svc__C": WAVE_GRID["svc__C"], "svc__gamma": [0.004, 0.01, 0.02]}),
        # amplitude terms replicated so that 3 extra dims carry weight comparable to the waveform
        "waveform+amplitude": (np.c_[row_zscore(c4), np.repeat(amp, 20, axis=1)], amp_pipe, WAVE_GRID),
        "features_morph": (morph, feat(), FEAT_GRID),
        "features_statspec": (stat, feat(), FEAT_GRID),
        "features_all": (np.c_[morph, stat], feat(), FEAT_GRID),
    }
    rows, chosen = [], {}
    only = os.environ.get("ONLY")
    for name, (X, pipe, grid) in variants.items():
        if only and name not in only.split(","):
            continue
        pred, ch = nested_predict(X, df, pipe, grid)
        rows.append(summarise(name, df, pred)); chosen[name] = ch
        pd.DataFrame({name: pred}).to_csv(os.path.join(a.out, f"pred_{name}.csv"), index=False)
        print(rows[-1]["variant"], round(rows[-1]["f1"], 1), round(rows[-1]["f1_all"], 1), flush=True)
    out_csv = os.path.join(a.out, "variants.csv")
    if only and os.path.exists(out_csv):          # update only the re-run variants
        old = pd.read_csv(out_csv).set_index("variant"); new = pd.DataFrame(rows).set_index("variant")
        old.loc[new.index] = new; old.reset_index().to_csv(out_csv, index=False)
    else:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    if only:
        return
    with open(os.path.join(a.out, "chosen_params.json"), "w") as f:
        json.dump(chosen, f, indent=1, default=str)
    # learning curve: k training subjects, 10 random draws per held-out subject
    rng = np.random.default_rng(7); X = row_zscore(c4); lc = []
    ms = df.in_model_set.to_numpy(); y = df.y.to_numpy(); g = df.Subject.to_numpy()
    for k in [2, 3, 5, 7, 9]:
        for s in SUBJECTS:
            others = [o for o in SUBJECTS if o != s]
            for _ in range(10 if k < 9 else 1):
                tr_s = rng.choice(others, k, replace=False)
                tr = ms & np.isin(g, tr_s); te = ms & (g == s)
                p = SVC(C=2, gamma="scale", class_weight="balanced").fit(X[tr], y[tr]).predict(X[te])
                lc.append(dict(k=k, test=PAPER_ID[s], **metrics(y[te], p)))
    lcd = pd.DataFrame(lc)
    lcd.to_csv(os.path.join(a.out, "learning_curve_raw.csv"), index=False)
    print(lcd.groupby("k")[["f1", "recall", "specificity"]].agg(["mean", "std"]).round(1))


if __name__ == "__main__":
    main()
