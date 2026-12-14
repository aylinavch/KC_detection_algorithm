"""Classifier: 2-s trough-centred, z-scored waveform -> RBF SVM.

Each candidate is represented by the 2-s window of the 0.16-35 Hz signal centred
on its trough (the minimum inside the candidate), z-scored row-wise (400 samples
at 200 Hz). The classifier is an RBF support vector machine with C = 2,
gamma = 'scale' (1 / n_features for z-scored windows) and balanced class weights.

Example
-------
>>> clf = KComplexClassifier().fit(windows_train, y_train)
>>> events = clf.detect(eeg_c4, sfreq=200, hypnogram=stages)
"""
from __future__ import annotations

import os

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from kcdetector.localizer import find_candidates

#: Hyperparameters of the model reported in the paper.
SVM_PARAMS = dict(C=2.0, kernel="rbf", gamma="scale", class_weight="balanced")
#: Half-length of the classifier window (s).
HALF_WINDOW_S = 1.0


def row_zscore(X: np.ndarray) -> np.ndarray:
    """Standardise every window (row) to zero mean and unit variance."""
    X = np.asarray(X, dtype=float)
    return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


def trough_sample(x: np.ndarray, onset_s: float, duration_s: float, sfreq: float) -> int:
    """Sample index of the minimum of ``x`` inside a candidate (end sample included)."""
    o, e = int(onset_s * sfreq), int((onset_s + duration_s) * sfreq)
    return o + int(np.argmin(x[o:e + 1]))


def extract_windows(x: np.ndarray, sfreq: float, candidates=None, troughs_s=None,
                    half_window_s: float = HALF_WINDOW_S) -> np.ndarray:
    """Cut trough-centred windows from a single-channel signal.

    Give either ``candidates`` (list of (onset_s, duration_s); the trough is the
    minimum inside each candidate) or ``troughs_s`` (trough times in seconds, as in
    ``labels/candidates.csv``). Windows that would extend past the signal are NaN.

    Returns an array of shape (n_candidates, 2 * half_window_s * sfreq).
    """
    if (candidates is None) == (troughs_s is None):
        raise ValueError("give exactly one of candidates or troughs_s")
    half = int(round(half_window_s * sfreq))
    if troughs_s is not None:
        centres = [int(round(t * sfreq)) for t in troughs_s]
    else:
        centres = [trough_sample(x, o, d, sfreq) for o, d in candidates]
    W = np.full((len(centres), 2 * half), np.nan)
    for i, c in enumerate(centres):
        if c - half >= 0 and c + half <= len(x):
            W[i] = x[c - half:c + half]
    return W


class KComplexClassifier:
    """RBF-SVM on z-scored 2-s windows, with optional Platt calibration.

    Parameters
    ----------
    calibrate : bool
        Also fit a sigmoid (Platt) calibration with internal cross-validation so
        that :meth:`predict_proba` is available. With ``groups`` passed to
        :meth:`fit`, the calibration folds are grouped (e.g. by subject).
    **svm_params
        Overrides of :data:`SVM_PARAMS`.

    Notes
    -----
    The decision threshold (0 on the SVM decision value) corresponds to a 50 %
    prevalence, because the model is trained on a balanced set. At the realistic
    prevalence of KCs among candidates (about 7 % in Dataset 1) the classifier
    over-detects; calibrate the threshold on local data before use.
    """

    def __init__(self, calibrate: bool = False, **svm_params):
        self.params = {**SVM_PARAMS, **svm_params}
        self.calibrate = calibrate
        self.svm_ = None
        self.calibrated_ = None

    def fit(self, windows: np.ndarray, y: np.ndarray, groups=None, n_folds: int = 5):
        """Fit on raw (not yet z-scored) windows and binary labels (1 = KC)."""
        X, y = row_zscore(windows), np.asarray(y).astype(int)
        self.svm_ = SVC(**self.params).fit(X, y)
        if self.calibrate:
            if groups is not None:
                from sklearn.model_selection import GroupKFold
                cv = list(GroupKFold(n_folds).split(X, y, groups))
            else:
                cv = n_folds
            self.calibrated_ = CalibratedClassifierCV(SVC(**self.params), method="sigmoid", cv=cv).fit(X, y)
        return self

    def decision_function(self, windows: np.ndarray) -> np.ndarray:
        """Signed distance to the SVM boundary (> 0: KC)."""
        return self.svm_.decision_function(row_zscore(windows))

    def predict(self, windows: np.ndarray, threshold: float = 0.0) -> np.ndarray:
        """1 (KC) where the decision value exceeds ``threshold``, else 0."""
        return (self.decision_function(windows) > threshold).astype(int)

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        """Calibrated P(KC); needs ``calibrate=True``. Valid at the training prevalence."""
        if self.calibrated_ is None:
            raise RuntimeError("fit with calibrate=True to obtain probabilities")
        return self.calibrated_.predict_proba(row_zscore(windows))[:, 1]

    def detect(self, x: np.ndarray, sfreq: float, hypnogram: np.ndarray, threshold: float = 0.0,
               signal_unit: str = "auto") -> list[dict]:
        """Localize candidates in ``x`` and keep those classified as KC.

        ``x`` is one EEG channel band-passed 0.16-35 Hz (C4 in the paper).
        Returns one dict per candidate with onset, duration, trough, decision
        value and the binary prediction.
        """
        cands = find_candidates(x, sfreq, hypnogram, signal_unit=signal_unit)
        if not cands:
            return []
        W = extract_windows(np.asarray(x, dtype=float), sfreq, candidates=cands)
        ok = ~np.isnan(W).any(axis=1)
        dec = np.full(len(cands), np.nan)
        dec[ok] = self.decision_function(W[ok])
        out = []
        for (o, d), v in zip(cands, dec):
            out.append(dict(onset_s=o, duration_s=d, decision=v,
                            is_kc=bool(v > threshold) if np.isfinite(v) else False))
        return out

    def save(self, path: str | os.PathLike) -> None:
        """Save the fitted model with joblib."""
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | os.PathLike) -> "KComplexClassifier":
        """Load a model saved with :meth:`save`."""
        return joblib.load(path)
