"""Unit tests of the localizer and the classifier on synthetic signals."""
import numpy as np
import pytest

from kcdetector.classifier import KComplexClassifier, extract_windows, row_zscore
from kcdetector.io import stages_per_sample
from kcdetector.localizer import (ensure_volts, find_candidates, passes_window_criteria,
                                  zero_crossing)

FS = 200


def test_zero_crossing():
    x = np.array([-1, 1, 2, -1, -2, 1, 3])
    assert zero_crossing(x, "last", "up") == 4
    assert zero_crossing(x, "first", "up") == 0
    assert zero_crossing(x, "first", "down") == 2
    assert zero_crossing(np.ones(5), "last", "up") == 0
    assert zero_crossing(np.ones(5), "first", "down") == 4


def test_ensure_volts():
    x_uv = np.random.default_rng(1).normal(0, 30, 1000)
    assert np.allclose(ensure_volts(x_uv), x_uv * 1e-6)
    assert np.allclose(ensure_volts(x_uv * 1e-6), x_uv * 1e-6)
    with pytest.raises(ValueError):
        ensure_volts(x_uv, "mV")


def test_window_criteria():
    t = np.arange(FS) / FS
    wave = -60e-6 * np.sin(2 * np.pi * 1.0 * t)       # minimum (0.25 s) before maximum (0.75 s), 120 uV
    assert passes_window_criteria(wave, FS)
    assert not passes_window_criteria(-wave, FS)       # maximum first
    assert not passes_window_criteria(wave / 2, FS)    # 60 uV < 75 uV
    assert passes_window_criteria(wave / 2, FS, p2p_threshold_uv=50)


def test_stages_per_sample_checks_length():
    with pytest.raises(ValueError):
        stages_per_sample(np.array([2, 2]), 3 * 30 * FS, FS)


def test_find_candidates(synthetic_recording):
    x, hyp, times = synthetic_recording
    cands = find_candidates(x, FS, hyp)
    onsets = np.array([c[0] for c in cands])
    assert len(cands) == len(times)                          # the wave in wake is ignored
    for t in times:                                          # each KC is found near its start
        assert np.min(np.abs(onsets - t)) < 0.5
    assert all(0.5 <= d <= 2.0 for _, d in cands)            # duration bounds
    assert onsets.tolist() == sorted(onsets.tolist())
    assert find_candidates(x * 1e6, FS, hyp, signal_unit="uV") == cands


def test_extract_windows(synthetic_recording):
    x, hyp, _ = synthetic_recording
    cands = find_candidates(x, FS, hyp)
    W = extract_windows(x, FS, candidates=cands)
    assert W.shape == (len(cands), 2 * FS)
    assert np.all(np.argmin(W, axis=1) == FS)                # centred on the trough
    # the same windows from explicit trough times
    troughs = [(int(o * FS) + int(np.argmin(x[int(o * FS):int((o + d) * FS) + 1]))) / FS for o, d in cands]
    assert np.allclose(W, extract_windows(x, FS, troughs_s=troughs))


def test_classifier_roundtrip(tmp_path, synthetic_recording):
    rng = np.random.default_rng(2)
    from conftest import kc_wave
    kc = np.zeros(2 * FS); w = kc_wave(); kc[FS - 50:FS - 50 + len(w)] = w
    pos = kc + rng.normal(0, 10, (60, 2 * FS))
    neg = rng.normal(0, 30, (60, 2 * FS))
    X, y = np.r_[pos, neg], np.r_[np.ones(60), np.zeros(60)]
    clf = KComplexClassifier(calibrate=True).fit(X, y)
    assert (clf.predict(X) == y).mean() > 0.95
    p = clf.predict_proba(X)
    assert p[:60].mean() > p[60:].mean()
    clf.save(tmp_path / "m.joblib")
    assert np.allclose(KComplexClassifier.load(tmp_path / "m.joblib").decision_function(X), clf.decision_function(X))
    x, hyp, times = synthetic_recording
    events = clf.detect(x, FS, hyp)
    assert sum(e["is_kc"] for e in events) == len(times)


def test_row_zscore():
    Z = row_zscore(np.random.default_rng(3).normal(5, 2, (4, 50)))
    assert np.allclose(Z.mean(1), 0) and np.allclose(Z.std(1), 1)
