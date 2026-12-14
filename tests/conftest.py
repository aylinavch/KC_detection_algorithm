"""Shared fixtures: a synthetic N2 recording with K-complex-like waves."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FS = 200


def kc_wave(fs: int = FS, neg_uv: float = 120, pos_uv: float = 80) -> np.ndarray:
    """A K-complex-like biphasic wave (uV): sharp negative half-wave, slower positive one."""
    t1 = np.arange(int(0.25 * fs)) / fs          # descent to the trough
    t2 = np.arange(int(0.45 * fs)) / fs          # rise to the positive peak
    t3 = np.arange(int(0.50 * fs)) / fs          # decay to baseline
    down = -neg_uv * np.sin(np.pi / 2 * t1 / t1[-1])
    up = -neg_uv + (neg_uv + pos_uv) * (1 - np.cos(np.pi * t2 / t2[-1])) / 2
    decay = pos_uv * np.cos(np.pi / 2 * t3 / t3[-1])
    return np.r_[down, up, decay]


@pytest.fixture
def synthetic_recording():
    """Four 30-s epochs (W, N2, N2, N2) with low-amplitude noise and three KCs in N2 (volts)."""
    rng = np.random.default_rng(0)
    n = 4 * 30 * FS
    x_uv = rng.normal(0, 5, n)
    times = [40.0, 65.0, 100.0]                  # seconds; all inside N2 epochs
    kc = kc_wave()
    for t in times:
        i = int(t * FS)
        x_uv[i:i + len(kc)] += kc
    x_uv[int(10 * FS):int(10 * FS) + len(kc)] += kc     # a KC-like wave in wake: must be ignored
    hyp = np.array([0, 2, 2, 2], float)
    return x_uv * 1e-6, hyp, times
