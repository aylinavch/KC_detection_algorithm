"""The localizer reproduces the published candidates (needs the Dataset 1 recordings).

Skipped unless $KC_DATA points to a folder with dataset1/raw and dataset1/hypnograms.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kcdetector import find_candidates
from kcdetector.io import read_hypnogram

DATA = Path(os.environ.get("KC_DATA", Path(__file__).resolve().parents[1] / "data"))
LABELS = Path(__file__).resolve().parents[1] / "labels"
pytestmark = pytest.mark.skipif(not (DATA / "dataset1" / "raw").is_dir(), reason="Dataset 1 recordings not available")


@pytest.mark.parametrize("recording", ["ExpS11", "ExpS12", "ExpS17", "ExpS21", "ExpS28",
                                       "ExpS36", "ExpS40", "ExpS43", "ExpS45", "ExpS66"])
def test_candidates_reproduced(recording):
    import mne
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_brainvision(DATA / "dataset1" / "raw" / f"{recording}.vhdr", preload=True).pick(["C4_1"])
    raw.filter(0.16, 35)
    hyp = read_hypnogram(DATA / "dataset1" / "hypnograms" / f"{recording}_scoring.txt")
    got = np.array(find_candidates(raw.get_data()[0], raw.info["sfreq"], hyp))
    ref = pd.read_csv(LABELS / "candidates.csv").query("recording == @recording")[["onset_s", "duration_s"]].to_numpy()
    assert got.shape == ref.shape and np.allclose(got, ref, atol=1e-4)
