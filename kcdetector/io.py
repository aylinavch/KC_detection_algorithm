"""Reading recordings, hypnograms and annotations."""
from __future__ import annotations

import os
import re
from pathlib import Path

import mne
import numpy as np

#: Sleep-stage codes used in the hypnogram files (Rechtschaffen and Kales scoring
#: mapped to AASM: 0 wake, 1 N1, 2 N2, 3-4 N3, 5 REM).
N2 = 2.0
EPOCH_S = 30

_EEG = re.compile(r"^([AFfCcPpOoTtIiNn]|Fp)([1-9]|10|z)*")
_EOG = re.compile(r"^(EOG|eog)")
_EMG = re.compile(r"^(EMG|emg)")


def channel_types(ch_names: list[str]) -> dict[str, list[str]]:
    """Group channel names into EEG, EOG and EMG by their prefix."""
    return {"eeg": [c for c in ch_names if _EEG.match(c)],
            "eog": [c for c in ch_names if _EOG.match(c)],
            "emg": [c for c in ch_names if _EMG.match(c)]}


def read_recording(path: str | os.PathLike, verbose: bool = False) -> tuple[mne.io.Raw, dict[str, list[str]]]:
    """Load a BrainVision recording (``.vhdr``) with EOG and EMG channels typed.

    Returns the preloaded :class:`mne.io.Raw` and a dict of channel names per type.
    """
    path = Path(path)
    if path.suffix != ".vhdr":
        raise ValueError(f"Only BrainVision (.vhdr) files are supported, got {path.name}")
    mne.set_log_level("ERROR")
    header = mne.io.read_raw_brainvision(path)
    channels = channel_types(header.ch_names)
    raw = mne.io.read_raw_brainvision(path, eog=list(channels["eog"]), misc=list(channels["emg"]), preload=True)
    raw.set_channel_types({c: "emg" for c in channels["emg"]})
    if verbose:
        print(f"EEG: {channels['eeg']}\nEOG: {channels['eog']}\nEMG: {channels['emg']}")
    return raw, channels


def read_hypnogram(path: str | os.PathLike) -> np.ndarray:
    """Read a hypnogram file: one sleep-stage code per 30-s epoch (first column)."""
    return np.loadtxt(path, delimiter=" ", usecols=0)


def stages_per_sample(hypnogram: np.ndarray, n_samples: int, sfreq: float, epoch_s: int = EPOCH_S) -> np.ndarray:
    """Expand a per-epoch hypnogram to one stage per sample.

    The hypnogram must cover every complete epoch of the recording; the samples of
    a trailing incomplete epoch are dropped.
    """
    samples_per_epoch = int(epoch_s * sfreq)
    if len(hypnogram) != n_samples // samples_per_epoch:
        raise ValueError(f"Hypnogram has {len(hypnogram)} epochs but the recording has "
                         f"{n_samples // samples_per_epoch} complete {epoch_s}-s epochs")
    return np.repeat(hypnogram, samples_per_epoch)


def n2_minutes(hypnogram: np.ndarray, epoch_s: int = EPOCH_S) -> float:
    """Minutes of N2 in a hypnogram."""
    return float((hypnogram == N2).sum() * epoch_s / 60)
