"""Interactive display: MNE's raw browser with a 0.5-s grid trace."""
from __future__ import annotations

import mne
import numpy as np
from scipy.signal import square

#: Display scalings (volts per division) per channel type.
SCALINGS = dict(eeg=20e-5, eog=40e-5, emg=40e-5, misc=1e-3)


def add_grid(raw: mne.io.Raw, position: int | None = None) -> mne.io.RawArray:
    """Insert a 1-Hz square wave (a 0.5-s grid) as an extra trace (default: just above EMG)."""
    n, fs = raw.n_times, raw.info["sfreq"]
    if position is None:
        position = len(raw.ch_names) - 1
    t = np.linspace(0, round(n / fs), n, endpoint=False)
    data = np.insert(raw.get_data(), position, square(2 * np.pi * t), axis=0)
    names = raw.ch_names.copy(); names.insert(position, "grid")
    types = raw.get_channel_types(); types.insert(position, "misc")
    info = mne.create_info(names, sfreq=fs, ch_types=types)
    info.set_meas_date(raw.info["meas_date"])
    out = mne.io.RawArray(data, info, verbose="ERROR")
    out.set_annotations(raw.annotations)
    return out


def browse(raw: mne.io.Raw, title: str) -> mne.io.Raw:
    """Open the browser (30-s pages) and block until it is closed.

    Annotations are added, edited and deleted in the browser (press ``a`` for the
    annotation mode). Returns the displayed object, whose annotations hold the edits.
    """
    shown = add_grid(raw.copy())
    shown.plot(show_options=True, title=title, start=0, duration=30, n_channels=len(shown.ch_names),
               scalings=SCALINGS, block=True, order=list(range(len(shown.ch_names))))
    return shown
