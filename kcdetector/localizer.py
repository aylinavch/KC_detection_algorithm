"""Time localizer: candidate K-complexes in N2 sleep EEG.

The localizer slides a 1-s window over the N2 epochs of a single EEG channel
(band-passed 0.16-35 Hz) in steps of 0.1 s. A window becomes a candidate when

* its minimum precedes its maximum,
* the minimum-to-maximum interval is shorter than 1 s, and
* its peak-to-peak amplitude is at least 75 uV (an operational threshold).

For each candidate a 3-s segment is centred between the minimum and the maximum
and the event landmarks are placed:

* minimum in 1.00-1.45 s and final maximum in 1.55-1.80 s of the segment
  (on the 0.16-35 Hz signal);
* preceding maximum within 0.3 s before the minimum; if it falls outside
  0.5-1.0 s it is set to 0.15 s before the minimum;
* start: last negative-to-positive zero crossing before the preceding maximum;
  end: first positive-to-negative zero crossing after the final maximum
  (both on a 1-8 Hz copy of the segment).

Events shorter than 0.5 s are extended symmetrically to 0.5 s; events longer
than 2 s end at the later of (final maximum + 0.25 s) and (start + 2 s). The
search resumes at the sample after the event; when the landmarks cannot be
placed consistently, it advances 0.5 s.

The code reproduces the candidates used in the paper exactly.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal as sps

from kcdetector.io import N2, stages_per_sample

#: Peak-to-peak amplitude threshold (uV).
P2P_THRESHOLD_UV = 75.0
#: Maximum minimum-to-maximum interval (s).
MAX_MIN_TO_MAX_S = 1.0
#: Standard deviation above which a signal is taken to be in microvolts.
_UV_STD_THRESHOLD = 1e-2


class LandmarkError(AssertionError):
    """The landmarks of a candidate could not be placed in a consistent order."""


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
def ensure_volts(x: np.ndarray, signal_unit: str = "auto") -> np.ndarray:
    """Return the EEG signal in volts.

    The amplitude criterion is applied in microvolts after converting from volts,
    so the input must be in volts. Some EDF files (e.g. the DREAMS database) store
    EEG in microvolts without a unit that MNE recognises.

    Parameters
    ----------
    x : array
        Single-channel EEG.
    signal_unit : {"auto", "V", "uV"}
        Unit of ``x``. ``"auto"`` infers it from the standard deviation
        (above 1e-2 is taken as microvolts).
    """
    if signal_unit not in ("auto", "V", "uV"):
        raise ValueError(f"signal_unit must be 'auto', 'V' or 'uV', got {signal_unit!r}")
    if signal_unit == "auto":
        signal_unit = "uV" if np.nanstd(x) > _UV_STD_THRESHOLD else "V"
    return x * 1e-6 if signal_unit == "uV" else x


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def _landmark_filter(sfreq: float, band: tuple[float, float]) -> np.ndarray:
    """Band-pass used to place the start and end landmarks (Butterworth, design order 32, SOS)."""
    return sps.butter(2 ** 5, list(band), "bandpass", fs=sfreq, output="sos")


def zero_crossing(x: np.ndarray, which: str = "last", direction: str = "up") -> int:
    """Index of the first or last zero crossing of ``x``.

    Parameters
    ----------
    which : {"last", "first"}
        Return the last or the first crossing.
    direction : {"up", "down"}
        Negative-to-positive (``"up"``) or positive-to-negative (``"down"``).

    Returns the index ``i`` such that the crossing lies between ``x[i]`` and
    ``x[i + 1]``. Without a crossing, returns 0 for ``"last"`` and ``len(x) - 1``
    for ``"first"``.
    """
    x = np.asarray(x)
    if direction == "up":
        idx = np.where((x[:-1] < 0) & (x[1:] > 0))[0]
    else:
        idx = np.where((x[:-1] > 0) & (x[1:] < 0))[0]
    if len(idx):
        return int(idx[-1] if which == "last" else idx[0])
    return 0 if which == "last" else len(x) - 1


def passes_window_criteria(window: np.ndarray, sfreq: float, p2p_threshold_uv: float = P2P_THRESHOLD_UV) -> bool:
    """Polarity, interval and amplitude criteria of a 1-s window (signal in volts)."""
    i_max, i_min = int(np.argmax(window)), int(np.argmin(window))
    p2p_uv = (window[i_max] - window[i_min]) * 1e6
    min_to_max_s = (i_max - i_min) / sfreq
    return i_min < i_max and p2p_uv >= p2p_threshold_uv and min_to_max_s < MAX_MIN_TO_MAX_S


def centre_segment(window: np.ndarray, x: np.ndarray, sfreq: float, pos: int,
                   length_s: float = 3.0) -> tuple[np.ndarray, int]:
    """Cut a segment of ``length_s`` centred midway between the window's minimum and maximum.

    Returns the segment and the index of its first sample in ``x``.
    """
    i_max, i_min = int(np.argmax(window)), int(np.argmin(window))
    if i_max <= i_min:
        raise LandmarkError("maximum before minimum in the candidate window")
    centre = pos + i_min + (i_max - i_min) // 2
    start = centre - int(sfreq * length_s / 2)
    return x[start:centre + int(sfreq * length_s / 2)], start


# --------------------------------------------------------------------------- #
# Landmarks
# --------------------------------------------------------------------------- #
def place_landmarks(window: np.ndarray, sfreq: float, x: np.ndarray, pos: int,
                    segment_s: float = 3.0,
                    min_interval=(1.0, 1.45),
                    secmax_before_min_s: float = 0.3,
                    secmax_interval=(0.5, 1.0),
                    start_search_s: float = 0.5,
                    start_min_interval=(0.2, 1.0),
                    max_interval=(1.55, 1.8),
                    max_end_interval=(0.25, 0.5),
                    duration_bounds=(0.5, 2.0),
                    landmark_band=(1.0, 8.0)) -> dict:
    """Place the landmarks of a candidate inside a 3-s segment.

    Parameters
    ----------
    window : array
        The 1-s window that passed :func:`passes_window_criteria`.
    sfreq : float
        Sampling frequency (Hz).
    x : array
        The full signal (volts); ``window`` starts at ``x[pos]``.
    The remaining parameters are the intervals (in seconds, relative to the
    segment start unless stated) described in the module docstring.

    Returns
    -------
    dict with the segment start in ``x`` (``seg_start``) and the segment indices of
    ``start``, ``secmax``, ``minimum``, ``maximum`` and ``end``.

    Raises
    ------
    LandmarkError
        When the landmarks are not in the order start < preceding maximum <=
        minimum < maximum <= end.
    """
    fs = sfreq
    seg, seg_start = centre_segment(window, x, fs, pos, segment_s)
    seg_f = sps.sosfiltfilt(_landmark_filter(fs, tuple(landmark_band)), seg)

    # Minimum (0.16-35 Hz signal)
    lo, hi = int(min_interval[0] * fs), int(min_interval[1] * fs)
    i_min = int(np.argmin(seg[lo:hi])) + lo

    # Preceding maximum (1-8 Hz copy)
    lo = i_min - int(secmax_before_min_s * fs)
    i_sec = int(np.argmax(seg_f[lo:i_min])) + lo
    if i_sec < int(secmax_interval[0] * fs) or i_sec > int(secmax_interval[1] * fs):
        i_sec = i_min - int(secmax_before_min_s * fs / 2)

    # Start: last upward zero crossing in the 0.5 s before the preceding maximum
    lo = i_sec - int(start_search_s * fs)
    i_start = zero_crossing(seg_f[lo:i_sec], "last", "up") + lo
    if i_start < i_min - int(start_min_interval[1] * fs):
        # fall back to the last upward crossing in the 1 s before the minimum
        lo2 = i_min - int(start_min_interval[1] * fs)
        i_start2 = zero_crossing(seg_f[lo2:i_min], "last", "up") + lo2
        i_start = min(i_min - int(start_min_interval[0] * fs), i_sec) if i_start2 > i_sec else i_start2

    # Final maximum (0.16-35 Hz signal)
    lo, hi = int(max_interval[0] * fs), int(max_interval[1] * fs)
    i_max = int(np.argmax(seg[lo:hi])) + lo

    # End: first downward zero crossing in the 0.5 s after the final maximum
    i_end = zero_crossing(seg_f[i_max:i_max + int(max_end_interval[1] * fs)], "first", "down") + i_max

    # Duration bounds: extend short events, shorten long ones
    n_min, n_max = int(duration_bounds[0] * fs), int(duration_bounds[1] * fs)
    if (i_end - i_start) < n_min:
        delay = (n_min - (i_end - i_start)) // 2
        i_start -= delay
        i_end = i_start + n_min
    elif (i_end - i_start) > n_max:
        i_end = max(i_max + int(max_end_interval[0] * fs), i_start + n_max)

    if not (0 <= i_start < i_sec and 0 < i_sec <= i_min < i_max <= i_end):
        raise LandmarkError(f"inconsistent landmarks: start {i_start}, preceding max {i_sec}, "
                            f"min {i_min}, max {i_max}, end {i_end}")
    return dict(seg_start=seg_start, start=i_start, secmax=i_sec, minimum=i_min, maximum=i_max, end=i_end)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def find_candidates(x: np.ndarray, sfreq: float, hypnogram: np.ndarray,
                    stages=(N2,), window_s: float = 1.0, step_s: float = 0.1,
                    signal_unit: str = "auto", p2p_threshold_uv: float = P2P_THRESHOLD_UV,
                    landmark_band=(1.0, 8.0), deduplicate: bool = True, return_landmarks: bool = False):
    """Find candidate K-complexes in one EEG channel.

    Parameters
    ----------
    x : array
        Single-channel EEG, band-passed 0.16-35 Hz.
    sfreq : float
        Sampling frequency (Hz).
    hypnogram : array
        One sleep-stage code per 30-s epoch (see :func:`kcdetector.io.read_hypnogram`).
    stages : tuple
        Stages to search (default: N2 only).
    window_s, step_s : float
        Sliding-window length and step (s).
    signal_unit : {"auto", "V", "uV"}
        Unit of ``x`` (see :func:`ensure_volts`).
    p2p_threshold_uv : float
        Peak-to-peak criterion of the sliding window (uV).
    landmark_band : (float, float)
        Band of the copy on which the start and end landmarks are placed (Hz).
    deduplicate : bool
        Drop a candidate whose onset repeats the previous one (the search can
        re-find the same event; 4 such repeats occur in Dataset 1).
    return_landmarks : bool
        Also return the landmark dictionaries of :func:`place_landmarks`.

    Returns
    -------
    list of (onset_s, duration_s) sorted by onset, and optionally the list of
    landmark dicts.
    """
    x = ensure_volts(np.asarray(x, dtype=float), signal_unit)
    stage = stages_per_sample(np.asarray(hypnogram), len(x), sfreq)
    x = x[:len(stage)]
    n_win, n_step, n_epoch = int(window_s * sfreq), int(step_s * sfreq), int(30 * sfreq)
    out, marks, pos = [], [], 0
    while pos < len(x):
        if stage[pos] not in stages:
            pos += n_epoch                       # skip to the next epoch
            continue
        window = x[pos:pos + n_win]
        if not passes_window_criteria(window, sfreq, p2p_threshold_uv):
            pos += n_step
            continue
        try:
            lm = place_landmarks(window, sfreq, x, pos, landmark_band=landmark_band)
        except LandmarkError:
            pos += int(window_s / 2 * sfreq)      # landmarks failed: advance half a window
            continue
        out.append(((lm["seg_start"] + lm["start"]) / sfreq, (lm["end"] - lm["start"]) / sfreq))
        marks.append(lm)
        pos = lm["seg_start"] + lm["end"] + 1     # resume after the event
    order = sorted(range(len(out)), key=lambda i: out[i])   # the search can step back: sort by onset
    out, marks = [out[i] for i in order], [marks[i] for i in order]
    if deduplicate:
        keep = [i for i in range(len(out)) if i == 0 or out[i][0] != out[i - 1][0]]
        out, marks = [out[i] for i in keep], [marks[i] for i in keep]
    return (out, marks) if return_landmarks else out
