"""Preparation, checks and saving of one labeling session (no GUI code here).

Labeling modes
--------------
blind
    The scorer browses the N2 epochs and marks KCs (``KC``) and non-KC slow waves
    (``noKC``) without algorithmic guidance. The tool asks for as many ``noKC``
    as ``KC`` marks.
semiauto
    The localizer candidates are shown as ``noKC`` annotations. The scorer confirms
    a candidate as KC by drawing a ``KC`` annotation that covers the candidate's
    onset; when the session is saved, the confirmed candidate is relabeled ``KC``
    (keeping the candidate's onset and duration). Unconfirmed candidates stay ``noKC``, i.e.
    they are non-KC by default. The scorer may also add KCs that the localizer missed.
auto
    Like ``semiauto``, but candidates that a trained classifier accepts are shown as
    ``KC`` and the others as ``noKC``; the scorer reviews and corrects them.

Files are saved in MNE's annotation text format as
``<subject>_annotations_<scorer>_<mode>.txt``; a previous file is renamed
``..._old.txt`` before it is overwritten.
"""
from __future__ import annotations

import re
from typing import Callable

import mne
import numpy as np

from kcdetector.io import read_hypnogram, read_recording
from kcdetector.labeling.config import LabelingConfig
from kcdetector.localizer import find_candidates

KC_RE = re.compile(r"^KC(?:_\w+)?$")
NOKC_RE = re.compile(r"^noKC(?:_\w+)?$")
MODES = ("blind", "semiauto", "auto")

Ask = Callable[[str], str]


# --------------------------------------------------------------------------- #
# Recording
# --------------------------------------------------------------------------- #
def filter_by_type(raw: mne.io.Raw, channels: dict, bands: dict) -> mne.io.Raw:
    """Band-pass EEG, EOG and EMG channels with their own bands (zero-phase FIR, MNE defaults)."""
    raw = raw.copy()
    for kind in ("eeg", "emg", "eog"):
        if channels[kind]:
            raw.filter(l_freq=bands[kind][0], h_freq=bands[kind][1], picks=channels[kind])
    return raw


def display_montage(raw: mne.io.Raw, channels: dict, eeg_channels: list[str]) -> mne.io.RawArray:
    """Reduce the recording to the channels shown to the scorer: EOG, the selected EEG, EMG.

    The first EOG and the first EMG channel are shown, as in the sessions of the paper.
    """
    data = [raw.get_data(picks=[channels["eog"][0]])[0]]
    data += [raw.get_data(picks=[c])[0] for c in eeg_channels]
    data += [raw.get_data(picks=[channels["emg"][0]])[0]]
    names = ["EOG"] + list(eeg_channels) + ["EMG"]
    types = ["eog"] + ["eeg"] * len(eeg_channels) + ["emg"]
    info = mne.create_info(names, sfreq=raw.info["sfreq"], ch_types=types)
    info.set_meas_date(raw.info["meas_date"])
    out = mne.io.RawArray(np.vstack(data), info, verbose="ERROR")
    out.set_annotations(raw.annotations)
    return out


def stage_annotations(raw: mne.io.Raw, hypnogram: np.ndarray, epoch_s: int = 30) -> mne.Annotations:
    """One annotation per 30-s epoch, described by its stage code (e.g. ``"2.0"``)."""
    n_epochs = len(hypnogram)
    if n_epochs != int(len(raw.times) // (raw.info["sfreq"] * epoch_s)):
        raise ValueError("the hypnogram and the recording have different numbers of epochs")
    return mne.Annotations(onset=np.arange(n_epochs) * epoch_s, duration=np.full(n_epochs, epoch_s),
                           description=[str(float(s)) for s in hypnogram], orig_time=raw.info["meas_date"])


def event_annotations(raw: mne.io.Raw, events, descriptions) -> mne.Annotations:
    """Annotations for (onset, duration) events."""
    events = list(events)
    return mne.Annotations(onset=[e[0] for e in events], duration=[e[1] for e in events],
                           description=list(descriptions), orig_time=raw.info["meas_date"])


# --------------------------------------------------------------------------- #
# Annotation handling
# --------------------------------------------------------------------------- #
def kc_labels(ann: mne.Annotations) -> mne.Annotations:
    """Keep only ``KC`` and ``noKC`` annotations (KCs first)."""
    kc = [i for i, d in enumerate(ann.description) if KC_RE.match(d)]
    nokc = [i for i, d in enumerate(ann.description) if NOKC_RE.match(d)]
    idx = kc + nokc
    return mne.Annotations(ann.onset[idx], ann.duration[idx], ann.description[idx], orig_time=ann.orig_time)


def count_labels(ann: mne.Annotations) -> tuple[int, int]:
    """Number of ``KC`` and ``noKC`` annotations."""
    return (sum(bool(KC_RE.match(d)) for d in ann.description),
            sum(bool(NOKC_RE.match(d)) for d in ann.description))


def drop_repeated_onsets(ann: mne.Annotations) -> mne.Annotations:
    """Drop an annotation whose onset equals the previous one (in the stored order)."""
    keep = [i for i in range(len(ann)) if i == 0 or ann.onset[i] != ann.onset[i - 1]]
    return mne.Annotations(ann.onset[keep], ann.duration[keep], ann.description[keep], orig_time=ann.orig_time)


def merge_confirmations(ann: mne.Annotations) -> mne.Annotations:
    """Turn every ``noKC`` candidate confirmed by an overlapping ``KC`` mark into ``KC``.

    A ``KC`` mark confirms the first not yet confirmed ``noKC`` candidate whose
    onset lies inside the mark; the mark is then removed and the candidate (with
    its own onset and duration) is relabeled ``KC``. Unmatched ``KC`` marks are kept
    as added KCs.
    """
    drop, confirmed = [], []
    for i in range(len(ann)):
        if not KC_RE.match(ann.description[i]):
            continue
        for j in range(len(ann)):
            if j in confirmed:
                continue
            if NOKC_RE.match(ann.description[j]) and ann.onset[i] <= ann.onset[j] < ann.onset[i] + ann.duration[i]:
                confirmed.append(j)
                drop.append(i)
                break
    keep = [k for k in range(len(ann)) if k not in set(drop) | set(confirmed)]
    onset = list(ann.onset[keep]) + list(ann.onset[confirmed])
    duration = list(ann.duration[keep]) + list(ann.duration[confirmed])
    desc = list(ann.description[keep]) + ["KC"] * len(confirmed)
    return mne.Annotations(onset, duration, desc, orig_time=ann.orig_time)


# --------------------------------------------------------------------------- #
# Session
# --------------------------------------------------------------------------- #
def prepare(subject: str, cfg: LabelingConfig, mode: str) -> mne.io.RawArray:
    """Load, filter and annotate a recording for labeling in ``mode``."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    raw, channels = read_recording(cfg.recording(subject))
    raw = filter_by_type(raw, channels, cfg.bands)
    raw = display_montage(raw, channels, cfg.eeg_channels)
    hyp = read_hypnogram(cfg.hypnogram(subject))
    ann = stage_annotations(raw, hyp)

    if mode in ("semiauto", "auto"):
        x = raw.get_data(picks=[cfg.eeg_channels[0]])[0]
        cands = find_candidates(x, raw.info["sfreq"], hyp)
        if mode == "semiauto":
            ann = event_annotations(raw, cands, ["noKC"] * len(cands)) + ann
        else:
            if cfg.model is None:
                raise ValueError("the automatic mode needs 'model' in the configuration file")
            from kcdetector.classifier import KComplexClassifier, extract_windows
            clf = KComplexClassifier.load(cfg.model)
            W = extract_windows(x, raw.info["sfreq"], candidates=cands)
            ok = ~np.isnan(W).any(axis=1)
            is_kc = np.zeros(len(cands), bool)
            is_kc[ok] = clf.predict(W[ok]) == 1
            ann = event_annotations(raw, cands, ["KC" if k else "noKC" for k in is_kc]) + ann

    raw.set_annotations(ann)
    return raw


def load_previous(raw: mne.io.Raw, path, ask: Ask = input) -> mne.io.Raw:
    """Offer to continue from a previous annotation file of the same scorer and mode."""
    if not path.exists():
        print("\nNo previous annotation file was found.\n")
        return raw
    if ask('\nA previous annotation file was found.\nType "y" to load it and continue labeling: ').lower() != "y":
        return raw
    old = kc_labels(mne.read_annotations(path, sfreq=raw.info["sfreq"]))
    raw = raw.copy()
    raw.set_annotations(old + raw.annotations)
    return raw


def ready_to_save(after: mne.Annotations, before: mne.Annotations, mode: str, ask: Ask = input) -> bool:
    """Checks after the browser is closed. Returns False when the scorer wants to keep labeling."""
    if after == before:
        print("\nNo events were labeled in this file.\n")
        return ask('Do you want to finish labeling? (type "n" to label this file again): ').lower() != "n"
    n_kc, n_nokc = count_labels(after)
    if mode == "blind" and n_kc != n_nokc:
        print(f"\nWARNING: {n_kc} KC and {n_nokc} noKC labels; the blind protocol asks for equal numbers.\n")
        return ask('Type "y" to add the missing labels: ').lower() != "y"
    if mode in ("semiauto", "auto") and n_kc < int(0.1 * n_nokc):
        print(f"\nWARNING: only {n_kc} KC labels for {n_nokc} candidates.\n")
        return ask('Type "y" to add more KC labels: ').lower() != "y"
    return True


def save(annotations: mne.Annotations, path, mode: str) -> mne.Annotations:
    """Write the KC/noKC labels (semi-automatic confirmations merged); keep the old file as ``_old``."""
    ann = kc_labels(annotations)
    if mode in ("semiauto", "auto"):
        ann = merge_confirmations(ann)
    if path.exists():
        path.replace(path.with_name(path.stem + "_old.txt"))
    print(f"\nSaving labels in {path} ...")
    ann.save(str(path), overwrite=True)
    return ann
