"""Shared paths, data access and metrics for the analyses of the paper.

Data locations
--------------
``labels/`` (in this repository)
    The published label tables (candidates, expert marks, re-scoring).
``$KC_DATA`` (default: ``<repo>/data``, not distributed)
    ``dataset1/raw/<recording>.vhdr``          EEG of Dataset 1 (Forcato et al.; on request)
    ``dataset1/hypnograms/<recording>_scoring.txt``  their sleep scoring (30-s epochs)
    ``dreams/``                                 the DREAMS K-complex database (public)
``$KC_RESULTS`` (default: ``<repo>/results``)
    One sub-folder per analysis script; ``extract_windows.py`` must run first.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))            # make the kcdetector package importable without installing

LABELS = REPO / "labels"
DATA = Path(os.environ.get("KC_DATA", REPO / "data")).expanduser()
RESULTS = Path(os.environ.get("KC_RESULTS", REPO / "results")).expanduser()
DREAMS_DIR = DATA / "dreams"

#: Recordings of Dataset 1 analysed in the paper, in table order.
SUBJECTS = ["ExpS11", "ExpS12", "ExpS17", "ExpS21", "ExpS28",
            "ExpS36", "ExpS40", "ExpS43", "ExpS45", "ExpS66"]
#: Subject codes used in the paper (S29 = ExpS37 was excluded: 6 min of N2).
PAPER_ID = {"ExpS11": "S23", "ExpS12": "S24", "ExpS17": "S25", "ExpS21": "S26", "ExpS28": "S27",
            "ExpS36": "S28", "ExpS40": "S30", "ExpS43": "S31", "ExpS45": "S32", "ExpS66": "S33"}
FS = 200
SAMPLE_COLS = [f"sample{i + 1}" for i in range(2 * FS)]
SVM_PARAMS = dict(C=2.0, kernel="rbf", gamma="scale", class_weight="balanced")


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def raw_path(recording: str) -> Path:
    return DATA / "dataset1" / "raw" / f"{recording}.vhdr"


def hypnogram_path(recording: str) -> Path:
    return DATA / "dataset1" / "hypnograms" / f"{recording}_scoring.txt"


def hypnogram(recording: str) -> np.ndarray:
    """Sleep stage per 30-s epoch (2 = N2)."""
    return np.loadtxt(hypnogram_path(recording), usecols=0)


def n2_minutes(recording: str) -> float:
    return float((hypnogram(recording) == 2).sum() * 0.5)


def out_dir(name: str) -> Path:
    """Results folder of one analysis (created if needed)."""
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_raw(recording: str, channels=None) -> mne.io.Raw:
    """Load a Dataset 1 recording (BrainVision), optionally keeping only ``channels``."""
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_brainvision(raw_path(recording), preload=True)
    return raw.pick(channels) if channels else raw


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def row_zscore(X: np.ndarray) -> np.ndarray:
    """Standardise every window (row) to zero mean and unit variance."""
    return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


def agreement_category(cg, lg) -> str:
    """Agreement category of a candidate (Both KC, Both non-KC, Disagreement, Not scored)."""
    if pd.isna(cg) and pd.isna(lg):
        return "Not scored"
    if cg == lg:
        return "Both KC" if cg == 1 else "Both non-KC"
    return "Disagreement"


def load_candidates(with_windows: bool = True) -> pd.DataFrame:
    """All 3571 localizer candidates of Dataset 1 with their labels.

    Columns used by the analyses: ``Subject`` (recording code), ``onset``,
    ``duration``, ``trough_s``, ``Label`` (reference label, ``KC``/``noKC``), ``y``,
    ``CG_raw``/``LG_raw`` (Expert C / L: 1 KC, 0 non-KC, NaN no mark), ``category``,
    ``in_model_set`` (the 480 training events), ``scored_by_both`` (the 476 marked
    candidates) and, with ``with_windows``, the 400 samples of the C4 model window
    (``sample1`` ... ``sample400``, uV), produced by ``extract_windows.py``.
    """
    c = pd.read_csv(LABELS / "candidates.csv")
    code = {"KC": 1.0, "non-KC": 0.0}
    df = pd.DataFrame({
        "candidate_id": c.candidate_id, "Subject": c.recording, "onset": c.onset_s, "duration": c.duration_s,
        "trough_s": c.trough_s, "Label": c.reference_label.map({"KC": "KC", "non-KC": "noKC"}),
        "CG_raw": c.expert_C.map(code), "LG_raw": c.expert_L.map(code),
    })
    df["Flag"] = c.in_model_set.astype(float)
    df["y"] = (df.Label == "KC").astype(int)
    df["in_model_set"] = c.in_model_set == 1
    df["category"] = [agreement_category(a, b) for a, b in zip(df.CG_raw, df.LG_raw)]
    assert (df.category == c.category).all()
    df["scored_by_both"] = df.CG_raw.notna() & df.LG_raw.notna()
    if with_windows:
        z = np.load(RESULTS / "extract_windows" / "model_windows.npz")
        assert (z["candidate_id"] == df.candidate_id.to_numpy()).all()
        df = pd.concat([pd.DataFrame(z["windows"], columns=SAMPLE_COLS), df], axis=1)
    return df


def expert_annotations(recording: str, scorer: str, condition: str) -> mne.Annotations:
    """Marks of Expert ``scorer`` (C or L) in ``condition`` ('blind' or 'semiauto') as MNE annotations.

    Onsets are in seconds from the start of the recording; descriptions are
    ``KC`` or ``noKC``.
    """
    m = pd.read_csv(LABELS / "expert_marks.csv")
    cond = {"semiauto": "semiautomatic"}.get(condition, condition)
    m = m[(m.recording == recording) & (m.scorer == scorer) & (m.condition == cond)]
    return mne.Annotations(m.onset_s.to_numpy(), m.duration_s.to_numpy(),
                           m.label.map({"KC": "KC", "non-KC": "noKC"}).to_list())


def load_rescoring() -> pd.DataFrame:
    """Re-scoring table joined to the candidates (columns F, C, L as 1/0, plus confidence)."""
    rs = pd.read_csv(LABELS / "rescoring.csv")
    d = load_candidates(with_windows=False).set_index("candidate_id")
    for k in ["F", "C", "L"]:
        rs[k] = rs[k].map({"KC": 1, "non-KC": 0})
        rs[f"{k}_conf"] = rs.pop(f"{k}_confidence")
    rs = rs.join(d[["Subject", "onset", "duration", "Label", "CG_raw", "LG_raw", "category", "Flag"]], on="candidate_id")
    rs["outcome"] = rs.pop("loso_outcome")
    rs["truth"] = (rs.Label == "KC").astype(int)
    return rs


def windows(df: pd.DataFrame) -> np.ndarray:
    """Row-wise z-scored model input (n x 400)."""
    return row_zscore(df[SAMPLE_COLS].to_numpy(float))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics(y, p) -> dict:
    """Recall, specificity, precision, accuracy, F1 (in %) and counts."""
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    div = lambda a, b: 100 * a / b if b else np.nan
    return dict(TP=tp, TN=tn, FP=fp, FN=fn, recall=div(tp, tp + fn), specificity=div(tn, tn + fp),
                precision=div(tp, tp + fp), accuracy=div(tp + tn, tp + tn + fp + fn), f1=div(2 * tp, 2 * tp + fp + fn))


def subject_bootstrap(df: pd.DataFrame, ycol: str, pcol: str, n_boot: int = 10000, seed: int = 1) -> dict:
    """95% CIs by resampling subjects with replacement (pooled metrics per resample)."""
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in df.groupby("Subject")}
    names = list(groups)
    out = {k: [] for k in ["recall", "specificity", "precision", "accuracy", "f1"]}
    for _ in range(n_boot):
        sample = pd.concat([groups[names[i]] for i in rng.integers(0, len(names), len(names))])
        m = metrics(sample[ycol], sample[pcol])
        for k in out:
            out[k].append(m[k])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in out.items()}
