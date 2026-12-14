"""Localizer recall against each expert's blind annotations, and the sensitivity
to the amplitude threshold.

Blind annotations: Expert C scored ExpS11-28 blind, Expert L scored ExpS36-66 blind
(the other half was scored semi-automatically, on the localizer's own candidates,
so only blind annotations give a non-circular recall).

Matching: one-to-one, maximising temporal overlap (Hungarian assignment); an
expert KC counts as found when it overlaps a candidate.

Outputs (results/localizer_recall/): localizer_recall.csv, threshold_sweep.csv,
blind_kc_amplitudes.csv
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import mne
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from common import PAPER_ID, SUBJECTS, expert_annotations, hypnogram, out_dir, read_raw
from kcdetector.localizer import find_candidates

BLIND_EXPERT = {s: "C" for s in ["ExpS11", "ExpS12", "ExpS17", "ExpS21", "ExpS28"]}
BLIND_EXPERT.update({s: "L" for s in ["ExpS36", "ExpS40", "ExpS43", "ExpS45", "ExpS66"]})
FS = 200
THRESHOLDS = [50, 60, 75, 90, 100]


def overlap_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise overlap (s) between intervals a (n x 2) and b (m x 2)."""
    lo = np.maximum(a[:, None, 0], b[None, :, 0])
    hi = np.minimum(a[:, None, 1], b[None, :, 1])
    return np.clip(hi - lo, 0, None)


def match_one_to_one(ref: np.ndarray, det: np.ndarray) -> int:
    """Number of reference intervals matched one-to-one to an overlapping detection."""
    if len(ref) == 0 or len(det) == 0:
        return 0
    ov = overlap_matrix(ref, det)
    r, c = linear_sum_assignment(-ov)
    return int((ov[r, c] > 0).sum())


def run_localizer(sig, stages, threshold):
    """Localizer with another peak-to-peak threshold (uV); intervals (start, end) in s.

    Repeated detections are kept, as in the analysis of the paper (4 at 75 uV).
    """
    c = find_candidates(sig, FS, stages, p2p_threshold_uv=threshold, deduplicate=False)
    return np.array([[o, o + d] for o, d in c]) if c else np.zeros((0, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(out_dir("localizer_recall")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mne.set_log_level("ERROR")
    rec_rows, sweep_rows, amp_rows = [], [], []
    for s in SUBJECTS:
        ex = BLIND_EXPERT[s]
        raw = read_raw(s).pick(["C4_1"])
        raw.filter(0.16, 35)
        sig = raw.get_data()[0]
        stages = hypnogram(s)
        ann = expert_annotations(s, ex, "blind")
        raw.set_annotations(ann)
        kc = np.array([[o, o + d] for o, d, desc in zip(raw.annotations.onset, raw.annotations.duration,
                                                         raw.annotations.description) if desc.startswith("KC")])
        mid_epoch = ((kc[:, 0] + kc[:, 1]) / 2 // 30).astype(int)
        in_n2 = stages[np.clip(mid_epoch, 0, len(stages) - 1)] == 2
        for (o, e), n2 in zip(kc, in_n2):
            seg = sig[int(o * FS):int(e * FS) + 1] * 1e6
            amp_rows.append(dict(subject=PAPER_ID[s], expert=ex, in_n2=bool(n2), p2p_uv=float(seg.max() - seg.min())))
        n2_min = (stages == 2).sum() * 0.5
        for thr in THRESHOLDS:
            det = run_localizer(sig, stages, thr)
            row = dict(subject=PAPER_ID[s], expert=ex, threshold_uv=thr, candidates=len(det),
                       candidates_per_n2_min=len(det) / n2_min,
                       blind_kc_n2=int(in_n2.sum()), found_n2=match_one_to_one(kc[in_n2], det),
                       blind_kc_all=len(kc), found_all=match_one_to_one(kc, det))
            sweep_rows.append(row)
            if thr == 75:
                rec_rows.append(row)
        print(s, "done")
    rec, sweep = pd.DataFrame(rec_rows), pd.DataFrame(sweep_rows)
    rec.to_csv(os.path.join(a.out, "localizer_recall.csv"), index=False)
    sweep.to_csv(os.path.join(a.out, "threshold_sweep.csv"), index=False)
    pd.DataFrame(amp_rows).to_csv(os.path.join(a.out, "blind_kc_amplitudes.csv"), index=False)
    for ex in ["C", "L"]:
        r = rec[rec.expert == ex]
        print(f"Expert {ex} blind (N2): {r.found_n2.sum()}/{r.blind_kc_n2.sum()} = {100 * r.found_n2.sum() / r.blind_kc_n2.sum():.1f}%")
    g = sweep.groupby("threshold_uv")[["found_n2", "blind_kc_n2", "candidates"]].sum()
    g["recall"] = 100 * g.found_n2 / g.blind_kc_n2
    print(g)


if __name__ == "__main__":
    main()
