"""Localizer checks.

(a) Landmark band: the localizer band-passes each 3-s window to place
    the event landmarks (preceding maximum, start, end); the amplitude and polarity
    criteria use the 0.16-35 Hz signal. The landmark band (1-8 Hz) is replaced by
    0.5-4, 0.5-8 and 1-4 Hz and recall against the blind annotations (N2) is recomputed.
(b) DREAMS: for every Expert-1 N2 KC that the localizer misses,
    report which criterion fails (peak-to-peak >= 75 uV, minimum before maximum,
    minimum-to-maximum < 1 s, within a 1-s window) and its duration.
Outputs: results/localizer_checks/localizer_band.csv, dreams_missed_kc.csv
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import mne
import numpy as np
import pandas as pd

from common import DREAMS_DIR, PAPER_ID, RESULTS, SUBJECTS, expert_annotations, hypnogram, out_dir, read_raw
from dreams import hypno_30s, load_annot, stage_of
from kcdetector.localizer import find_candidates
from localizer_recall import BLIND_EXPERT, match_one_to_one

FS = 200
BANDS = [(1, 8), (0.5, 4), (0.5, 8), (1, 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dreams_candidates", default=str(RESULTS / "dreams" / "dreams_candidates_lw1.csv"))
    ap.add_argument("--out", default=str(out_dir("localizer_checks")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mne.set_log_level("ERROR")
    # (a) landmark band
    rows = []
    for s in SUBJECTS:
        raw = read_raw(s).pick(["C4_1"]).filter(0.16, 35)
        sig = raw.get_data()[0]
        stages = hypnogram(s)
        ann = expert_annotations(s, BLIND_EXPERT[s], "blind")
        kc = np.array([[o, o + d] for o, d, desc in zip(ann.onset, ann.duration, ann.description) if desc.startswith("KC")])
        kc = kc[stages[np.clip(((kc[:, 0] + kc[:, 1]) / 2 // 30).astype(int), 0, len(stages) - 1)] == 2]
        for band in BANDS:
            c = find_candidates(sig, FS, stages, landmark_band=band, deduplicate=False)
            det = np.array([[o, o + d] for o, d in c])
            rows.append(dict(subject=PAPER_ID[s], band=f"{band[0]}-{band[1]} Hz", candidates=len(det),
                             median_duration=float(np.median(det[:, 1] - det[:, 0])),
                             blind_kc_n2=len(kc), found=match_one_to_one(kc, det)))
    b = pd.DataFrame(rows)
    b.to_csv(os.path.join(a.out, "localizer_band.csv"), index=False)
    g = b.groupby("band", sort=False).agg(candidates=("candidates", "sum"), found=("found", "sum"),
                                          blind_kc=("blind_kc_n2", "sum"), median_duration=("median_duration", "median"))
    g["recall"] = 100 * g.found / g.blind_kc
    print(g.round(3))
    # (b) DREAMS missed KCs
    folder = str(DREAMS_DIR)
    cand = pd.read_csv(a.dreams_candidates)
    miss = []
    for k in range(1, 11):
        stages = hypno_30s(f"{folder}/Hypnogram_excerpt{k}.txt")
        ref = load_annot(f"{folder}/Visual_scoring1_excerpt{k}.txt"); ref = ref[stage_of(ref, stages) == "2"]
        det = cand.loc[cand.excerpt == k, ["start", "end"]].to_numpy()
        ov = np.clip(np.minimum(ref[:, None, 1], det[None, :, 1]) - np.maximum(ref[:, None, 0], det[None, :, 0]), 0, None) if len(det) else np.zeros((len(ref), 0))
        hit = np.zeros(len(ref), bool)
        if len(det):
            from scipy.optimize import linear_sum_assignment
            r, c = linear_sum_assignment(-ov); hit[r[ov[r, c] > 0]] = True
        if hit.all():
            continue
        raw = mne.io.read_raw_edf(f"{folder}/excerpt{k}.edf", preload=True)
        x = raw.copy().filter(0.3, 30, picks="CZ-A1").get_data(picks="CZ-A1").flatten()   # uV
        for (o, e), h in zip(ref, hit):
            if h:
                continue
            seg = x[int(o * FS):int(e * FS) + 1]
            imn, imx = int(np.argmin(seg)), int(np.argmax(seg))
            # best 1-s window around the annotation
            best = max((np.ptp(x[i:i + FS]) for i in range(int((o - 0.5) * FS), int(e * FS))), default=np.nan)
            overl = bool((ov[list(ref[:, 0]).index(o)] > 0).any()) if len(det) else False
            miss.append(dict(excerpt=k, onset=o, duration=e - o, p2p_annotation=float(np.ptp(seg)), max_p2p_1s=float(best),
                             min_before_max=imn < imx, min_to_max_s=(imx - imn) / FS, overlaps_used_candidate=overl))
    md = pd.DataFrame(miss)
    md.to_csv(os.path.join(a.out, "dreams_missed_kc.csv"), index=False)
    print(md.round(3).to_string())


if __name__ == "__main__":
    main()
