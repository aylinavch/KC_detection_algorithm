"""Inter-rater agreement between Experts C and L in Dataset 1, per subject.

Two statistics:
  * event-level F1 between the two experts' KC annotations in N2 (one-to-one matching
    of overlapping intervals, Hungarian assignment); this uses every KC each expert
    marked, whatever the labeling condition;
  * Cohen's kappa over the localizer candidates labeled by both experts (KC / non-KC).
Output: results/agreement/agreement_dataset1.csv
"""
from __future__ import annotations

import argparse
import os

import mne
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score

from common import PAPER_ID, SUBJECTS, expert_annotations, hypnogram, load_candidates, out_dir

BLIND_C = ["ExpS11", "ExpS12", "ExpS17", "ExpS21", "ExpS28"]   # C blind, L semi-automatic; reversed for the rest


def kc_intervals(ann: mne.Annotations, stages: np.ndarray) -> np.ndarray:
    """KC marks (start, end) whose midpoint falls in an N2 epoch."""
    iv = np.array([[o, o + d] for o, d, desc in zip(ann.onset, ann.duration, ann.description)
                   if desc.startswith("KC")]).reshape(-1, 2)
    mid = ((iv[:, 0] + iv[:, 1]) / 2 // 30).astype(int)
    return iv[stages[np.clip(mid, 0, len(stages) - 1)] == 2]


def n_matched(a: np.ndarray, b: np.ndarray) -> int:
    if len(a) == 0 or len(b) == 0:
        return 0
    ov = np.clip(np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    r, c = linear_sum_assignment(-ov)
    return int((ov[r, c] > 0).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(out_dir("agreement")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mne.set_log_level("ERROR")
    d = load_candidates()
    rows = []
    for s in SUBJECTS:
        stages = hypnogram(s)
        c_cond, l_cond = ("blind", "semiauto") if s in BLIND_C else ("semiauto", "blind")
        c = kc_intervals(expert_annotations(s, "C", c_cond), stages)
        l = kc_intervals(expert_annotations(s, "L", l_cond), stages)
        m = n_matched(c, l)
        g = d[(d.Subject == s) & d.scored_by_both]
        rows.append(dict(subject=PAPER_ID[s], C_condition=c_cond, L_condition=l_cond, C_kc=len(c), L_kc=len(l),
                         matched=m, event_f1=200 * m / (len(c) + len(l)) if len(c) + len(l) else np.nan,
                         candidates_both=len(g), kappa=cohen_kappa_score(g.CG_raw.astype(int), g.LG_raw.astype(int)),
                         pct_agree=100 * (g.CG_raw == g.LG_raw).mean()))
    out = pd.DataFrame(rows)
    tot = dict(subject="All", C_kc=out.C_kc.sum(), L_kc=out.L_kc.sum(), matched=out.matched.sum())
    tot["event_f1"] = 200 * tot["matched"] / (tot["C_kc"] + tot["L_kc"])
    b = d[d.scored_by_both]
    tot.update(candidates_both=len(b), kappa=cohen_kappa_score(b.CG_raw.astype(int), b.LG_raw.astype(int)),
               pct_agree=100 * (b.CG_raw == b.LG_raw).mean())
    out = pd.concat([out, pd.DataFrame([tot])], ignore_index=True)
    out.to_csv(os.path.join(a.out, "agreement_dataset1.csv"), index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
