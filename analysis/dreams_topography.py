"""Topography of the DREAMS candidates and the effect of adding amplitude on the
false positives of Dataset 1.

(a) DREAMS: peak-to-peak amplitude from 0.3 s before to 1 s after the Cz trough on
    every available EEG derivation (FP1-A2, FP2-A1, CZ-A1, O1-A2, O2-A1; 0.3-30 Hz),
    for candidate-level TP / FP / TN / FN of the external model (trained on Dataset 1),
    and the frontopolar/central and occipital/central ratios. Mixed models with a
    random intercept per excerpt, FP as reference. Frontopolar channels also pick up
    eye movements, which limits their interpretation.
(b) Dataset 1: which false positives of the waveform model (nested LOSO) become true
    negatives when the amplitude terms are added (predictions of variants.py).
Outputs: results/dreams_topography/dreams_topography.csv, dreams_topography_stats.csv, amplitude_flips.csv
"""
from __future__ import annotations

import argparse
import os

import mne
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import DREAMS_DIR, RESULTS, load_candidates, out_dir

FS = 200
CH = ["FP1-A2", "FP2-A1", "CZ-A1", "O1-A2", "O2-A1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dreams_candidates", default=str(RESULTS / "dreams" / "dreams_candidates_lw1.csv"))
    ap.add_argument("--variants", default=str(RESULTS / "variants"))
    ap.add_argument("--out", default=str(out_dir("dreams_topography")))
    a = ap.parse_args()
    mne.set_log_level("ERROR")
    folder = str(DREAMS_DIR)
    cand = pd.read_csv(a.dreams_candidates)
    p = (cand.dec_external > 0).astype(int); y = cand.kc_cand
    cand["outcome"] = np.select([(y == 1) & (p == 1), (y == 0) & (p == 1), (y == 0) & (p == 0)], ["TP", "FP", "TN"], "FN")
    rows = []
    for k, g in cand.groupby("excerpt"):
        raw = mne.io.read_raw_edf(f"{folder}/excerpt{k}.edf", preload=True).pick(CH).filter(0.3, 30)
        X = raw.get_data()                                   # stored in uV (unit not recognised by MNE)
        cz = X[CH.index("CZ-A1")]
        for _, r in g.iterrows():
            i0, i1 = int(r.start * FS), int(r.end * FS)
            t0 = i0 + int(np.argmin(cz[i0:i1 + 1]))
            seg = X[:, max(t0 - int(0.3 * FS), 0):t0 + FS]
            amp = dict(zip(CH, np.ptp(seg, axis=1)))
            rows.append(dict(excerpt=k, outcome=r.outcome, **{f"p2p_{c}": v for c, v in amp.items()},
                             ratio_Fp_Cz=(amp["FP1-A2"] + amp["FP2-A1"]) / 2 / amp["CZ-A1"],
                             ratio_O_Cz=(amp["O1-A2"] + amp["O2-A1"]) / 2 / amp["CZ-A1"]))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "dreams_topography.csv"), index=False)
    st = []
    for f in ["p2p_CZ-A1", "ratio_Fp_Cz", "ratio_O_Cz"]:
        d = t[["excerpt", "outcome", f]].rename(columns={f: "v"})
        m = smf.mixedlm("v ~ C(outcome, Treatment('FP'))", d, groups=d.excerpt).fit(reml=True, method="lbfgs")
        for o in ["TP", "TN", "FN"]:
            key = f"C(outcome, Treatment('FP'))[T.{o}]"
            st.append(dict(feature=f, contrast=f"{o} - FP", estimate=m.params[key], p=m.pvalues[key]))
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(a.out, "dreams_topography_stats.csv"), index=False)
    print(t.groupby("outcome")[["p2p_CZ-A1", "ratio_Fp_Cz", "ratio_O_Cz"]].median().round(2))
    print(t.groupby("outcome").size())
    print(st.round(4).to_string())
    # (b) amplitude flips in Dataset 1
    d1 = load_candidates()
    w = pd.read_csv(os.path.join(a.variants, "pred_waveform_C4.csv")).iloc[:, 0].to_numpy()
    wa = pd.read_csv(os.path.join(a.variants, "pred_waveform+amplitude.csv")).iloc[:, 0].to_numpy()
    d1["w"], d1["wa"] = w, wa
    ms = d1[d1.in_model_set]
    fp = ms[(ms.y == 0) & (ms.w == 1)]; tp = ms[(ms.y == 1) & (ms.w == 1)]
    allfp = d1[(d1.y == 0) & (d1.w == 1)]
    flips = dict(model_set_FP=len(fp), FP_to_TN=int((fp.wa == 0).sum()),
                 FP_to_TN_by_category=fp[fp.wa == 0].category.value_counts().to_dict(),
                 FP_by_category=fp.category.value_counts().to_dict(),
                 model_set_TP=len(tp), TP_to_FN=int((tp.wa == 0).sum()),
                 all_candidates_FP=len(allfp), all_FP_to_TN=int((allfp.wa == 0).sum()),
                 new_FP_all=int(((d1.y == 0) & (d1.w == 0) & (d1.wa == 1)).sum()))
    pd.Series(flips).to_csv(os.path.join(a.out, "amplitude_flips.csv"))
    print(flips)


if __name__ == "__main__":
    main()
