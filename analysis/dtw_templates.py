"""Distance of each event to KC and non-KC templates, and heterogeneity of the
false positives.

Templates are DTW barycenters (DBA) of the training subjects' KC and non-KC events
in each LOSO fold, so a held-out event is never part of its own template. Windows
are taken at 100 Hz, either z-scored (the model input) or in microvolts (amplitude
kept). Distance: DTW with a Sakoe-Chiba band of 0.2 s. Template index =
d(non-KC template) - d(KC template); positive means closer to the KC template.
Statistics: mixed models (index ~ outcome, random intercept per subject, FP as
reference); heterogeneity of FPs by comparing 1- and 2-component Gaussian mixtures (BIC).
Outputs: results/dtw_templates/dtw_template_index.csv, dtw_stats.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.mixture import GaussianMixture
from tslearn.barycenters import dtw_barycenter_averaging
from tslearn.metrics import cdist_dtw

from common import RESULTS, SAMPLE_COLS, SUBJECTS, load_candidates, out_dir, row_zscore

RADIUS = 20   # samples at 100 Hz = 0.2 s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", default=str(RESULTS / "loso"))
    ap.add_argument("--out", default=str(out_dir("dtw_templates")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load_candidates()
    pred = pd.read_csv(os.path.join(a.loso, "loso_predictions.csv"))
    d["pred"] = pred.pred.values
    ms = d[d.in_model_set].copy()
    ms["outcome"] = np.select([(ms.y == 1) & (ms.pred == 1), (ms.y == 0) & (ms.pred == 1), (ms.y == 0) & (ms.pred == 0)],
                              ["TP", "FP", "TN"], "FN")
    raw = ms[SAMPLE_COLS].to_numpy(float)[:, ::2]
    reps = {"zscored": row_zscore(raw), "microvolts": raw}
    for name, X in reps.items():
        idx = np.zeros(len(ms))
        for s in SUBJECTS:
            tr = (ms.Subject != s).to_numpy(); te = ~tr
            tmpl = {c: dtw_barycenter_averaging(X[tr & (ms.y.values == c)][:, :, None], max_iter=10,
                                                init_barycenter=X[tr & (ms.y.values == c)].mean(0)[:, None])
                    for c in (0, 1)}
            dist = {c: cdist_dtw(X[te][:, :, None], tmpl[c][None], global_constraint="sakoe_chiba",
                                 sakoe_chiba_radius=RADIUS)[:, 0] for c in (0, 1)}
            idx[te] = dist[0] - dist[1]
        ms[f"index_{name}"] = idx
    ms[["Subject", "onset", "category", "outcome", "index_zscored", "index_microvolts"]].to_csv(
        os.path.join(a.out, "dtw_template_index.csv"), index=False)
    rows = []
    for name in reps:
        col = f"index_{name}"
        m = smf.mixedlm(f"{col} ~ C(outcome, Treatment('FP'))", ms, groups=ms.Subject).fit(reml=True, method="lbfgs")
        for o in ["TP", "TN", "FN"]:
            k = f"C(outcome, Treatment('FP'))[T.{o}]"
            rows.append(dict(representation=name, contrast=f"{o} - FP", estimate=m.params[k], p=m.pvalues[k]))
        fp = ms.loc[ms.outcome == "FP", col].to_numpy()[:, None]
        bic = [GaussianMixture(k, n_init=10, random_state=0).fit(fp).bic(fp) for k in (1, 2)]
        rows.append(dict(representation=name, contrast="FP mixture: BIC(1) - BIC(2)", estimate=bic[0] - bic[1], p=np.nan))
        for o in ["TP", "FP", "TN", "FN"]:
            v = ms.loc[ms.outcome == o, col]
            rows.append(dict(representation=name, contrast=f"{o}: median index (% closer to KC template)",
                             estimate=v.median(), p=100 * (v > 0).mean()))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(a.out, "dtw_stats.csv"), index=False)
    print(st.round(4).to_string())
    print(ms.groupby("outcome")[["index_zscored", "index_microvolts"]].describe().round(2).T)


if __name__ == "__main__":
    main()
