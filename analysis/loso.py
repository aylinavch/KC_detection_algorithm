"""Leave-one-subject-out (LOSO) predictions for all candidates, calibration and nested LOSO.

The model (RBF-SVM, C = 2, gamma = 'scale', balanced weights) is trained on the
480-event model set of nine subjects and predicts every candidate of the tenth.

Outputs (results/loso/):
  loso_predictions.csv     decision value, calibrated P(KC) and prediction for every candidate
  summary.json             headline metrics with subject-level bootstrap 95% CIs
  nested_loso_folds.csv    per-fold hyperparameters and metrics of the nested evaluation
  reliability.csv          reliability-diagram bins
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.svm import SVC

from common import SUBJECTS, SVM_PARAMS, load_candidates, metrics, out_dir, subject_bootstrap, windows

C_GRID = [0.25, 0.5, 1, 2, 4, 8, 16]
GAMMA_GRID = [0.0005, 0.001, 0.0025, 0.005, 0.01]   # 0.0025 = 'scale' for 400 z-scored features


def loso(df: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
    """Train on the model set of 9 subjects, predict every candidate of the 10th."""
    df = df.copy()
    df["decision"], df["p_cal"] = np.nan, np.nan
    m = df.in_model_set.to_numpy()
    for s in SUBJECTS:
        tr = m & (df.Subject != s).to_numpy()
        te = (df.Subject == s).to_numpy()
        clf = SVC(**SVM_PARAMS).fit(X[tr], df.y[tr])
        df.loc[te, "decision"] = clf.decision_function(X[te])
        # Platt calibration fitted inside the training subjects only (grouped inner CV)
        cal = CalibratedClassifierCV(SVC(**SVM_PARAMS), method="sigmoid",
                                     cv=list(GroupKFold(5).split(X[tr], df.y[tr], df.Subject[tr])))
        cal.fit(X[tr], df.y[tr])
        df.loc[te, "p_cal"] = cal.predict_proba(X[te])[:, 1]
    df["pred"] = (df.decision > 0).astype(int)
    return df


def nested(df: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
    """Outer LOSO; inner grouped CV grid search over C and gamma (F1)."""
    m = df.in_model_set.to_numpy()
    d, Xm = df[m].reset_index(drop=True), X[m]
    rows, preds = [], np.zeros(len(d), int)
    for s in SUBJECTS:
        tr, te = (d.Subject != s).to_numpy(), (d.Subject == s).to_numpy()
        gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"), {"C": C_GRID, "gamma": GAMMA_GRID},
                          scoring="f1", cv=GroupKFold(9), n_jobs=-1)
        gs.fit(Xm[tr], d.y[tr], groups=d.Subject[tr])
        preds[te] = gs.predict(Xm[te])
        rows.append(dict(subject=s, C=gs.best_params_["C"], gamma=gs.best_params_["gamma"],
                         inner_f1=gs.best_score_, **metrics(d.y[te], preds[te])))
    d["pred_nested"] = preds
    return pd.DataFrame(rows), d


def reliability(y, p, bins=10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return pd.DataFrame([dict(bin_lo=edges[b], bin_hi=edges[b + 1], n=int((idx == b).sum()),
                              mean_p=float(p[idx == b].mean()) if (idx == b).any() else np.nan,
                              frac_kc=float(y[idx == b].mean()) if (idx == b).any() else np.nan)
                         for b in range(bins)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(out_dir("loso")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_candidates()
    X = windows(df)
    df = loso(df, X)
    ms = df[df.in_model_set]
    summary = {"model_set_480": metrics(ms.y, ms.pred), "model_set_480_ci": subject_bootstrap(ms, "y", "pred")}
    # per-fold mean +- SD (as in the original manuscript), SD with ddof=1
    fold = pd.DataFrame([metrics(g.y, g.pred) for _, g in ms.groupby("Subject")])
    summary["per_subject_mean_sd"] = {k: (fold[k].mean(), fold[k].std(ddof=1)) for k in ["recall", "specificity", "accuracy", "f1"]}
    summary["brier_480"] = brier_score_loss(ms.y, ms.p_cal)
    summary["fp_with_p_below_half"] = int(((ms.pred == 1) & (ms.y == 0) & (ms.p_cal < 0.5)).sum())
    folds, d = nested(df, X)
    summary["nested_480"] = metrics(d.y, d.pred_nested)
    summary["nested_480_ci"] = subject_bootstrap(d, "y", "pred_nested")
    summary["nested_params"] = folds[["subject", "C", "gamma"]].to_dict("records")
    keep = ["Subject", "onset", "duration", "Label", "y", "CG_raw", "LG_raw", "category",
            "in_model_set", "scored_by_both", "decision", "p_cal", "pred"]
    df[keep].to_csv(os.path.join(a.out, "loso_predictions.csv"), index=False)
    folds.to_csv(os.path.join(a.out, "nested_loso_folds.csv"), index=False)
    reliability(ms.y.to_numpy(), ms.p_cal.to_numpy()).to_csv(os.path.join(a.out, "reliability.csv"), index=False)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=1, default=lambda x: round(float(x), 2)))


if __name__ == "__main__":
    main()
