"""SVM vs experts on identical events, realistic prevalence, hard negatives.

Uses the LOSO predictions of loso.py (every candidate is predicted by a model that
never saw its subject).

Outputs (results/experts_vs_svm/):
  experts_vs_svm.csv       metrics with subject-level bootstrap 95% CIs on the 476 marked
                           candidates and on the 224 disagreement events
  paired_tests.csv         paired permutation tests SVM vs each expert
  kappa.csv                pairwise Cohen's kappa (C, L, SVM) with bootstrap CIs
  end_to_end_subjects.csv  per-subject precision/recall/F1 and detections per N2 minute
  pr_curve.csv             precision-recall curve over all candidates
  negatives_sensitivity.csv  alternative negative-sampling schemes
  summary.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, cohen_kappa_score, precision_recall_curve
from sklearn.svm import SVC

from common import (PAPER_ID, RESULTS, SUBJECTS, SVM_PARAMS, load_candidates, metrics, n2_minutes, out_dir,
                    subject_bootstrap, windows)

N_BOOT, N_PERM, SEED = 10000, 10000, 20261206


def paired_permutation(d: pd.DataFrame, a: str, b: str, stat: str, rng) -> tuple[float, float]:
    """Swap the two raters' predictions event-wise at random; two-sided p for metric difference."""
    obs = metrics(d.y, d[a])[stat] - metrics(d.y, d[b])[stat]
    A, B, y = d[a].to_numpy(), d[b].to_numpy(), d.y.to_numpy()
    count = 0
    for _ in range(N_PERM):
        swap = rng.random(len(d)) < 0.5
        pa, pb = np.where(swap, B, A), np.where(swap, A, B)
        diff = metrics(y, pa)[stat] - metrics(y, pb)[stat]
        count += abs(diff) >= abs(obs) - 1e-12
    return obs, (count + 1) / (N_PERM + 1)


def kappa_ci(d: pd.DataFrame, a: str, b: str, rng) -> tuple[float, float, float]:
    groups = [g for _, g in d.groupby("Subject")]
    vals = []
    for _ in range(2000):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(cohen_kappa_score(s[a], s[b]))
    return cohen_kappa_score(d[a], d[b]), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def row(name: str, d: pd.DataFrame, col: str) -> dict:
    m = metrics(d.y, d[col])
    ci = subject_bootstrap(d, "y", col, n_boot=N_BOOT)
    return dict(set=name, rater=col, n=len(d), prevalence=100 * d.y.mean(), **m,
                **{f"{k}_lo": v[0] for k, v in ci.items()}, **{f"{k}_hi": v[1] for k, v in ci.items()})


def alt_negatives(df: pd.DataFrame, X: np.ndarray, scheme: str, rng) -> pd.Series:
    """LOSO decision values when the 240 negatives are sampled with another scheme."""
    train = np.zeros(len(df), bool)
    for s in SUBJECTS:
        kc = np.where((df.Subject == s) & (df.y == 1))[0]
        neg = np.where((df.Subject == s) & (df.y == 0))[0]
        if scheme == "random":                          # uniform over all non-KC candidates
            pick = rng.choice(neg, len(kc), replace=False)
        else:                                           # all expert-rejected (incl. A-rejected) first
            rej = neg[df.category.values[neg] != "Not scored"]
            rest = np.setdiff1d(neg, rej)
            pick = rej if len(rej) >= len(kc) else np.concatenate([rej, rng.choice(rest, len(kc) - len(rej), replace=False)])
            pick = rng.choice(pick, len(kc), replace=False) if len(pick) > len(kc) else pick
        train[kc] = True
        train[pick] = True
    dec = np.full(len(df), np.nan)
    for s in SUBJECTS:
        tr = train & (df.Subject != s).to_numpy()
        te = (df.Subject == s).to_numpy()
        dec[te] = SVC(**SVM_PARAMS).fit(X[tr], df.y[tr]).decision_function(X[te])
    return pd.Series(dec, index=df.index), pd.Series(train, index=df.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", default=str(RESULTS / "loso"))
    ap.add_argument("--out", default=str(out_dir("experts_vs_svm")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = load_candidates()
    pred = pd.read_csv(os.path.join(a.loso, "loso_predictions.csv"))
    assert (pred.onset.values == df.onset.values).all()
    df["SVM"], df["decision"] = pred.pred.values, pred.decision.values
    df["C"], df["L"] = df.CG_raw, df.LG_raw
    summary = {}

    # --- 5. Experts vs SVM on identical events --------------------------------
    both = df[df.scored_by_both].copy()
    both[["C", "L"]] = both[["C", "L"]].astype(int)
    dis = both[both.category == "Disagreement"]
    rows = [row("476 scored by both", both, r) for r in ["C", "L", "SVM"]]
    rows += [row("224 disagreement (vs Expert A)", dis, r) for r in ["C", "L", "SVM"]]
    ms = df[df.in_model_set]
    rows.append(row("480 model set (original)", ms, "SVM"))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "experts_vs_svm.csv"), index=False)
    tests = []
    for setname, d in [("476", both), ("224", dis)]:
        for e in ["C", "L"]:
            for stat in ["accuracy", "f1"]:
                diff, p = paired_permutation(d, "SVM", e, stat, rng)
                tests.append(dict(set=setname, comparison=f"SVM - {e}", stat=stat, diff=diff, p=p))
    pd.DataFrame(tests).to_csv(os.path.join(a.out, "paired_tests.csv"), index=False)
    kap = [dict(pair=f"{x}-{y}", **dict(zip(["kappa", "lo", "hi"], kappa_ci(both, x, y, rng))))
           for x, y in [("C", "L"), ("C", "SVM"), ("L", "SVM")]]
    pd.DataFrame(kap).to_csv(os.path.join(a.out, "kappa.csv"), index=False)
    ns = df[df.in_model_set & (df.category == "Not scored")]
    summary["not_scored_in_480"] = dict(n=len(ns), svm_kc=int(ns.SVM.sum()))

    # --- 6. Realistic prevalence (all candidates; unscored = non-KC) ----------
    summary["all_candidates"] = dict(n=len(df), kc=int(df.y.sum()), prevalence=100 * df.y.mean(), **metrics(df.y, df.SVM))
    summary["all_candidates_ci"] = subject_bootstrap(df, "y", "SVM", n_boot=2000)
    e2e = []
    for s, g in df.groupby("Subject"):
        mins = n2_minutes(s)
        e2e.append(dict(subject=PAPER_ID[s], n2_min=mins, candidates=len(g), consensus_kc=int(g.y.sum()),
                        svm_detections=int(g.SVM.sum()), kc_per_min=g.y.sum() / mins,
                        detections_per_min=g.SVM.sum() / mins, **metrics(g.y, g.SVM)))
    pd.DataFrame(e2e).to_csv(os.path.join(a.out, "end_to_end_subjects.csv"), index=False)
    prec, rec, thr = precision_recall_curve(df.y, df.decision)
    pd.DataFrame(dict(precision=prec[:-1], recall=rec[:-1], threshold=thr)).iloc[::5].to_csv(
        os.path.join(a.out, "pr_curve.csv"), index=False)
    summary["average_precision"] = average_precision_score(df.y, df.decision)
    summary["chance_ap"] = df.y.mean()
    # operating points: precision at fixed recall
    summary["precision_at_recall"] = {str(r): float(prec[:-1][rec[:-1] >= r].max()) for r in [0.5, 0.6, 0.7, 0.8]}

    # --- 7. Hard negatives and alternative negative sampling ------------------
    hard = df[(~df.in_model_set) & (df.category == "Disagreement") & (df.y == 0)]
    bothrej_out = df[(~df.in_model_set) & (df.category == "Both non-KC")]
    summary["hard_negatives_A_rejected"] = dict(n=len(hard), specificity=100 * (1 - hard.SVM.mean()))
    summary["both_rejected_outside_480"] = dict(n=len(bothrej_out), specificity=100 * (1 - bothrej_out.SVM.mean()) if len(bothrej_out) else None)
    X = windows(df)
    sens = []
    for scheme in ["original", "random", "expert_rejected_first"]:
        if scheme == "original":
            dec, train = df.decision, df.in_model_set
        else:
            dec, train = alt_negatives(df, X, scheme, rng)
        p = (dec > 0).astype(int)
        evalset = df[train]
        sens.append(dict(scheme=scheme, n_train_neg=int((train & (df.y == 0)).sum()),
                         train_neg_not_scored=int((train & (df.category == "Not scored") & (df.y == 0)).sum()),
                         **{f"own_{k}": v for k, v in metrics(evalset.y, p[train]).items() if k in ["recall", "specificity", "accuracy", "f1"]},
                         **{f"set476_{k}": v for k, v in metrics(both.y, p[both.index]).items() if k in ["recall", "specificity", "accuracy", "f1"]},
                         all_precision=metrics(df.y, p)["precision"], all_f1=metrics(df.y, p)["f1"],
                         hard_neg_specificity=100 * (1 - p[hard.index].mean())))
    pd.DataFrame(sens).to_csv(os.path.join(a.out, "negatives_sensitivity.csv"), index=False)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)


if __name__ == "__main__":
    main()
