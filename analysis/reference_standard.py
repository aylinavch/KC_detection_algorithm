"""Reference standard, agreement and subject-level inference.

Scoring protocol: in the semi-automatic condition a scorer confirmed the localizer
candidates judged to be KCs; unconfirmed candidates were
non-KC by default. In the blind condition a scorer marked KCs and non-KC slow waves.
Expert marks were transferred to candidates by temporal overlap.

Analyses
  1. Every expert KC mark in N2 (expert x condition): transferred to a candidate labelled
     KC, overlapping a candidate that was not labelled KC, or overlapping no candidate.
  2. Sensitivity of the all-candidate metrics to the candidates that overlap an
     untransferred KC mark (treated as KC, or excluded).
  3. Composition of the 476-event set: blind-scorer labels that are explicit marks vs
     labels implied by the absence of a mark.
  4. Agreement between C and L: Cohen's kappa over all candidates (absence of a mark or
     of a confirmation = non-KC) and over the 476 candidates marked by at least one scorer.
  5. Experts and SVM over all 3571 candidates (subject bootstrap 95% CIs, detections per
     minute of N2).
  6. Subject-level paired tests: the two raters' predictions are swapped for whole
     subjects (exact enumeration of the 2^10 assignments), so events of a subject are
     never treated as independent. Applied to SVM vs experts and to the representation
     variants of variants.py.
  7. Re-scoring: FP vs TN proportions tested with a permutation of group labels within
     subject (stratified), alongside Fisher's exact test.
  8. Calibration at realistic prevalence: reliability over all candidates of the balanced
     Platt fit and of a Platt mapping refitted, for each held-out subject, on the LOSO
     decision values of all candidates of the other nine subjects.
Outputs: results/reference_standard/*.csv, summary.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import warnings

import mne
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import brier_score_loss, cohen_kappa_score

from common import (PAPER_ID, RESULTS, SUBJECTS, expert_annotations, hypnogram, load_candidates, load_rescoring,
                    metrics, n2_minutes, out_dir, read_raw, subject_bootstrap)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
BLIND_C = ["ExpS11", "ExpS12", "ExpS17", "ExpS21", "ExpS28"]   # C blind / L semi-automatic; reversed otherwise
FS = 200


def condition(subject: str, expert: str) -> str:
    return "blind" if (subject in BLIND_C) == (expert == "C") else "semiauto"


def mark_status(d: pd.DataFrame) -> tuple[pd.DataFrame, set]:
    """Status of every expert KC mark in N2, and the candidates overlapping untransferred marks."""
    rows, untransferred = [], set()
    for s in SUBJECTS:
        g = d[d.Subject == s]; cand = np.c_[g.onset, g.onset + g.duration]
        stages = hypnogram(s)
        raw = read_raw(s).pick(["C4_1"]).filter(0.16, 35)
        x = raw.get_data()[0] * 1e6
        for ex, col in [("C", "CG_raw"), ("L", "LG_raw")]:
            cond = condition(s, ex)
            ann = expert_annotations(s, ex, cond)
            for o, du, de in zip(ann.onset, ann.duration, ann.description):
                if not de.startswith("KC") or stages[min(int((o + du / 2) // 30), len(stages) - 1)] != 2:
                    continue
                ov = np.minimum(cand[:, 1], o + du) - np.maximum(cand[:, 0], o); hit = np.where(ov > 0)[0]
                c = o + du / 2; p2p = float(np.ptp(x[max(int((c - 1) * FS), 0):int((c + 1) * FS)]))
                if len(hit) == 0:
                    status = "no candidate"
                elif (g[col].values[hit] == 1).any():
                    status = "transferred"
                else:
                    status = "candidate not labelled"
                    untransferred.add(int(g.index[hit[np.argmax(ov[hit])]]))
                rows.append(dict(subject=PAPER_ID[s], expert=ex, condition=cond, status=status,
                                 mark_duration_s=du, p2p_2s_uv=p2p))
    return pd.DataFrame(rows), untransferred


def blind_marks(d: pd.DataFrame) -> pd.Series:
    """True where the blind scorer's mark (KC or non-KC) overlaps the candidate."""
    act = pd.Series(False, index=d.index)
    for s in SUBJECTS:
        g = d[d.Subject == s]; cand = np.c_[g.onset, g.onset + g.duration]
        ex = "C" if s in BLIND_C else "L"
        ann = expert_annotations(s, ex, "blind")
        iv = np.c_[ann.onset, ann.onset + ann.duration]
        ov = (np.minimum(cand[:, None, 1], iv[None, :, 1]) - np.maximum(cand[:, None, 0], iv[None, :, 0])) > 0
        act[g.index] = ov.any(1)
    return act


def subject_swap_test(d: pd.DataFrame, a: str, b: str, stat: str) -> tuple[float, float]:
    """Exact paired test swapping the two raters' predictions for whole subjects."""
    subj = d.Subject.to_numpy(); names = sorted(set(subj)); y = d.y.to_numpy()
    A, B = d[a].to_numpy(), d[b].to_numpy()
    obs = metrics(y, A)[stat] - metrics(y, B)[stat]
    hits = total = 0
    for flips in itertools.product([False, True], repeat=len(names)):
        sw = np.isin(subj, [n for n, f in zip(names, flips) if f])
        diff = metrics(y, np.where(sw, B, A))[stat] - metrics(y, np.where(sw, A, B))[stat]
        hits += abs(diff) >= abs(obs) - 1e-12; total += 1
    return obs, hits / total


def stratified_perm(r: pd.DataFrame, scorer: str, g1: str, g2: str, n: int, rng) -> float:
    """Difference in proportion labelled KC (g1 - g2), group labels permuted within subject."""
    sub = r[r.sample_group.isin([g1, g2])]
    obs = sub.loc[sub.sample_group == g1, scorer].mean() - sub.loc[sub.sample_group == g2, scorer].mean()
    grp = sub.sample_group.to_numpy(); val = sub[scorer].to_numpy(); subj = sub.Subject.to_numpy()
    idx = [np.where(subj == s)[0] for s in np.unique(subj)]
    cnt = 0
    for _ in range(n):
        perm = grp.copy()
        for i in idx:
            perm[i] = rng.permutation(grp[i])
        diff = val[perm == g1].mean() - val[perm == g2].mean()
        cnt += abs(diff) >= abs(obs) - 1e-12
    return (cnt + 1) / (n + 1)


def reliability(y, p, bins=10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return pd.DataFrame([dict(bin_lo=edges[b], bin_hi=edges[b + 1], n=int((idx == b).sum()),
                              mean_p=float(p[idx == b].mean()) if (idx == b).any() else np.nan,
                              frac_kc=float(y[idx == b].mean()) if (idx == b).any() else np.nan) for b in range(bins)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", default=str(RESULTS / "loso"))
    ap.add_argument("--variants", default=str(RESULTS / "variants"))
    ap.add_argument("--rescoring", default=None,
                    help="optional private re-scoring table that also holds Expert A's re-scores (columns A, A_conf)")
    ap.add_argument("--out", default=str(out_dir("reference_standard")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(20261211)
    d = load_candidates().copy()
    pr = pd.read_csv(os.path.join(a.loso, "loso_predictions.csv"))
    d["SVM"], d["p_cal"] = pr.pred.values, pr.p_cal.values
    d["C"], d["L"] = d.CG_raw.fillna(0).astype(int), d.LG_raw.fillna(0).astype(int)
    S: dict = {}

    # 1-2. expert marks vs candidates; sensitivity
    marks, lost = mark_status(d)
    marks.to_csv(os.path.join(a.out, "expert_marks_vs_candidates.csv"), index=False)
    tab = pd.crosstab([marks.expert, marks.condition], marks.status)
    S["marks"] = {f"{e}_{c}": {k: int(v) for k, v in row.items()} for (e, c), row in tab.iterrows()}
    S["marks_total"] = {k: int(v) for k, v in marks.status.value_counts().items()}
    nc = marks[marks.status == "no candidate"]
    S["no_candidate_median_duration_s"] = float(nc.mark_duration_s.median())
    S["no_candidate_median_p2p_uv"] = float(nc.p2p_2s_uv.median())
    lost_idx = sorted(lost)
    L = d.loc[lost_idx]
    S["untransferred_candidates"] = dict(n=len(L), in_model_set=int(L.in_model_set.sum()), svm_kc=int(L.SVM.sum()),
                                         categories={k: int(v) for k, v in L.category.value_counts().items()})
    sens = {}
    for name, yy, keep in [("original", d.y, np.ones(len(d), bool)),
                           ("untransferred_as_kc", d.y.where(~d.index.isin(lost_idx), 1), np.ones(len(d), bool)),
                           ("untransferred_excluded", d.y, ~d.index.isin(lost_idx))]:
        mm = metrics(yy[keep], d.SVM[keep]); sens[name] = {k: mm[k] for k in ["recall", "precision", "f1"]}
    S["sensitivity_all_candidates"] = sens
    S["localizer_recall_all_marks"] = 100 * (marks.status != "no candidate").mean()
    for (e, c), g in marks.groupby(["expert", "condition"]):
        S[f"localizer_recall_{e}_{c}"] = 100 * (g.status != "no candidate").mean()

    # 3. composition of the 476 events
    d["blind_mark"] = blind_marks(d)
    both = d[d.scored_by_both]
    blind_lab = np.where(both.Subject.isin(BLIND_C), both.C, both.L)
    imp = both[~both.blind_mark.values & (blind_lab == 0)]
    S["set476"] = dict(n=len(both), blind_label_from_mark=int(both.blind_mark.sum()),
                       blind_label_implied=int((~both.blind_mark).sum()),
                       disagreement_blind_unmarked=int((imp.category == "Disagreement").sum()))

    # 4. agreement
    S["kappa_all_candidates"] = cohen_kappa_score(d.C, d.L)
    S["kappa_476"] = cohen_kappa_score(both.C, both.L)
    per = [dict(subject=PAPER_ID[s], kappa_all=cohen_kappa_score(g.C, g.L)) for s, g in d.groupby("Subject")]
    pd.DataFrame(per).to_csv(os.path.join(a.out, "kappa_per_subject.csv"), index=False)
    groups = [g for _, g in d.groupby("Subject")]
    boot = [cohen_kappa_score(s.C, s.L) for s in
            (pd.concat([groups[i] for i in rng.integers(0, 10, 10)]) for _ in range(2000))]
    S["kappa_all_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    # 5. experts and SVM over all candidates
    rows = []
    mins = {s: n2_minutes(s) for s in SUBJECTS}
    for r in ["C", "L", "SVM"]:
        mm = metrics(d.y, d[r]); ci = subject_bootstrap(d, "y", r, n_boot=10000)
        dpm = [d.loc[d.Subject == s, r].sum() / mins[s] for s in SUBJECTS]
        rows.append(dict(rater=r, **mm, **{f"{k}_lo": v[0] for k, v in ci.items()}, **{f"{k}_hi": v[1] for k, v in ci.items()},
                         det_per_min_median=float(np.median(dpm)), det_per_min_min=min(dpm), det_per_min_max=max(dpm)))
    kpm = [d.loc[d.Subject == s, "y"].sum() / mins[s] for s in SUBJECTS]
    S["consensus_per_min"] = [float(np.median(kpm)), min(kpm), max(kpm)]
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "experts_vs_svm_all_candidates.csv"), index=False)

    # 6. subject-level paired tests
    tests = []
    dis = both[both.category == "Disagreement"]
    for setname, dd in [("476", both), ("224", dis), ("3571", d)]:
        for e in ["C", "L"]:
            for stat in ["accuracy", "f1"]:
                diff, p = subject_swap_test(dd, "SVM", e, stat)
                tests.append(dict(set=setname, comparison=f"SVM - {e}", stat=stat, diff=diff, p_subject=p))
    ref = pd.read_csv(os.path.join(a.variants, "pred_waveform_C4.csv")).iloc[:, 0].to_numpy()
    for f in sorted(os.listdir(a.variants)):
        if not f.startswith("pred_") or f == "pred_waveform_C4.csv":
            continue
        dd = d[["Subject", "y", "in_model_set"]].copy()
        dd["ref"], dd["alt"] = ref, pd.read_csv(os.path.join(a.variants, f)).iloc[:, 0].to_numpy()
        for setname, sub in [("480", dd[dd.in_model_set]), ("3571", dd)]:
            for stat in (["f1"] if setname == "480" else ["f1", "precision"]):
                diff, p = subject_swap_test(sub, "alt", "ref", stat)
                tests.append(dict(set=setname, comparison=f"{f[5:-4]} - waveform_C4", stat=stat, diff=diff, p_subject=p))
    pd.DataFrame(tests).to_csv(os.path.join(a.out, "subject_level_tests.csv"), index=False)

    # 7. re-scoring, stratified by subject
    rs = pd.read_csv(a.rescoring) if a.rescoring else load_rescoring()
    rt = []
    for sc in [k for k in "CFLA" if k in rs]:
        for g in ["FP_both_nonKC", "FP_not_scored"]:
            t = rs[rs.sample_group.isin([g, "TN"])]
            tab2 = pd.crosstab(t.sample_group == g, t[sc]).reindex(index=[True, False], columns=[1, 0], fill_value=0)
            rt.append(dict(scorer=sc, group=g, pct=100 * rs.loc[rs.sample_group == g, sc].mean(),
                           pct_tn=100 * rs.loc[rs.sample_group == "TN", sc].mean(),
                           p_fisher=fisher_exact(tab2.values)[1], p_stratified=stratified_perm(rs, sc, g, "TN", 10000, rng)))
    pd.DataFrame(rt).to_csv(os.path.join(a.out, "rescoring_stratified_tests.csv"), index=False)

    # 8. calibration at realistic prevalence: Platt mapping refitted on the LOSO decision values of
    #    all candidates of the other nine subjects (cross-fitted), compared with the balanced Platt fit
    from sklearn.linear_model import LogisticRegression
    p = d.p_cal.to_numpy(); dec = pr.decision.to_numpy(); padj = np.zeros(len(d))
    for s in SUBJECTS:
        te = (d.Subject == s).to_numpy()
        lr = LogisticRegression().fit(dec[~te, None], d.y[~te]); padj[te] = lr.predict_proba(dec[te, None])[:, 1]
    rel = reliability(d.y.to_numpy(), p).assign(version="balanced Platt")
    rel2 = reliability(d.y.to_numpy(), padj).assign(version="Platt refitted on all candidates")
    pd.concat([rel, rel2]).to_csv(os.path.join(a.out, "reliability_all_candidates.csv"), index=False)
    S["calibration_all"] = dict(prevalence=float(d.y.mean()), mean_p=float(p.mean()), mean_p_adj=float(padj.mean()),
                                brier=brier_score_loss(d.y, p), brier_adj=brier_score_loss(d.y, padj))
    pd.DataFrame(dict(p_cal_all=padj)).to_csv(os.path.join(a.out, "p_cal_all_candidates.csv"), index=False)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(S, f, indent=2, default=float)
    print(json.dumps(S, indent=1, default=lambda x: round(float(x), 3)))
    print(pd.DataFrame(tests).round(3).to_string()); print(pd.DataFrame(rt).round(3).to_string())


if __name__ == "__main__":
    main()
