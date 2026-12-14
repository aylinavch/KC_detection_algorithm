"""Write supp_tables.tex: the tables of the Supplementary Material, built
directly from the analysis outputs.
Usage: python make_supp_tables.py [--out <file>]   (default: results/generated/supp_tables.tex)
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import PAPER_ID, RESULTS, load_rescoring, metrics


def f(x, d=1):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def fp(p):
    return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def table(caption, label, colspec, header, rows, note=None, star=False):
    env = "table*" if star else "table"
    out = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\scriptsize",
           "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{colspec}}}", "\\hline", header + " \\\\", "\\hline"]
    out += [r + " \\\\" if r != "\\hline" else r for r in rows]
    out += ["\\hline", "\\end{tabular}"]
    if note:
        out += ["\\vspace{1mm}", f"\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"]
    out += [f"\\end{{{env}}}", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "generated" / "supp_tables.tex"))
    ap.add_argument("--rescoring", default=None,
                    help="optional private re-scoring table that also holds Expert A's re-scores")
    a = ap.parse_args()
    T = []
    # S2: per subject
    p = pd.read_csv(RESULTS / "loso" / "loso_predictions.csv"); ms = p[p.in_model_set]
    e2e = pd.read_csv(RESULTS / "experts_vs_svm" / "end_to_end_subjects.csv").set_index("subject")
    rows = []
    for s, g in ms.groupby("Subject"):
        m = metrics(g.y, g.pred); sid = PAPER_ID[s]; e = e2e.loc[sid]
        rows.append(f"{sid} & {len(g)} & {m['TP']} & {m['FN']} & {m['FP']} & {m['TN']} & {f(m['recall'])} & {f(m['specificity'])} & {f(m['accuracy'])} & {f(m['f1'])} & {int(e.candidates)} & {f(e.precision)} & {f(e.f1)} & {f(e.detections_per_min)} & {f(e.kc_per_min)}")
    m = metrics(ms.y, ms.pred)
    rows += ["\\hline", f"All & {len(ms)} & {m['TP']} & {m['FN']} & {m['FP']} & {m['TN']} & {f(m['recall'])} & {f(m['specificity'])} & {f(m['accuracy'])} & {f(m['f1'])} & {int(e2e.candidates.sum())} & {f(100 * e2e.TP.sum() / (e2e.TP.sum() + e2e.FP.sum()))} & {f(200 * e2e.TP.sum() / (2 * e2e.TP.sum() + e2e.FP.sum() + e2e.FN.sum()))} & -- & --"]
    T.append(table("Per-subject LOSO performance on the model set (left) and on all candidates (right).", "tabS_subject",
                   "l" + "c" * 14, "Subj. & $n$ & TP & FN & FP & TN & Rec. & Spec. & Acc. & F1 & Cand. & Prec. & F1 & Det./min & KC/min",
                   rows, "Values in \\%; Det./min and KC/min: SVM detections and consensus KCs per minute of N2.", star=True))
    # S4: experts vs SVM with CIs, confusion matrices and kappa
    ev = pd.read_csv(RESULTS / "experts_vs_svm" / "experts_vs_svm.csv")
    rows = []
    for _, r in ev[ev.set != "480 model set (original)"].iterrows():
        st = "476" if r.set.startswith("476") else "224"
        rows.append(f"{st} & {r.rater} & {r.TP} / {r.FN} / {r.FP} / {r.TN} & {f(r.recall)} ({f(r.recall_lo)}--{f(r.recall_hi)}) & {f(r.specificity)} ({f(r.specificity_lo)}--{f(r.specificity_hi)}) & {f(r.accuracy)} ({f(r.accuracy_lo)}--{f(r.accuracy_hi)}) & {f(r.f1)} ({f(r.f1_lo)}--{f(r.f1_hi)})")
    ea = pd.read_csv(RESULTS / "reference_standard" / "experts_vs_svm_all_candidates.csv")
    for _, r in ea.iterrows():
        rows.append(f"3571 & {r.rater} & {r.TP} / {r.FN} / {r.FP} / {r.TN} & {f(r.recall)} ({f(r.recall_lo)}--{f(r.recall_hi)}) & {f(r.specificity)} ({f(r.specificity_lo)}--{f(r.specificity_hi)}) & {f(r.accuracy)} ({f(r.accuracy_lo)}--{f(r.accuracy_hi)}) & {f(r.f1)} ({f(r.f1_lo)}--{f(r.f1_hi)})")
    kp = pd.read_csv(RESULTS / "experts_vs_svm" / "kappa.csv")
    note = "Sets: 476 marked candidates; 224 disagreement events (vs. Expert A); all 3571 candidates (a candidate an expert neither marked nor confirmed counts as a non-KC decision of that expert). Confusion matrix as TP / FN / FP / TN; 95\\% CIs from subject-level bootstrap. Cohen's $\\kappa$ on the 476 events: " + \
           "; ".join(f"{r.pair.replace('SVM', 'SVM')} {r.kappa:.2f} ({r.lo:.2f} to {r.hi:.2f})" for _, r in kp.iterrows()) + "."
    T.append(table("Experts and SVM on identical events of Dataset 1, with confusion matrices and 95\\% CIs.", "tabS_experts",
                   "llccccc", "Set & Rater & TP/FN/FP/TN & Recall & Specificity & Accuracy & F1", rows, note, star=True))
    # S5: negative sampling
    ns = pd.read_csv(RESULTS / "experts_vs_svm" / "negatives_sensitivity.csv")
    name = {"original": "Both non-KC first (model set)", "random": "Uniform random", "expert_rejected_first": "Expert-rejected first"}
    rows = [f"{name[r.scheme]} & {r.train_neg_not_scored} & {f(r.own_f1)} & {f(r.set476_f1)} & {f(r.all_precision)} & {f(r.all_f1)} & {f(r.hard_neg_specificity)}" for _, r in ns.iterrows()]
    T.append(table("Sensitivity to the sampling of the 240 training negatives (LOSO).", "tabS_neg", "lcccccc",
                   "Scheme & Not scored & F1 own & F1 476 & Prec. all & F1 all & Spec. hard", rows,
                   "Not scored: training negatives marked by neither expert. Values in \\%. Expert-rejected first: Both non-KC and A-rejected Disagreement events before random fill."))
    # S5b: accuracy by agreement category (moved from the main text)
    lp = pd.read_csv(RESULTS / "loso" / "loso_predictions.csv"); ms = lp[lp.in_model_set]
    rows = []
    for cat in ["Both KC", "Both non-KC", "Disagreement", "Not scored"]:
        g = ms[ms.category == cat]
        rows.append(f"{cat} & {len(g)} & {f(100 * (g.pred == g.y).mean())} & {int(((g.pred == 1) & (g.y == 0)).sum())} & {int(((g.pred == 0) & (g.y == 1)).sum())}")
    T.append(table("LOSO accuracy by inter-rater agreement category (Dataset 1, model set).", "tabS_categories", "lcccc",
                   "Category & Events & Accuracy (\\%) & FP & FN", rows))
    # S6: descriptors
    st = pd.read_csv(RESULTS / "event_characterization" / "mixed_models.csv"); med = pd.read_csv(RESULTS / "event_characterization" / "medians_by_outcome.csv", index_col=0)
    feats = [("C4_neg_peak", "Negative peak (µV)"), ("C4_pos_peak", "Positive peak (µV)"), ("C4_p2p", "Peak-to-peak (µV)"),
             ("C4_min_to_max_s", "Min-to-max (s)"), ("C4_desc_slope", "Descending slope (µV/s)"), ("C4_asc_slope", "Ascending slope (µV/s)"),
             ("C4_neg_halfwave_s", "Neg. half-wave (s)"), ("C4_prominence", "Prominence"), ("F4_p2p", "Peak-to-peak F4 (µV)"),
             ("F4_prominence", "Prominence F4"), ("ratio_F_C", "Frontal/central"), ("ratio_F_P", "Frontal/parietal"),
             ("C4_beta_db", "High beta 20--30 Hz (dB)"), ("emg_ratio", "EMG RMS ratio")]
    rows = []
    for k, lab in feats:
        q = {c.split(" ")[0]: st[(st.feature == k) & (st.contrast == c)].p_fdr.iloc[0] for c in ["TP - FP", "TN - FP", "FN - FP"]}
        vals = [f(med.loc[k, o], 2 if abs(med.loc[k, o]) < 10 else 0) for o in ["TP", "FP", "TN", "FN"]]
        rows.append(f"{lab} & " + " & ".join(vals) + " & " + " & ".join(fp(q[c]) for c in ["TP", "TN", "FN"]))
    sp = pd.read_csv(RESULTS / "spindles" / "spindles_events.csv"); sm = pd.read_csv(RESULTS / "spindles" / "spindles_models.csv")
    for k, lab in [("sigma_logratio_F4", "Sigma envelope F4 (ratio)$^a$"), ("sigma_logratio_C4", "Sigma envelope C4 (ratio)$^a$")]:
        md = np.exp(sp.groupby("outcome")[k].median())
        q = {c.split(" ")[0]: sm[(sm.feature == k) & (sm.contrast == c)].p_fdr.iloc[0] for c in ["TP - FP", "TN - FP", "FN - FP"]}
        rows.append(f"{lab} & " + " & ".join(f(md[o], 2) for o in ["TP", "FP", "TN", "FN"]) + " & " + " & ".join(fp(q[c]) for c in ["TP", "TN", "FN"]))
    T.append(table("Event descriptors by LOSO outcome (medians; C4 unless stated) and FDR-corrected $q$ values of the mixed-model contrasts with FP.",
                   "tabS_desc", "lccccccc", "Descriptor & TP & FP & TN & FN & $q$ TP & $q$ TN & $q$ FN", rows,
                   "Linear mixed models with a random intercept per subject; Benjamini--Hochberg over all descriptor--contrast tests. $^a$11--16 Hz envelope 0.5--2 s after the trough divided by the subject's median envelope over N2 (median ratio; tested on the log scale, FDR over the sigma and spindle tests)."))
    # S8: rescoring, all scorers and groups
    rs = pd.read_csv(a.rescoring) if a.rescoring else load_rescoring()
    scorers = [k for k in "FCLA" if k in rs]           # A only with the private table
    groups = [("TP", "TP"), ("FP_both_nonKC", "FP, Both non-KC"), ("FP_not_scored", "FP, Not scored"), ("TN", "TN"), ("FN", "FN"), ("Disagreement_rejected_by_A", "Disagr., rejected by A")]
    rows = []
    strat = pd.read_csv(RESULTS / "reference_standard" / "rescoring_stratified_tests.csv").set_index(["scorer", "group"])
    for g, lab in groups:
        sub = rs[rs.sample_group == g]
        cells = []
        for sc in scorers:
            k = int(sub[sc].sum()); pct = 100 * k / len(sub)
            if g.startswith("FP"):
                pv = strat.loc[(sc, g), "p_stratified"] if (sc, g) in strat.index else np.nan
                cells.append(f"{pct:.0f} ($p$ {fp(pv)})")
            else:
                cells.append(f"{pct:.0f}")
        rows.append(f"{lab} & {len(sub)} & " + " & ".join(cells))
    intra = {"C": cohen_kappa_score(rs.CG_raw.fillna(0).astype(int), rs.C),     # unmarked = non-KC decision
             "L": cohen_kappa_score(rs.LG_raw.fillna(0).astype(int), rs.L)}
    if "A" in rs:
        intra["A"] = cohen_kappa_score(rs.loc[rs.category == "Disagreement", "truth"], rs.loc[rs.category == "Disagreement", "A"])
    conf = {sc: rs[f"{sc}_conf"].mean() for sc in scorers}
    rows.append("\\hline")
    rows.append("Intra-rater $\\kappa$ & & -- & " + " & ".join(f"{intra[s]:.2f}" for s in scorers[1:]))
    rows.append("Mean confidence (1--5) & & " + " & ".join(f"{conf[s]:.1f}" for s in scorers))
    T.append(table("Blinded re-scoring: percentage of events labeled KC by each scorer, tests against TNs (permutation within subject), intra-rater agreement and confidence.",
                   "tabS_rescoring", "l" + "c" * (len(scorers) + 1), "Group & $n$ & " + " & ".join(scorers), rows,
                   "F: primary scorer, not involved in the original annotation. A: adjudicator and first author; these re-scores are reported as adjudicator test--retest only (intra-rater $\\kappa$ on the adjudicated Disagreement events)."))
    # S9: variants
    v = pd.read_csv(RESULTS / "variants" / "variants.csv").set_index("variant")
    pt = pd.read_csv(RESULTS / "reference_standard" / "subject_level_tests.csv"); pt = pt[(pt.stat == "f1") & ~pt.comparison.str.startswith("SVM")]
    pt = pt.assign(variant=pt.comparison.str.split(" - ").str[0], set=pt.set.astype(str).map({"480": "480", "3571": "all"}), p=pt.p_subject)
    lab = {"waveform_C4": "Waveform C4 (proposed)", "waveform_C4_100Hz": "Waveform C4, 100 Hz", "waveform_C4_50Hz": "Waveform C4, 50 Hz",
           "waveform+amplitude": "Waveform + amplitude", "features_morph": "Morphological", "features_statspec": "Statistical/spectral",
           "features_all": "All features", "waveform_F4": "Waveform F4", "waveform_F3": "Waveform F3", "waveform_C3": "Waveform C3"}
    rows = []
    for k, l in lab.items():
        r = v.loc[k]
        pp = pt[pt.variant == k]
        ps = "--" if pp.empty else fp(pp[pp.set.str.startswith("480")].p.iloc[0])
        pa = "--" if pp.empty else fp(pp[pp.set.str.startswith("all")].p.iloc[0])
        rows.append(f"{l} & {f(r.f1)} ({f(r.f1_lo)}--{f(r.f1_hi)}) & {ps} & {f(r.f1_476)} & {f(r.precision_all)} & {f(r.f1_all)} & {pa} & {f(r.hard_neg_spec)}")
    T.append(table("Input representations under the same localizer and nested LOSO protocol (all rows nested, the waveform included), with subject-level paired permutation tests of F1 against the waveform model.",
                   "tabS_variants", "lccccccc", "Representation & F1 model set & $p$ & F1 476 & Prec. all & F1 all & $p$ & Spec. hard", rows,
                   "Values in \\%; 95\\% CI from subject-level bootstrap. Learning curve (mean F1 over draws): " +
                   ", ".join(f"{k} subjects {g:.1f}" for k, g in pd.read_csv(RESULTS / "variants" / "learning_curve_raw.csv").groupby("k").f1.mean().items()) + ".", star=True))
    # S10: DREAMS candidate level, distributions, outside N2, Expert 2
    dm = pd.read_csv(RESULTS / "dreams" / "dreams_metrics_lw1.csv")
    rows = [f"{r.evaluation.split(' (')[0].capitalize()} & {r.TP} / {r.FN} / {r.FP} / {r.TN} & {f(r.cand_recall)} & {f(r.cand_specificity)} & {f(r.cand_precision)} & {f(r.cand_f1)} & {f(r.localizer_recall)} & {f(r.classifier_recall_given_localized)}" for _, r in dm.iterrows()]
    T.append(table("Dataset 2: candidate-level performance and recall decomposition (Expert 1, N2).", "tabS_dreams", "lccccccc",
                   "Training & TP/FN/FP/TN & Rec. & Spec. & Prec. & F1 & Loc. rec. & Clf. rec.", rows,
                   "Candidates overlapping an Expert 1 N2 annotation are labeled KC (334 candidates for 200 KCs). Loc. rec.: localizer recall; Clf. rec.: classifier recall on localized KCs (event level)."))
    cd = pd.read_csv(RESULTS / "dreams" / "candidate_distributions_lw1.csv")
    on = pd.read_csv(RESULTS / "dreams" / "outside_n2_lw1.csv").set_index("stage")
    bm = pd.read_csv(RESULTS / "dreams_benchmark" / "dreams_benchmark.csv")
    rows = [f"{r.dataset} & {'KC' if r.cls == 1 else 'non-KC'} & {r.n} & {f(r.p2p_median)} & {f(r.dur_median, 2)} & {f(r.candidates_per_n2_min)}" for _, r in cd.iterrows()]
    note = ("Outside N2 (all-stage localizer, which skips the first and last epoch of every excerpt; external model): " + "; ".join(f"{s} {on.loc[s, 'minutes']:.1f} min, {int(on.loc[s, 'expert1_kc'])} Expert 1 KCs, {int(on.loc[s, 'localized'])} localized, {on.loc[s, 'detections_per_min']:.1f} detections/min" for s in ["N1", "N2", "N3", "REM"]) +
            ". Against Expert 2 (excerpts 1--5, 35 KCs), event F1: " + "; ".join(f"{r.detector} {r.f1:.1f}" for _, r in bm[bm.reference == 'Expert 2'].iterrows()) + ".")
    T.append(table("Candidate pools of Dataset 1 and Dataset 2 (same localizer settings).", "tabS_pools", "llcccc",
                   "Dataset & Class & $n$ & p2p median (µV) & Duration (s) & Cand./min N2", rows, note))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("% Generated by analysis/make_supp_tables.py\n" + "\n".join(T))
    print("written", len(T), "tables")


if __name__ == "__main__":
    main()
