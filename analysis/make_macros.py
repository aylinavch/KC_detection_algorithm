"""Write results_macros.tex: every number quoted in the manuscript,
read from the analysis outputs, so the text never carries hand-copied values.
Usage: python make_macros.py [--out <file>]   (default: results/generated/results_macros.tex)
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

from common import RESULTS, load_rescoring


def f1d(x) -> str:
    return f"{x:.1f}"


def metrics_(df) -> dict:
    """Recall, specificity, precision (%) from columns y and pred."""
    y, p = df.y.to_numpy(), df.pred.to_numpy()
    tp, tn = ((y == 1) & (p == 1)).sum(), ((y == 0) & (p == 0)).sum()
    fp, fn = ((y == 0) & (p == 1)).sum(), ((y == 1) & (p == 0)).sum()
    return dict(recall=100 * tp / (tp + fn), specificity=100 * tn / (tn + fp), precision=100 * tp / max(tp + fp, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "generated" / "results_macros.tex"))
    ap.add_argument("--rescoring", default=None,
                    help="optional private re-scoring table that also holds Expert A's re-scores")
    a = ap.parse_args()
    m: dict[str, str] = {}
    # ---- LOSO (loso.py)
    A = json.load(open(RESULTS / "loso" / "summary.json"))
    s, ci = A["model_set_480"], A["model_set_480_ci"]
    for k, name in [("recall", "Rec"), ("specificity", "Spec"), ("accuracy", "Acc"), ("f1", "Fone"), ("precision", "Prec")]:
        m[f"loso{name}"] = f1d(s[k]); m[f"loso{name}Lo"] = f1d(ci[k][0]); m[f"loso{name}Hi"] = f1d(ci[k][1])
    for k in ["TP", "TN", "FP", "FN"]:
        m[f"loso{k}"] = str(s[k])
    ps = A["per_subject_mean_sd"]
    for k, name in [("recall", "Rec"), ("specificity", "Spec"), ("accuracy", "Acc"), ("f1", "Fone")]:
        m[f"subj{name}Mean"], m[f"subj{name}SD"] = f1d(ps[k][0]), f1d(ps[k][1])
    n, nci = A["nested_480"], A["nested_480_ci"]
    for k, name in [("recall", "Rec"), ("specificity", "Spec"), ("accuracy", "Acc"), ("f1", "Fone")]:
        m[f"nest{name}"] = f1d(n[k]); m[f"nest{name}Lo"] = f1d(nci[k][0]); m[f"nest{name}Hi"] = f1d(nci[k][1])
    m["brier"] = f"{A['brier_480']:.3f}"
    # ---- experts vs SVM (experts_vs_svm.py)
    ev = pd.read_csv(RESULTS / "experts_vs_svm" / "experts_vs_svm.csv")
    for _, r in ev.iterrows():
        tag = {"476 scored by both": "Both", "224 disagreement (vs Expert A)": "Dis", "480 model set (original)": "Set"}[r.set]
        for k, name in [("recall", "Rec"), ("specificity", "Spec"), ("accuracy", "Acc"), ("f1", "Fone")]:
            m[f"{r.rater.lower()}{tag}{name}"] = f1d(r[k])
            m[f"{r.rater.lower()}{tag}{name}Lo"] = f1d(r[f"{k}_lo"]); m[f"{r.rater.lower()}{tag}{name}Hi"] = f1d(r[f"{k}_hi"])
    pt = pd.read_csv(RESULTS / "experts_vs_svm" / "paired_tests.csv")
    for _, r in pt.iterrows():
        tag = ("Both" if r.set == 476 or str(r.set) == "476" else "Dis") + r.comparison.split(" - ")[1] + ("Acc" if r.stat == "accuracy" else "Fone")
        m[f"p{tag}"] = f"{r.p:.3f}"; m[f"d{tag}"] = f1d(r["diff"])
    kp = pd.read_csv(RESULTS / "experts_vs_svm" / "kappa.csv")
    for _, r in kp.iterrows():
        tag = r.pair.replace("-", "").replace("SVM", "S")
        m[f"kap{tag}"] = f"{r.kappa:.2f}"; m[f"kap{tag}Lo"] = f"{r.lo:.2f}"; m[f"kap{tag}Hi"] = f"{r.hi:.2f}"
    B = json.load(open(RESULTS / "experts_vs_svm" / "summary.json"))
    al, alci = B["all_candidates"], B["all_candidates_ci"]
    m["allPrec"], m["allPrecLo"], m["allPrecHi"] = f1d(al["precision"]), f1d(alci["precision"][0]), f1d(alci["precision"][1])
    m["allFone"], m["allFoneLo"], m["allFoneHi"] = f1d(al["f1"]), f1d(alci["f1"][0]), f1d(alci["f1"][1])
    m["allSpec"], m["allFP"], m["allPrev"] = f1d(al["specificity"]), str(al["FP"]), f1d(al["prevalence"])
    m["AP"], m["hardSpec"], m["notScoredKC"] = f"{B['average_precision']:.2f}", f1d(B["hard_negatives_A_rejected"]["specificity"]), str(B["not_scored_in_480"]["svm_kc"])
    e2e = pd.read_csv(RESULTS / "experts_vs_svm" / "end_to_end_subjects.csv")
    m["detMinLo"], m["detMinHi"] = f1d(e2e.detections_per_min.min()), f1d(e2e.detections_per_min.max())
    m["kcMinLo"], m["kcMinHi"] = f1d(e2e.kc_per_min.min()), f1d(e2e.kc_per_min.max())
    # ---- localizer recall and event characterization
    lr = pd.read_csv(RESULTS / "localizer_recall" / "localizer_recall.csv")
    m["locFound"], m["locBlind"] = str(lr.found_n2.sum()), str(lr.blind_kc_n2.sum())
    m["locRecall"] = f1d(100 * lr.found_n2.sum() / lr.blind_kc_n2.sum())
    sw = pd.read_csv(RESULTS / "localizer_recall" / "threshold_sweep.csv").groupby("threshold_uv")[["found_n2", "blind_kc_n2", "candidates"]].sum()
    for t in sw.index:
        m[f"sweepRec{t}"] = f1d(100 * sw.loc[t, "found_n2"] / sw.loc[t, "blind_kc_n2"]); m[f"sweepCand{t}"] = str(sw.loc[t, "candidates"])
    amp = pd.read_csv(RESULTS / "localizer_recall" / "blind_kc_amplitudes.csv"); amp = amp[amp.in_n2]
    m["blindBelow"], m["blindN"] = str(int((amp.p2p_uv < 75).sum())), str(len(amp))
    # ---- representation variants (variants.py)
    v = pd.read_csv(RESULTS / "variants" / "variants.csv").set_index("variant")
    key = {"waveform_C4": "WavCfour", "waveform_C3": "WavCthree", "waveform_F3": "WavFthree", "waveform_F4": "WavFfour",
           "waveform_C4_100Hz": "WavHundred", "waveform_C4_50Hz": "WavFifty", "waveform+amplitude": "WavAmp",
           "features_morph": "FeatMorph", "features_statspec": "FeatStat", "features_all": "FeatAll"}
    for var, k in key.items():
        for col, nm in [("f1", "Fone"), ("f1_lo", "FoneLo"), ("f1_hi", "FoneHi"), ("f1_all", "AllFone"), ("precision_all", "AllPrec"), ("hard_neg_spec", "Hard")]:
            m[f"d{k}{nm}"] = f1d(v.loc[var, col])
    dt = pd.read_csv(RESULTS / "variants" / "paired_tests.csv")
    for _, r in dt.iterrows():
        k = key[r.variant] + ("Set" if r.set.startswith("480") else "All")
        m[f"dp{k}"] = f"{r.p:.3f}"; m[f"dd{k}"] = f1d(r.f1_diff_vs_waveform_C4)
    lc = pd.read_csv(RESULTS / "variants" / "learning_curve_raw.csv").groupby("k").f1.mean()
    for k in lc.index:
        m[f"lc{['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][k]}"] = f1d(lc[k])
    # ---- DREAMS (dreams.py)
    de = pd.read_csv(RESULTS / "dreams" / "dreams_metrics_lw1.csv")
    for _, r in de.iterrows():
        k = r.evaluation.split()[0].capitalize()
        for col, nm in [("event_recall", "Rec"), ("event_precision", "Prec"), ("event_f1", "Fone"), ("cand_recall", "CandRec"),
                        ("cand_specificity", "CandSpec"), ("classifier_recall_given_localized", "ClfRec")]:
            m[f"dr{k}{nm}"] = f1d(r[col])
    m["drLocRec"] = f1d(de.localizer_recall.iloc[0])
    dist = pd.read_csv(RESULTS / "dreams" / "candidate_distributions_lw1.csv")
    m["drCandMin"] = f1d(dist[dist.dataset == "DREAMS"].candidates_per_n2_min.iloc[0])
    m["dOneCandMin"] = f1d(dist[dist.dataset == "Dataset 1"].candidates_per_n2_min.iloc[0])
    agr = pd.read_csv(RESULTS / "dreams" / "expert_agreement_dreams.csv")
    m["drAgrLo"], m["drAgrHi"] = f1d(agr.f1.min()), f1d(agr.f1.max())
    m["drAgrAll"] = f1d(200 * agr.matched.sum() / (agr.expert1.sum() + agr.expert2.sum()))
    o = pd.read_csv(RESULTS / "dreams" / "outside_n2_lw1.csv").set_index("stage")
    for st in o.index:
        m[f"drDetMin{st.replace('REM', 'Rem')}"] = f1d(o.loc[st, "detections_per_min"])
    # ---- agreement, DREAMS benchmark, synthetic, DTW, localizer checks
    ag = pd.read_csv(RESULTS / "agreement" / "agreement_dataset1.csv")
    sub = ag[ag.subject != "All"]
    m["clFoneLo"], m["clFoneHi"], m["clFoneAll"] = f1d(sub.event_f1.min()), f1d(sub.event_f1.max()), f1d(ag[ag.subject == "All"].event_f1.iloc[0])
    m["clKapLo"], m["clKapHi"] = f"{sub.kappa.min():.2f}", f"{sub.kappa.max():.2f}"
    bm = pd.read_csv(RESULTS / "dreams_benchmark" / "dreams_benchmark.csv")
    tags = {"Devuyst 2010 (reference algorithm)": "Dev", "Ours, external (Dataset 1)": "Ext",
            "Ours, external, threshold set on Dataset 1": "ExtThr", "Ours, internal (DREAMS LOEO)": "Int", "Ours, pooled": "Pool"}
    for _, r in bm.iterrows():
        k = tags[r.detector] + ("Eone" if r.reference == "Expert 1" else "Etwo")
        for col, nm in [("recall", "Rec"), ("precision", "Prec"), ("f1", "Fone"), ("det_per_min", "DetMin")]:
            m[f"bm{k}{nm}"] = f1d(r[col])
    m["bmWilcoxP"] = f"{bm.wilcoxon_p_E1.dropna().max():.3f}"
    s610 = pd.read_csv(RESULTS / "dreams_benchmark" / "dreams_benchmark_excerpts6_10.csv").set_index("detector")
    for d, t in tags.items():
        m[f"bmSix{t}Fone"] = f1d(s610.loc[d, "f1"])
    dt2 = pd.read_csv(RESULTS / "dtw_templates" / "dtw_stats.csv")
    pick = lambda rep, c, col: dt2[(dt2.representation == rep) & (dt2.contrast == c)][col].iloc[0]
    m["dtwFPcloserZ"] = f"{pick('zscored', 'FP: median index (% closer to KC template)', 'p'):.0f}"
    m["dtwFPcloserUV"] = f"{pick('microvolts', 'FP: median index (% closer to KC template)', 'p'):.0f}"
    m["dtwTPcloserZ"] = f"{pick('zscored', 'TP: median index (% closer to KC template)', 'p'):.0f}"
    m["dtwTNcloserZ"] = f"{pick('zscored', 'TN: median index (% closer to KC template)', 'p'):.0f}"
    lb = pd.read_csv(RESULTS / "localizer_checks" / "localizer_band.csv").groupby("band", sort=False)[["found", "blind_kc_n2"]].sum()
    rec = 100 * lb.found / lb.blind_kc_n2
    m["bandRecLo"], m["bandRecHi"] = f1d(rec.min()), f1d(rec.max())
    # ---- Rescoring (main text: C, F, L)
    rs = pd.read_csv(a.rescoring) if a.rescoring else load_rescoring()
    for sc in [k for k in "CFLA" if k in rs]:
        for g, nm in [("TP", "TP"), ("FP_both_nonKC", "FPboth"), ("TN", "TN"), ("FP_not_scored", "FPns"), ("FN", "FN")]:
            m[f"rs{sc}{nm}"] = f"{100 * rs.loc[rs.sample_group == g, sc].mean():.0f}"
    # ---- reference standard, agreement, subject-level tests (reference_standard.py)
    G = json.load(open(RESULTS / "reference_standard" / "summary.json"))
    mk = G["marks_total"]
    m["marksTotal"] = str(sum(mk.values())); m["marksTransferred"] = str(mk["transferred"])
    m["marksUnlabelled"] = str(mk["candidate not labelled"]); m["marksNoCand"] = str(mk["no candidate"])
    m["marksNoCandC"] = str(G["marks"]["C_semiauto"].get("no candidate", 0))
    m["marksCsemi"] = str(sum(G["marks"]["C_semiauto"].values()))
    m["noCandDur"] = f"{G['no_candidate_median_duration_s']:.2f}"; m["noCandPtp"] = f"{G['no_candidate_median_p2p_uv']:.0f}"
    u = G["untransferred_candidates"]
    m["untrN"], m["untrModel"], m["untrSVM"] = str(u["n"]), str(u["in_model_set"]), str(u["svm_kc"])
    sn = G["sensitivity_all_candidates"]
    m["sensFoneKC"], m["sensFoneExcl"] = f1d(sn["untransferred_as_kc"]["f1"]), f1d(sn["untransferred_excluded"]["f1"])
    m["locRecAllMarks"] = f1d(G["localizer_recall_all_marks"]); m["locRecCsemi"] = f1d(G["localizer_recall_C_semiauto"])
    m["setBlindImplied"] = str(G["set476"]["blind_label_implied"]); m["setDisUnmarked"] = str(G["set476"]["disagreement_blind_unmarked"])
    m["kapAll"] = f"{G['kappa_all_candidates']:.2f}"
    m["kapAllLo"], m["kapAllHi"] = f"{G['kappa_all_ci'][0]:.2f}", f"{G['kappa_all_ci'][1]:.2f}"
    kps = pd.read_csv(RESULTS / "reference_standard" / "kappa_per_subject.csv")
    m["kapAllSubjLo"], m["kapAllSubjHi"] = f"{kps.kappa_all.min():.2f}", f"{kps.kappa_all.max():.2f}"
    ea = pd.read_csv(RESULTS / "reference_standard" / "experts_vs_svm_all_candidates.csv").set_index("rater")
    for r_, t in [("C", "c"), ("L", "l"), ("SVM", "svm")]:
        for col, nm in [("recall", "Rec"), ("precision", "Prec"), ("f1", "Fone"), ("specificity", "Spec")]:
            m[f"{t}All{nm}"] = f1d(ea.loc[r_, col])
            m[f"{t}All{nm}Lo"], m[f"{t}All{nm}Hi"] = f1d(ea.loc[r_, f"{col}_lo"]), f1d(ea.loc[r_, f"{col}_hi"])
        m[f"{t}DetMin"] = f1d(ea.loc[r_, "det_per_min_median"])
    m["kcDetMin"] = f1d(G["consensus_per_min"][0])
    # subject-level paired tests replace the event-level ones (same macro names)
    st = pd.read_csv(RESULTS / "reference_standard" / "subject_level_tests.csv")
    for _, r in st.iterrows():
        if r.comparison.startswith("SVM"):
            tag = {"476": "Both", "224": "Dis", "3571": "All"}[str(r.set)] + r.comparison.split(" - ")[1] + ("Acc" if r.stat == "accuracy" else "Fone")
            m[f"p{tag}"] = f"{r.p_subject:.3f}"; m[f"d{tag}"] = f1d(r["diff"])
        else:
            var = r.comparison.split(" - ")[0]
            k = key[var] + ("Set" if str(r.set) == "480" else "All") + ("Prec" if r.stat == "precision" else "")
            m[f"dp{k}"] = f"{r.p_subject:.3f}"; m[f"dd{k}"] = f1d(r["diff"])
    rt = pd.read_csv(RESULTS / "reference_standard" / "rescoring_stratified_tests.csv")
    for _, r in rt.iterrows():
        g = "FPboth" if r.group == "FP_both_nonKC" else "FPns"
        m[f"rsP{r.scorer}{g}"] = f"{r.p_stratified:.3f}"
    cal = G["calibration_all"]
    m["calMeanP"], m["calBrierAll"], m["calBrierAllAdj"] = f"{cal['mean_p']:.2f}", f"{cal['brier']:.3f}", f"{cal['brier_adj']:.3f}"
    sp = pd.read_csv(RESULTS / "spindles" / "spindles_events.csv")
    sps = pd.read_csv(RESULTS / "spindles" / "spindles_summary.csv")
    sm_ = pd.read_csv(RESULTS / "spindles" / "spindles_models.csv")
    for c in ["F", "C"]:
        ch = c + "4"
        m[f"sigmaPct{c}"] = f"{100 * (np.exp(sp.groupby('subject')[f'sigma_logratio_{ch}'].mean().mean()) - 1):.0f}"
        m[f"spinChance{c}"] = f"{100 * sps[f'chance_{ch}'].iloc[0]:.0f}"
        m[f"spinEvents{c}"] = f1d(100 * sp[f"spindle_{ch}"].mean())
    m["sigmaQmin"] = f"{sm_[sm_.feature.str.startswith('sigma')].p_fdr.min():.2f}"
    # ---- other numbers quoted in the manuscript
    lp = pd.read_csv(RESULTS / "loso" / "loso_predictions.csv"); ms_ = lp[lp.in_model_set]
    for cat, t in [("Both KC", "BothKC"), ("Both non-KC", "BothNon"), ("Disagreement", "Dis"), ("Not scored", "NS")]:
        g = ms_[ms_.category == cat]
        m[f"cat{t}N"] = str(len(g)); m[f"cat{t}Acc"] = f1d(100 * (g.pred == g.y).mean())
        m[f"cat{t}FP"] = str(int(((g.pred == 1) & (g.y == 0)).sum())); m[f"cat{t}FN"] = str(int(((g.pred == 0) & (g.y == 1)).sum()))
    ind = ms_[ms_.category != "Disagreement"]; adj = ms_[(ms_.category == "Disagreement") & (ms_.y == 1)]
    m["indepN"] = str(len(ind)); m["indepRec"] = f1d(metrics_(ind)["recall"]); m["indepSpec"] = f1d(metrics_(ind)["specificity"])
    m["adjN"] = str(len(adj)); m["adjRec"] = f1d(100 * adj.pred.mean())
    oc = np.select([(ms_.y == 1) & (ms_.pred == 1), (ms_.y == 0) & (ms_.pred == 1), (ms_.y == 0) & (ms_.pred == 0)], ["TP", "FP", "TN"], "FN")
    for o, v in ms_.groupby(oc).p_cal.median().items():
        m[f"pcal{o}"] = f"{v:.2f}"
    md = pd.read_csv(RESULTS / "event_characterization" / "medians_by_outcome.csv", index_col=0)
    for o in ["TP", "FP", "TN", "FN"]:
        m[f"ptp{o}"] = f"{md.loc['C4_p2p', o]:.0f}"; m[f"prom{o}"] = f"{md.loc['C4_prominence', o]:.1f}"
    m["ratioFCLo"], m["ratioFCHi"] = f"{md.loc['ratio_F_C'].min():.2f}", f"{md.loc['ratio_F_C'].max():.2f}"
    cl = pd.read_csv(RESULTS / "event_characterization" / "cluster_tests.csv"); cl = cl[cl.p < 0.05]
    tn_, tp_ = cl[cl.comparison == "FP vs TN"].sort_values("t_start"), cl[cl.comparison == "FP vs TP"].sort_values("t_start")
    m["clTroughLo"], m["clTroughHi"] = f"{tn_.t_start.iloc[0]:.2f}", f"{tn_.t_end.iloc[0]:.2f}"
    m["clPosTNLo"], m["clPosTNHi"] = f"{tn_.t_start.iloc[1]:.2f}", f"{tn_.t_end.iloc[1]:.2f}"
    m["clPosTPLo"], m["clPosTPHi"] = f"{tp_.t_start.iloc[1]:.2f}", f"{tp_.t_end.iloc[1]:.2f}"
    m["clPmax"] = f"{cl.p.max():.3f}"
    sy = pd.read_csv(RESULTS / "synthetic_sensitivity" / "synthetic_sensitivity.csv"); sy = sy[sy.parameter == "prominence"].set_index("value").frac_kc
    m["synOne"], m["synFour"], m["synTP"] = f"{sy.loc[1.0]:.0f}", f"{sy.loc[4.0]:.0f}", f"{sy.loc[7.4]:.0f}"
    rs_ = rs; fp_ = rs_[rs_.sample_group == "FP_both_nonKC"]; tn2 = rs_[rs_.sample_group == "TN"]
    m["rsTwoFP"] = f"{100 * ((fp_[list('CFL')].sum(1)) >= 2).mean():.0f}"; m["rsTwoTN"] = f"{100 * ((tn2[list('CFL')].sum(1)) >= 2).mean():.0f}"
    m["rsAllThreeFP"] = str(int((fp_[list('CFL')].sum(1) == 3).sum()))
    from sklearn.metrics import cohen_kappa_score
    from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
    m["rsIntraC"] = f"{cohen_kappa_score(rs_.CG_raw.fillna(0).astype(int), rs_.C):.2f}"
    m["rsIntraL"] = f"{cohen_kappa_score(rs_.LG_raw.fillna(0).astype(int), rs_.L):.2f}"
    m["rsFleiss"] = f"{fleiss_kappa(aggregate_raters(rs_[list('CFL')].to_numpy())[0]):.2f}"
    vp = {n: pd.read_csv(RESULTS / "variants" / f"pred_{n}.csv").iloc[:, 0].to_numpy() for n in ["waveform_C4", "waveform+amplitude"]}
    yy = lp.y.to_numpy()
    fpw, fpa = (vp["waveform_C4"] == 1) & (yy == 0), (vp["waveform+amplitude"] == 1) & (yy == 0)
    m["ampRemoved"], m["ampFPref"], m["ampAdded"] = str(int((fpw & ~fpa).sum())), str(int(fpw.sum())), str(int((fpa & ~fpw).sum()))
    m["ampFPnet"] = str(int(fpw.sum() - fpa.sum())); m["ampFPalt"] = str(int(fpa.sum()))
    m["ampSubjImproved"] = str(int(sum(metrics_(g.assign(pred=vp["waveform+amplitude"][g.index]))["precision"] >
                                       metrics_(g.assign(pred=vp["waveform_C4"][g.index]))["precision"] for _, g in lp.groupby("Subject"))))
    # write
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    m = {re.sub(r"\d", lambda d: words[int(d.group())].capitalize(), k): v for k, v in m.items()}   # LaTeX names: letters only
    lines = ["% Generated by analysis/make_macros.py -- do not edit by hand"]
    for k in sorted(m):
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\{k}}}{{{m[k]}}}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(len(m), "macros written")


if __name__ == "__main__":
    main()
