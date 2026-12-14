"""Comparison with the published DREAMS K-complex detector.

The DREAMS database ships the detections of the reference algorithm of Devuyst et
al. (2010) for every excerpt (Automatic_detection_excerptN.txt). They are compared
with our pipeline (external, internal and pooled training; per-candidate predictions
from dreams.py) against Expert 1 (all 10 excerpts) and Expert 2 (excerpts
1-5), in N2, with one-to-one event matching. Note: the reference algorithm was
developed on this database, so its scores are in-sample.
Outputs: results/dreams_benchmark/dreams_benchmark.csv, dreams_benchmark_per_excerpt.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import DREAMS_DIR, RESULTS, out_dir
from dreams import hypno_30s, load_annot, match, stage_of

DETECTORS = {"Devuyst 2010 (reference algorithm)": None, "Ours, external (Dataset 1)": "dec_external",
             "Ours, external, threshold set on Dataset 1": "dec_external_thrD1",
             "Ours, internal (DREAMS LOEO)": "dec_internal", "Ours, pooled": "dec_pooled"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(RESULTS / "dreams" / "dreams_candidates_lw1.csv"),
                    help="per-candidate predictions written by dreams.py")
    ap.add_argument("--loso", default=str(RESULTS / "loso" / "loso_predictions.csv"),
                    help="LOSO predictions written by loso.py")
    ap.add_argument("--out", default=str(out_dir("dreams_benchmark")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    folder = str(DREAMS_DIR)
    cand = pd.read_csv(a.candidates)
    # operating point: threshold chosen on Dataset 1 (LOSO decision values over all 3571
    # candidates, realistic prevalence) to maximise F1, then applied unchanged to DREAMS
    d1 = pd.read_csv(a.loso)
    grid = np.quantile(d1.decision, np.linspace(0.5, 0.995, 400))
    f1s = [2 * ((d1.decision > t) & (d1.y == 1)).sum() / ((d1.decision > t).sum() + d1.y.sum()) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])
    cand["dec_external_thrD1"] = cand.dec_external - thr
    rows = []
    for k in range(1, 11):
        stages = hypno_30s(f"{folder}/Hypnogram_excerpt{k}.txt")
        refs = {"Expert 1": load_annot(f"{folder}/Visual_scoring1_excerpt{k}.txt")}
        if k <= 5:
            refs["Expert 2"] = load_annot(f"{folder}/Visual_scoring2_excerpt{k}.txt")
        refs = {n: r[stage_of(r, stages) == "2"] for n, r in refs.items()}
        auto = load_annot(f"{folder}/Automatic_detection_excerpt{k}.txt")
        auto = auto[stage_of(auto, stages) == "2"] if len(auto) else auto
        g = cand[cand.excerpt == k]
        for name, col in DETECTORS.items():
            det = auto if col is None else g.loc[g[col] > 0, ["start", "end"]].to_numpy()
            for rname, ref in refs.items():
                rows.append(dict(excerpt=k, detector=name, reference=rname, n_ref=len(ref), n_det=len(det),
                                 matched=int(match(ref, det).sum()), n2_min=stages.count("2") * 0.5))
    per = pd.DataFrame(rows)
    per["recall"] = 100 * per.matched / per.n_ref
    per["precision"] = 100 * per.matched / per.n_det.replace(0, np.nan)
    per["f1"] = 200 * per.matched / (per.n_ref + per.n_det).replace(0, np.nan)
    per["det_per_min"] = per.n_det / per.n2_min
    per.to_csv(os.path.join(a.out, "dreams_benchmark_per_excerpt.csv"), index=False)
    agg = per.groupby(["reference", "detector"])[["n_ref", "n_det", "matched", "n2_min"]].sum().reset_index()
    agg["recall"] = 100 * agg.matched / agg.n_ref
    agg["precision"] = 100 * agg.matched / agg.n_det
    agg["f1"] = 200 * agg.matched / (agg.n_ref + agg.n_det)
    agg["det_per_min"] = agg.n_det / agg.n2_min
    # paired comparison of per-excerpt F1 against the reference algorithm (Expert 1, 10 excerpts)
    e1 = per[per.reference == "Expert 1"].pivot(index="excerpt", columns="detector", values="f1")
    ref_name = "Devuyst 2010 (reference algorithm)"
    tests = {}
    for name in DETECTORS:
        if name != ref_name:
            diff = (e1[name] - e1[ref_name]).dropna()
            tests[name] = (diff.median(), wilcoxon(diff).pvalue if (diff != 0).any() else 1.0)
    agg["median_f1_diff_vs_devuyst_E1"] = agg.detector.map(lambda n: tests.get(n, (np.nan, np.nan))[0])
    agg["wilcoxon_p_E1"] = agg.detector.map(lambda n: tests.get(n, (np.nan, np.nan))[1])
    agg.loc[agg.reference != "Expert 1", ["median_f1_diff_vs_devuyst_E1", "wilcoxon_p_E1"]] = np.nan
    agg.to_csv(os.path.join(a.out, "dreams_benchmark.csv"), index=False)
    # excerpts 6-10: outside the set on which the reference algorithm's cut-off (0.69) was tuned
    sub = per[(per.reference == "Expert 1") & (per.excerpt >= 6)].groupby("detector")[["n_ref", "n_det", "matched"]].sum()
    sub["recall"] = 100 * sub.matched / sub.n_ref; sub["precision"] = 100 * sub.matched / sub.n_det
    sub["f1"] = 200 * sub.matched / (sub.n_ref + sub.n_det)
    sub.to_csv(os.path.join(a.out, "dreams_benchmark_excerpts6_10.csv"))
    print("Expert 1, excerpts 6-10:"); print(sub.round(1).to_string())
    curve = []
    for t in sorted(set([0.0, thr] + list(np.linspace(-0.5, 2.0, 26)))):
        tot = dict(threshold=t, n_ref=0, n_det=0, matched=0)
        for k in range(1, 11):
            stages = hypno_30s(f"{folder}/Hypnogram_excerpt{k}.txt")
            ref = load_annot(f"{folder}/Visual_scoring1_excerpt{k}.txt"); ref = ref[stage_of(ref, stages) == "2"]
            g = cand[cand.excerpt == k]; det = g.loc[g.dec_external > t, ["start", "end"]].to_numpy()
            tot["n_ref"] += len(ref); tot["n_det"] += len(det); tot["matched"] += int(match(ref, det).sum())
        curve.append(tot)
    cv = pd.DataFrame(curve)
    cv["recall"] = 100 * cv.matched / cv.n_ref; cv["precision"] = 100 * cv.matched / cv.n_det
    cv["f1"] = 200 * cv.matched / (cv.n_ref + cv.n_det)
    cv["chosen_on_dataset1"] = np.isclose(cv.threshold, thr)
    cv.to_csv(os.path.join(a.out, "dreams_external_operating_curve.csv"), index=False)
    print(f"threshold chosen on Dataset 1: {thr:.3f} (Dataset-1 all-candidate F1 {100 * max(f1s):.1f})")
    print(cv.round(2).to_string())
    pd.set_option("display.width", 220)
    print(agg.round(2).to_string())
    print(e1.round(1).to_string())


if __name__ == "__main__":
    main()
