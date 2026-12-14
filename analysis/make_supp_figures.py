"""Figures of the Supplementary Material.

figS_eval.pdf         calibration, precision-recall curve over all candidates and DREAMS evaluation
figS_physiology.pdf   event-related spectral maps (C4) and synthetic sensitivity curves
(fig_calibration and fig_dreams draw earlier versions of these panels and are kept for reference.)
Usage: python make_supp_figures.py [--out <folder>]   (default: results/figures)
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS
from plotstyle import apply_style, panel_letter

OUTCOMES = ["TP", "FP", "TN", "FN"]
COL = {"TP": "#08519C", "FN": "#6BAED6", "TN": "#7A5C12", "FP": "#E69F00"}   # hue = reference class (blue KC, amber non-KC); dark = correct, light = error


def save(fig, out, name):
    """Save a figure as PDF (for the manuscript) and PNG (preview)."""
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png")
    plt.close(fig)


def fig_calibration(out):
    rel = pd.read_csv(RESULTS / "loso" / "reliability.csv")
    pr = pd.read_csv(RESULTS / "experts_vs_svm" / "pr_curve.csv")
    lc = pd.read_csv(RESULTS / "variants" / "learning_curve_raw.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3), gridspec_kw=dict(wspace=0.45))
    ax[0].plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--")
    ax[0].plot(rel.mean_p, rel.frac_kc, "o-", color="#0072B2", ms=3.5, lw=1)
    ax[0].set_xlabel("Calibrated P(KC)"); ax[0].set_ylabel("Observed fraction of KCs"); ax[0].set_title("Calibration (model set)")
    ax[1].plot(pr.recall, pr.precision, color="#0072B2", lw=1.2)
    ax[1].axhline(0.067, color="#999999", lw=0.8, ls="--"); ax[1].text(0.02, 0.09, "chance (6.7%)", fontsize=7, color="#4D4D4D")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("All candidates (AP 0.47)")
    ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
    g = lc.groupby("k").f1
    ax[2].errorbar(g.mean().index, g.mean(), yerr=g.std(), fmt="o-", color="#0072B2", ms=3.5, lw=1, capsize=2)
    ax[2].set_xlabel("Training subjects"); ax[2].set_ylabel("F1 (%)"); ax[2].set_title("Learning curve")
    for a, L in zip(ax, "ABC"):
        panel_letter(a, L, case="upper", dx=-0.32)
    save(fig, out, "figS_calibration")


def fig_physiology(out):
    z = np.load(RESULTS / "event_characterization" / "tfr_maps.npz"); f, t = z["freqs"], z["times"]
    syn = pd.read_csv(RESULTS / "synthetic_sensitivity" / "synthetic_sensitivity.csv")
    fig = plt.figure(figsize=(7.16, 4.4))
    outer = fig.add_gridspec(2, 1, hspace=0.6)
    top = outer[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.15)
    bot = outer[1].subgridspec(1, 4, wspace=0.35)
    vmax = 3
    for k, o in enumerate(OUTCOMES):
        a = fig.add_subplot(top[0, k])
        im = a.pcolormesh(t, f, z[f"{o}_median"][0], cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
        a.set_title(o); a.set_xlabel("Time (s)"); a.set_xlim(-2.5, 2.5)
        if k == 0:
            a.set_ylabel("Frequency (Hz)"); panel_letter(a, "A", case="upper", dx=-0.35)
        else:
            a.set_yticklabels([])
    cb = fig.colorbar(im, cax=fig.add_subplot(top[0, 4])); cb.set_label("Power (dB)"); cb.set_ticks([-3, 0, 3])
    panels = [("prominence", "Prominence (p2p / RMS)"), ("t_mm", "Trough-to-peak (s)"),
              ("shift", "Trough offset (s)"), ("pos_ratio", "Positive / negative peak")]
    for k, (p, lab) in enumerate(panels):
        a = fig.add_subplot(bot[0, k]); d = syn[syn.parameter == p]
        a.plot(d.value, d.frac_kc, "o-", color="#333333", ms=3, lw=1)
        a.axhline(50, color="#999999", lw=0.6, ls="--"); a.set_ylim(-4, 104)
        a.set_xlabel(lab)
        if p == "prominence":
            a.set_xscale("log"); a.set_xticks([1, 2, 4, 8, 16]); a.set_xticklabels(["1", "2", "4", "8", "16"])
        if k == 0:
            a.set_ylabel("Classified as KC (%)"); panel_letter(a, "B", case="upper", dx=-0.35)
    save(fig, out, "figS_physiology")


def fig_dreams(out):
    z = np.load(RESULTS / "dreams" / "external_waveforms_lw1.npz")
    cv = pd.read_csv(RESULTS / "dreams_benchmark" / "dreams_external_operating_curve.csv")
    bm = pd.read_csv(RESULTS / "dreams_benchmark" / "dreams_benchmark.csv")
    dev = bm[(bm.reference == "Expert 1") & bm.detector.str.startswith("Devuyst")].iloc[0]
    t = (np.arange(400) - 200) / 200
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw=dict(wspace=0.35, width_ratios=[1.3, 1]))
    for o in ["TN", "FN", "TP", "FP"]:
        m, c = z[f"{o}_mean"], z[f"{o}_ci"]
        ax[0].fill_between(t, m - c, m + c, color=COL[o], alpha=0.2, lw=0)
        ax[0].plot(t, m, color=COL[o], lw=1.6 if o == "FP" else 1.0, label=f"{o} (n = {int(z[f'{o}_n'])})")
    ax[0].set_xlabel("Time from trough (s)"); ax[0].set_ylabel("Amplitude (µV)"); ax[0].set_title("External model, candidate level")
    h, l = ax[0].get_legend_handles_labels(); od = [next(i for i, x in enumerate(l) if x.startswith(o)) for o in ["TP", "FN", "TN", "FP"]]
    ax[0].legend([h[i] for i in od], [l[i] for i in od], loc="lower right", fontsize=7, handlelength=1.2); ax[0].set_xlim(-1, 1)
    ax[1].plot(cv.recall, cv.precision, "o-", color="#0072B2", ms=2.5, lw=1, label="Ours (threshold sweep)")
    for _, r in cv[np.isclose(cv.threshold, 0) | cv.chosen_on_dataset1].iterrows():
        ax[1].plot(r.recall, r.precision, "s", color="#0072B2", ms=5, mfc="white")
    d0 = cv[np.isclose(cv.threshold, 0)].iloc[0]; d1 = cv[cv.chosen_on_dataset1].iloc[0]
    ax[1].annotate("default", (d0.recall, d0.precision), xytext=(-38, 6), textcoords="offset points", fontsize=7)
    ax[1].annotate("threshold from D1", (d1.recall, d1.precision), xytext=(6, 2), textcoords="offset points", fontsize=7)
    ax[1].plot(dev.recall, dev.precision, "D", color="#000000", ms=4.5, label="Devuyst et al.")
    ax[1].set_xlabel("Event recall (%)"); ax[1].set_ylabel("Event precision (%)"); ax[1].set_title("Operating points vs. Expert 1")
    ax[1].set_xlim(0, 100); ax[1].set_ylim(0, 100); ax[1].legend(loc="upper right", fontsize=7)
    for a, L in zip(ax, "AB"):
        panel_letter(a, L, case="upper", dx=-0.25)
    save(fig, out, "figS_dreams")


def fig_eval(out):
    rel = pd.read_csv(RESULTS / "loso" / "reliability.csv"); pr = pd.read_csv(RESULTS / "experts_vs_svm" / "pr_curve.csv")
    z = np.load(RESULTS / "dreams" / "external_waveforms_lw1.npz")
    cv = pd.read_csv(RESULTS / "dreams_benchmark" / "dreams_external_operating_curve.csv"); bm = pd.read_csv(RESULTS / "dreams_benchmark" / "dreams_benchmark.csv")
    dev = bm[(bm.reference == "Expert 1") & bm.detector.str.startswith("Devuyst")].iloc[0]
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.2), gridspec_kw=dict(wspace=0.6, width_ratios=[1, 1, 1.25, 1]))
    ax[0].plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--")
    ax[0].plot(rel.mean_p, rel.frac_kc, "o-", color="#0072B2", ms=3, lw=1)
    ax[0].set_xlabel("Calibrated P(KC)"); ax[0].set_ylabel("Fraction of KCs"); ax[0].set_title("Calibration")
    ax[1].plot(pr.recall, pr.precision, color="#0072B2", lw=1.2); ax[1].axhline(0.067, color="#999999", lw=0.8, ls="--")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("D1, all cand."); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
    t = (np.arange(400) - 200) / 200
    for o in ["TN", "FN", "TP", "FP"]:
        m, c = z[f"{o}_mean"], z[f"{o}_ci"]
        ax[2].fill_between(t, m - c, m + c, color=COL[o], alpha=0.2, lw=0)
        ax[2].plot(t, m, color=COL[o], lw=1.6 if o == "FP" else 1.0, label=o)
    ax[2].set_xlabel("Time (s)"); ax[2].set_ylabel("Amplitude (µV)"); ax[2].set_title("D2, external model"); ax[2].set_xlim(-1, 1); ax[2].set_ylim(-115, 165)
    h, l = ax[2].get_legend_handles_labels(); od = [next(i for i, x in enumerate(l) if x.startswith(o)) for o in ["TP", "FN", "TN", "FP"]]
    ax[2].legend([h[i] for i in od], [l[i] for i in od], loc="upper center", fontsize=7, handlelength=0.9, ncol=4, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1)
    ax[3].plot(cv.recall, cv.precision, "o-", color="#0072B2", ms=2, lw=1)
    for _, r in cv[np.isclose(cv.threshold, 0) | cv.chosen_on_dataset1].iterrows():
        ax[3].plot(r.recall, r.precision, "s", color="#0072B2", ms=4.5, mfc="white")
    ax[3].plot(dev.recall, dev.precision, "D", color="black", ms=4)
    ax[3].set_xlabel("Event recall (%)"); ax[3].set_ylabel("Event precision (%)"); ax[3].set_title("D2 vs. Expert 1")
    ax[3].set_xlim(0, 100); ax[3].set_ylim(0, 100)
    for a, L in zip(ax, "ABCD"):
        panel_letter(a, L, case="upper", dx=-0.42, dy=1.08)
    save(fig, out, "figS_eval")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "figures"))
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    apply_style(sizes=(8, 7, 7))
    fig_eval(out); fig_physiology(out)


if __name__ == "__main__":
    main()
