"""Main-text figures of the paper.

fig_flow.pdf       construction of the Dataset 1 evaluation sets (one column)
fig_waveforms.pdf  TP / FP / TN / FN waveforms, DBA, examples and amplitude (page width)

Reads the outputs of loso.py, event_characterization.py and dtw_templates.py.
Usage: python make_figures.py [--out <folder>]   (default: results/figures)
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common import RESULTS, SAMPLE_COLS, load_candidates
from plotstyle import apply_style, panel_letter

FS = 200
OUTCOMES = ["TP", "FP", "TN", "FN"]
COL = {"TP": "#08519C", "FN": "#6BAED6", "TN": "#7A5C12", "FP": "#E69F00"}   # hue = reference class (blue KC, amber non-KC); dark = correct, light = error
NAME = {"TP": "True positive", "FP": "False positive", "TN": "True negative", "FN": "False negative"}


def fig_flow(out: pathlib.Path) -> None:
    """Flow of the 3571 Dataset 1 candidates into the reference labels, the model set and the evaluation sets."""
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    ax.set_xlim(-0.15, 10.15); ax.set_ylim(-0.15, 11.25); ax.axis("off")
    DARK, GREY, WHITE = "#4D4D4D", "#F2F2F2", "#FFFFFF"

    def box(x, y, w, h, lines, face=GREY, edge=DARK, lw=0.8):
        """Rounded box; the first line is the heading (bold), the others detail."""
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc=face, ec=edge, lw=lw, mutation_aspect=1))
        n = len(lines); step = 0.43; top = y + h / 2 + step * (n - 1) / 2
        for k, t in enumerate(lines):
            ax.text(x + w / 2, top - k * step, t, ha="center", va="center", fontsize=7,
                    fontweight="bold" if k == 0 else "normal", color="black")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=DARK, shrinkA=0, shrinkB=0, mutation_scale=7))

    # localizer output
    box(2.0, 10.05, 6.0, 1.0, ["3571 localizer candidates", "10 subjects, N2 epochs, C4"])
    arrow(4.0, 10.05, 2.4, 9.55); arrow(6.0, 10.05, 7.6, 9.55)
    # reference labels
    box(0.0, 7.15, 4.85, 2.4, ["240 consensus KCs", "126 Both KC", "114 Disagreement,", "accepted by Expert A"],
        face="#DCEAF5", edge=COL["TP"])
    box(5.15, 7.15, 4.85, 2.4, ["3331 non-KC", "126 Both non-KC", "110 Disagreement,", "rejected by Expert A", "3095 Not scored"])
    arrow(2.4, 7.15, 3.6, 6.65); arrow(7.6, 7.15, 6.4, 6.65)
    # model set
    box(0.6, 5.05, 8.8, 1.6, ["Model set: 240 KC + 240 non-KC",
                               "non-KC per subject: 124 Both non-KC,", "115 Not scored, 1 Disagreement"],
        face="#FFFFFF", edge=DARK, lw=1.2)
    # evaluation sets
    ax.plot([0.0, 10.0], [4.55, 4.55], color="#BFBFBF", lw=0.6)
    ax.text(5.0, 4.2, "Further evaluation sets", ha="center", va="center", fontsize=7, style="italic", color=DARK)
    for (x, y), lines in [((0.0, 2.05), ["476 marked", "SVM vs. Experts C, L"]),
                          ((5.15, 2.05), ["224 Disagreements", "vs. Expert A"]),
                          ((0.0, 0.0), ["109 hard negatives", "rejected by A"]),
                          ((5.15, 0.0), ["All 3571", "KC prevalence 6.7%"])]:
        box(x, y, 4.85, 1.7, lines, face=WHITE)
    fig.savefig(out / "fig_flow.pdf")
    fig.savefig(out / "fig_flow.png")
    plt.close(fig)


def fig_waveforms(out: pathlib.Path) -> None:
    z = np.load(RESULTS / "event_characterization" / "waveforms.npz")
    cl = pd.read_csv(RESULTS / "event_characterization" / "cluster_tests.csv"); cl = cl[cl.p < 0.05]
    desc = pd.read_csv(RESULTS / "event_characterization" / "event_descriptors.csv")
    d = load_candidates()
    pred = pd.read_csv(RESULTS / "loso" / "loso_predictions.csv")
    d["pred"] = pred.pred.values
    ms = d[d.in_model_set].copy()
    ms["outcome"] = np.select([(ms.y == 1) & (ms.pred == 1), (ms.y == 0) & (ms.pred == 1), (ms.y == 0) & (ms.pred == 0)],
                              ["TP", "FP", "TN"], "FN")
    t = (np.arange(400) - 200) / FS
    n = desc.outcome.value_counts()

    fig = plt.figure(figsize=(7.16, 4.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.55)
    top = outer[0].subgridspec(1, 10, wspace=1.2)
    bottom = outer[1].subgridspec(1, 4, wspace=0.12)
    axA = fig.add_subplot(top[0, 0:4]); axB = fig.add_subplot(top[0, 4:6])
    axD1 = fig.add_subplot(top[0, 6:8]); axD2 = fig.add_subplot(top[0, 8:10])
    # A: mean +- 95% CI
    for o in ["TN", "FN", "TP", "FP"]:
        m, c = z[f"{o}_mean"], z[f"{o}_ci"]
        lw = 1.6 if o == "FP" else 1.0
        axA.fill_between(t, m - c, m + c, color=COL[o], alpha=0.18, lw=0)
        axA.plot(t, m, color=COL[o], lw=lw, label=f"{o} (n = {n[o]})")
    ymin = min(z[f"{o}_mean"].min() - z[f"{o}_ci"].max() for o in OUTCOMES)
    for i, (comp, g) in enumerate(cl.groupby("comparison")):
        y = ymin - 14 - 22 * i
        for _, r in g.iterrows():
            axA.plot([r.t_start, r.t_end], [y, y], color=COL["TN" if "TN" in comp else "TP"], lw=2.2, solid_capstyle="butt")
        axA.text(-0.97, y, comp, fontsize=7, va="center", ha="left", color="#4D4D4D")
    axA.set_xlabel("Time from trough (s)"); axA.set_ylabel("Amplitude (µV)")
    axA.set_title("FPs between TPs and TNs")
    h, l = axA.get_legend_handles_labels(); order = [next(i for i, x in enumerate(l) if x.startswith(o)) for o in ["TP", "FN", "TN", "FP"]]
    axA.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", fontsize=7, handlelength=1.2, borderaxespad=0.2)
    axA.set_xlim(-1, 1); axA.set_ylim(ymin - 14 - 22 * len(cl.comparison.unique()) + 6, 140)
    # B: DTW template index (z-scored shape): distance to non-KC minus distance to KC template
    dtw = pd.read_csv(RESULTS / "dtw_templates" / "dtw_template_index.csv")
    rngb = np.random.default_rng(5)
    for i, o in enumerate(OUTCOMES):
        v = dtw.loc[dtw.outcome == o, "index_zscored"].to_numpy()
        axB.scatter(i + rngb.uniform(-0.18, 0.18, len(v)), v, s=3, color=COL[o], alpha=0.45, lw=0)
        axB.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="black", lw=1.4)
    axB.axhline(0, color="#999999", lw=0.6, ls="--", zorder=0)
    axB.set_xticks(range(4)); axB.set_xticklabels(OUTCOMES); axB.set_title("Shape index")
    axB.text(3.45, axB.get_ylim()[1], "closer to KC", fontsize=7, ha="right", va="top", color="#4D4D4D")
    # D: amplitude and prominence strips
    rng = np.random.default_rng(3)
    for ax, col, lab in [(axD1, "C4_p2p", "Peak-to-peak (µV)"), (axD2, "C4_prominence", "Prominence (p2p / RMS)")]:
        for i, o in enumerate(OUTCOMES):
            v = desc.loc[desc.outcome == o, col].to_numpy()
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=3, color=COL[o], alpha=0.45, lw=0)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="black", lw=1.4)
        ax.set_xticks(range(4)); ax.set_xticklabels(OUTCOMES)
        ax.set_yscale("log"); ax.margins(x=0.08)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    axD1.set_title("Peak-to-peak (µV)"); axD2.set_title("Prominence")
    # C: interquartile band of all events, and the three events closest to the class median waveform
    axC = [fig.add_subplot(bottom[0, k]) for k in range(4)]
    lims = []
    for k, o in enumerate(OUTCOMES):
        W_all = ms.loc[ms.outcome == o, SAMPLE_COLS].to_numpy(float)
        q25, med, q75 = np.percentile(W_all, [25, 50, 75], axis=0)
        axC[k].fill_between(t, q25, q75, color=COL[o], alpha=0.15, lw=0)
        # representative examples: typical amplitude (middle tertile of peak-to-peak) and the highest
        # correlation with the class median waveform
        p2p = np.ptp(W_all[:, 100:300], axis=1)
        mid = np.where((p2p >= np.percentile(p2p, 100 / 3)) & (p2p <= np.percentile(p2p, 200 / 3)))[0]
        r = np.array([np.corrcoef(W_all[i], med)[0, 1] for i in mid])
        W = W_all[mid[np.argsort(-r)[:3]]]
        for j, w in enumerate(W):
            axC[k].plot(t, w, color=COL[o], lw=0.8, alpha=[1, 0.7, 0.45][j])
        axC[k].set_title(f"{NAME[o]} examples"); axC[k].set_xlabel("Time (s)"); axC[k].set_xlim(-1, 1)
        axC[k].set_xticks([-0.5, 0, 0.5])
        lims.append((min(W.min(), q25.min()), max(W.max(), q75.max())))
    lo, hi = min(l for l, _ in lims), max(h for _, h in lims)
    for k in range(4):
        axC[k].set_ylim(lo - 8, hi + 8)
        if k:
            plt.setp(axC[k].get_yticklabels(), visible=False)
    axC[0].set_ylabel("Amplitude (µV)")
    for ax, L, dx in [(axA, "A", -0.2), (axB, "B", -0.28), (axC[0], "C", -0.2), (axD1, "D", -0.26)]:
        panel_letter(ax, L, case="upper", dx=dx)
    fig.savefig(out / "fig_waveforms.pdf")
    fig.savefig(out / "fig_waveforms.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "figures"))
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    apply_style(sizes=(8, 7, 7))
    fig_flow(out)
    fig_waveforms(out)


if __name__ == "__main__":
    main()
