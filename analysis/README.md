# Analyses of the paper

These scripts produce every number, table and figure of the paper and its
Supplementary Material from the label tables in `labels/` and the recordings.

## Data

The recordings are not part of this repository. Point `KC_DATA` to a folder
organised as follows:

```
$KC_DATA/
├── dataset1/
│   ├── raw/             ExpS11.vhdr/.vmrk/.eeg ... (BrainVision; from Forcato et al., on request)
│   └── hypnograms/      ExpS11_scoring.txt ...  (one sleep-stage code per 30-s epoch)
└── dreams/              the DREAMS K-complex database: excerpt1-10.edf, Hypnogram_excerptN.txt,
                         Visual_scoring1/2_excerptN.txt, Automatic_detection_excerptN.txt
```

The DREAMS K-complex database is part of *The DREAMS Databases and Assessment
Algorithm* (Zenodo, https://doi.org/10.5281/zenodo.2650142).

## Running

```bash
pip install -r requirements.txt          # exact versions used for the paper
KC_DATA=/path/to/data bash analysis/run_all.sh
```

Results are written to `results/`, or to `$KC_RESULTS` if set, with one folder
per script. The full run takes a few hours on a laptop. Each script can also be
run on its own, in the order below, because each one reads the outputs of the
earlier ones.

## Scripts

| Script | What it computes |
|---|---|
| `extract_windows.py` | The 2-s C4 classifier windows (and C3/F3/F4 windows) of the 3571 candidates. **Run first.** |
| `loso.py` | Leave-one-subject-out (LOSO) predictions for every candidate, Platt calibration inside the folds, and nested LOSO over C and γ; metrics on the 480-event model set with subject-bootstrap CIs. |
| `experts_vs_svm.py` | SVM vs. Experts C and L on the 476 marked candidates and the 224 disagreements; precision at the realistic prevalence; hard negatives; alternative negative sampling; precision-recall curve. |
| `localizer_recall.py` | Localizer recall against the blind annotations; amplitude-threshold sweep. |
| `event_characterization.py` | Waveform descriptors, topography, time-frequency maps and EMG of TP/FP/TN/FN; mixed models; cluster-based permutation tests. |
| `variants.py`, `variant_tests.py` | Other derivations, decimated input, waveform + amplitude, and feature-based baselines under the same nested protocol; learning curve; paired tests. |
| `dreams.py` | Dataset 2 (DREAMS): external, internal and pooled evaluation; candidate pools; localizer outside N2. |
| `dreams_benchmark.py` | Comparison with the DREAMS reference detector (Devuyst et al., 2010). |
| `dreams_topography.py` | DREAMS topography by outcome; Dataset 1 FPs removed by adding amplitude. |
| `agreement.py` | Agreement between C and L: event-level F1 and Cohen's κ. |
| `dtw_templates.py` | DTW template index of every event; one- vs. two-component Gaussian mixtures of the FPs (BIC). |
| `localizer_checks.py` | Landmark band of the localizer; DREAMS KCs missed by the localizer. |
| `synthetic_sensitivity.py` | Classifier response to synthetic KC-like windows varying one descriptor at a time. |
| `reference_standard.py` | Transfer of the expert marks to candidates, experts and SVM over all candidates, κ per subject, subject-level permutation tests, re-scoring tests, calibration at the realistic prevalence. |
| `spindles.py` | Spindle co-occurrence (YASA) and post-event sigma activity. |
| `make_supp_tables.py` | The Supplementary tables (LaTeX). |
| `make_macros.py` | Every number quoted in the manuscript, as LaTeX macros (`results/generated/results_macros.tex`). |
| `make_figures.py`, `make_supp_figures.py` | The figures (PDF and PNG). |
| `common.py`, `plotstyle.py` | Shared paths, data access, metrics and figure settings. |

## Expert A's re-scores

The adjudicator, A, also re-scored the 177 events. The paper reports these
re-scores only as adjudicator test-retest (Supplementary S8), and they are not
part of `labels/rescoring.csv`. Without them, S8 and the related macros are
produced for F, C and L only. With the authors' private table, pass
`--rescoring <file>` to `run_all.sh` (it is forwarded to `reference_standard.py`,
`make_supp_tables.py` and `make_macros.py`).

## Reproducibility

- The analyses were run with the package versions in `requirements.txt`
  (Python 3.13).
- Random seeds are fixed in each script.
- `tests/test_reproduction.py` checks that the localizer reproduces the published
  candidates exactly (it needs `KC_DATA`).
