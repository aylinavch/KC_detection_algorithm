#!/usr/bin/env bash
# Run every analysis of the paper, in dependency order, then the tables, macros and figures.
#
#   KC_DATA=/path/to/data bash analysis/run_all.sh
#
# KC_DATA must contain dataset1/raw, dataset1/hypnograms and dreams (see analysis/README.md).
# Optional: --rescoring <private table with Expert A's re-scores> (see analysis/README.md).
# Results go to $KC_RESULTS (default: results/). The full run takes a few hours on a laptop;
# variants.py and the bootstrap/permutation steps dominate.
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg PYTHONWARNINGS=ignore

steps=(
  extract_windows        # 2-s windows from the recordings (needed by everything else)
  loso                   # leave-one-subject-out predictions, calibration, nested LOSO
  experts_vs_svm         # SVM vs experts, prevalence, hard negatives
  localizer_recall       # localizer recall vs blind annotations, threshold sweep
  event_characterization # descriptors, topography, time-frequency, cluster tests
  variants               # input representations and feature-based baselines (nested LOSO)
  variant_tests          # paired tests of the variants
  dreams                 # Dataset 2 (DREAMS): external, internal and pooled evaluation
  agreement              # inter-rater agreement in Dataset 1
  dreams_benchmark       # comparison with the DREAMS reference detector
  dreams_topography      # DREAMS topography; FPs removed by adding amplitude
  dtw_templates          # DTW template index of every event
  localizer_checks       # landmark band; DREAMS KCs missed by the localizer
  synthetic_sensitivity  # classifier response to synthetic KC-like waveforms
  reference_standard     # reference standard audit, agreement, subject-level tests, re-scoring
  spindles               # spindle co-occurrence and post-event sigma activity
)
for s in "${steps[@]}"; do
  echo "=== $s"
  if [ "$s" = reference_standard ]; then python "$s.py" "$@"; else python "$s.py"; fi
done
python make_supp_tables.py "$@"
python make_macros.py "$@"
python make_figures.py
python make_supp_figures.py
