# K-complex labels of Dataset 1

Expert annotations of K-complexes (KCs) in N2 sleep, the localizer candidates
they were transferred to, the adjudicated reference labels and a blinded
re-scoring, as used in Vazquez Chenlo et al. (see the repository README).

The tables hold **labels and event times only**. The EEG recordings and the
hypnograms belong to the study of Forcato et al. (2020) and are not
distributed here. They are available from those authors on reasonable request.
With the recordings, `analysis/extract_windows.py` rebuilds the classifier
input exactly.

License: [CC BY 4.0](LICENSE). Please cite the paper when you use these labels.

## Recordings

The recordings are 10 early-night sleep episodes of about one hour, one per
young adult, recorded under continuous 43 dB white noise. The source group had
11 participants (22.5 ± 0.7 years, mean ± SEM, 8 female); one recording (S29)
was excluded because it had only 6 min of N2.

- Montage: F3, F4, C3, C4, P3, P4 referenced to the mastoids, plus EOG and EMG.
- Sampling and filter: 200 Hz, band-pass 0.16–35 Hz.
- Sleep stages: Rechtschaffen and Kales scoring, mapped to AASM stages.

| `subject` (paper) | `recording` (file code) |
|---|---|
| S23–S27 | ExpS11, ExpS12, ExpS17, ExpS21, ExpS28 |
| S28, S30–S33 | ExpS36, ExpS40, ExpS43, ExpS45, ExpS66 |

All times are in seconds from the start of the recording.

## Scoring protocol

Two experts, C and L, scored every recording in N2 epochs. C3 and C4 were both
displayed, together with EOG and EMG, and decisions were based mainly on C4. Each expert scored five recordings in each of two conditions,
and the assignment was counterbalanced:

| Condition | Expert C | Expert L | What the scorer did |
|---|---|---|---|
| blind | S23–S27 | S28, S30–S33 | Marked KCs and non-KC slow waves without algorithmic guidance. |
| semi-automatic | S28, S30–S33 | S23–S27 | Confirmed the localizer candidates judged to be KCs. Unconfirmed candidates were non-KC by default. The scorer could also add KCs. |

The marks were transferred to the localizer candidates by temporal overlap.

Disagreements between C and L were adjudicated by a third scorer, A. A was
blind to the scorers' identities and adjudicated before the classifier existed.

## Files

### `candidates.csv`: the 3571 localizer candidates (one row each)

| Column | Description |
|---|---|
| `candidate_id` | `<subject>_<nnnn>`, numbered by onset within the subject. |
| `subject`, `recording` | Paper code and file code. |
| `onset_s`, `duration_s` | Candidate interval from the localizer on C4 (see `kcdetector/localizer.py`). |
| `trough_s` | Centre of the classifier's 2-s window: the C4 minimum (0.16–35 Hz) of the candidate. For 4 candidates it lies one sample (5 ms) before the onset. |
| `condition_C`, `condition_L` | Condition in which each expert scored this recording. |
| `expert_C`, `expert_L` | Mark transferred to the candidate: `KC`, `non-KC`, or empty (no mark). |
| `category` | `Both KC` (126), `Both non-KC` (126), `Disagreement` (224) or `Not scored` (3095, marked by neither expert). |
| `adjudication_A` | Decision of A for the Disagreement candidates: 114 accepted (`KC`), 110 rejected (`non-KC`). |
| `reference_label` | Reference label used in the paper: 240 `KC` (Both KC and Disagreement accepted by A); every other candidate is `non-KC`. |
| `in_model_set` | 1 for the 480 candidates used to train and evaluate the model: all 240 KCs, plus, per subject, as many non-KCs, taken first from Both non-KC (124), then Not scored (115) and Disagreement (1). |

### `expert_marks.csv`: the raw marks of Experts C and L (4238 rows)

There is one row per mark, as saved by the labeling tool (`kcdetector/labeling`):
`subject`, `recording`, `scorer` (C or L), `condition` (`blind` or
`semiautomatic`), `onset_s`, `duration_s` and `label` (`KC` or `non-KC`).

In the semi-automatic files, the candidates that the scorer did not confirm are
stored as `non-KC`. These are implicit decisions. The candidates came from the
localizer version used at the time of scoring, so they need not coincide exactly
with `candidates.csv`. Marks outside N2 are included; the
analyses keep marks whose midpoint falls in an N2 epoch.

### `rescoring.csv`: blinded re-scoring of 177 candidates

The re-scored set was a stratified random sample of LOSO outcomes (the column
`sample_group`):

| Group | n |
|---|---|
| FPs among Both non-KC | 42 |
| FPs among Not scored | 15 |
| TPs | 40 |
| TNs | 40 |
| FNs | 20 |
| Disagreements rejected by A | 20 |

The events were shown in random order with anonymous identifiers. Each was a
30-s epoch centred on the C4 minimum, with all EEG derivations, EOG and EMG, and
a marker at the event. Neither the original labels nor the classifier output
were shown.

- F is the most experienced scorer among the authors and was not involved in the
  original annotation.
- C and L are the original experts, so their re-scores give test–retest data.

The columns `F`, `C` and `L` hold `KC` or `non-KC`; `*_confidence` holds the
confidence on a 1–5 scale. `loso_outcome` is the classifier's
leave-one-subject-out outcome (TP, FP, TN or FN) against `reference_label`. The
row order is the order in which the sample was drawn; the permutation tests of
the paper use it.

## Integrity checks

`tests/test_labels.py` checks the counts above. With the recordings available,
`tests/test_reproduction.py` checks that `kcdetector.find_candidates` reproduces
`onset_s` and `duration_s` of every candidate.
