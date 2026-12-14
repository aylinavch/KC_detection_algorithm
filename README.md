# K-complex detection: waveform-based SVM, labeling tool and expert labels

This repository holds the code and the labels of

> A. A. Vazquez Chenlo, M. C. Gonzalez, L. Gorosito, C. Forcato and R. Ramele,
> "A Waveform-Based SVM for K-Complex Detection: Performance in the Context of
> Inter-Expert Agreement", *IEEE Journal of Biomedical and Health Informatics* (submitted).

K-complexes (KCs) are detected in N2 sleep EEG in two stages:

1. **Localizer.** A threshold-based search over the N2 epochs of one EEG channel
   (C4 in the paper) proposes candidate slow waves. Its criteria are a peak-to-peak
   amplitude of at least 75 µV, a minimum before the maximum, and a
   minimum-to-maximum interval shorter than 1 s. Landmarks then delimit each event.
2. **Classifier.** Each candidate is represented by the 2-s window centred on its
   trough, z-scored, and classified with an RBF support vector machine
   (C = 2, γ = 'scale', balanced class weights).

The repository contains:

| Folder | Contents |
|---|---|
| `kcdetector/` | Python package: localizer, classifier and the interactive **labeling tool**. |
| `labels/` | **Dataset of expert labels** for 3571 candidates in 10 recordings: the marks of two experts, the adjudication, the reference labels and a blinded re-scoring (CC BY 4.0). |
| `analysis/` | The scripts that produce every result, table and figure of the paper. |
| `notebooks/` | Walkthroughs: the labels, and how to use the detector. |
| `tests/` | Unit tests and the reproduction check of the localizer. |

The EEG recordings of Dataset 1 belong to the study of Forcato et al. and are
**not distributed** here; they are available from those authors on reasonable
request. The DREAMS K-complex database (Dataset 2) is public
([Zenodo 2650142](https://doi.org/10.5281/zenodo.2650142)).

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/aylinavch/KC_detection_algorithm.git
cd KC_detection_algorithm
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[labeling]"                           # the package and the labeling tool
pip install -r requirements.txt                        # exact versions used for the paper (analyses)
```

## Using the detector

```python
import mne
from kcdetector import KComplexClassifier, extract_windows, find_candidates
from kcdetector.io import read_hypnogram

raw = mne.io.read_raw_brainvision("recording.vhdr", preload=True).pick(["C4_1"]).filter(0.16, 35)
x, fs = raw.get_data()[0], raw.info["sfreq"]
hypnogram = read_hypnogram("recording_scoring.txt")     # one stage code per 30-s epoch (2 = N2)

candidates = find_candidates(x, fs, hypnogram)         # [(onset_s, duration_s), ...]
windows = extract_windows(x, fs, candidates=candidates)  # 2-s trough-centred windows

clf = KComplexClassifier().fit(train_windows, train_labels)   # your labeled windows (1 = KC)
events = clf.detect(x, fs, hypnogram)                  # localizer + classifier
```

No trained model is distributed, because its support vectors are EEG windows of
Dataset 1. Train the classifier on windows labeled in your own data; the labeling
tool below produces such labels. The model is trained on balanced classes, so its
default threshold assumes a 50 % prevalence. Among real candidates KCs are much
rarer (6.7 % in Dataset 1), and the detector then over-detects: calibrate the
threshold, and ideally the model, on local data. `notebooks/02_detector.ipynb`
walks through the steps on a synthetic signal.

## Labeling tool

An interactive tool (MNE's raw browser) to annotate KCs in BrainVision recordings
that have a hypnogram. It has three modes:

| Mode | The scorer... |
|---|---|
| `blind` | marks KCs (`KC`) and non-KC slow waves (`noKC`) without guidance. |
| `semiauto` | sees the localizer candidates (as `noKC`) and confirms a KC by drawing a `KC` annotation that covers the candidate's onset. Unconfirmed candidates stay non-KC. |
| `auto` | reviews candidates that a trained model has already labeled. |

```bash
cp labeling_config.example.toml labeling_config.toml      # set the folders and subjects
python -m kcdetector.labeling --config labeling_config.toml --mode semiauto
```

The tool asks for a scorer code name. For each recording it saves
`<subject>_annotations_<scorer>_<mode>.txt` in MNE's annotation format, and a
previous file is kept as `..._old.txt`. In the browser, press `a` to switch to
annotation mode. The EOG, the selected EEG channels, a 0.5-s grid and the EMG are
shown in 30-s pages.

## Labels

`labels/` holds three tables:

- `candidates.csv`: the 3571 candidates, with the transferred expert marks, the
  agreement category, the adjudication and the reference label.
- `expert_marks.csv`: the raw marks of the two experts.
- `rescoring.csv`: the blinded re-scoring of 177 events.

The scoring protocol and every column are described in
[`labels/README.md`](labels/README.md). `notebooks/01_labels.ipynb` reproduces
the composition of the reference standard and the inter-expert agreement from
these tables alone.

## Reproducing the paper

```bash
KC_DATA=/path/to/data bash analysis/run_all.sh
```

See [`analysis/README.md`](analysis/README.md) for the expected data layout and
for what each script computes. `pytest tests` runs the unit tests and the label
checks; with `KC_DATA` set, it also checks that the localizer reproduces the
published candidates exactly.

## License

- Code: [MIT](LICENSE).
- Labels in `labels/`: [CC BY 4.0](labels/LICENSE).

If you use them, please cite the paper ([`CITATION.cff`](CITATION.cff)).

## Contact

Aylin A. Vazquez Chenlo, Instituto Tecnológico de Buenos Aires (ITBA):
ayvazquez@itba.edu.ar
