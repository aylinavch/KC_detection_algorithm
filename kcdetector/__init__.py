"""kcdetector: waveform-based K-complex detection in N2 sleep EEG.

The detector has two stages:

1. :mod:`kcdetector.localizer` scans single-channel EEG in N2 epochs and returns
   candidate slow waves (onset, duration) that satisfy simple amplitude and
   polarity criteria.
2. :mod:`kcdetector.classifier` centres a 2-s window on each candidate's trough,
   z-scores it and classifies it with an RBF support vector machine.

:mod:`kcdetector.labeling` contains the interactive tool used to annotate the
candidates (blind, semi-automatic and automatic modes).

Reference: Vazquez Chenlo et al., "A Waveform-Based SVM for K-Complex Detection:
Performance in the Context of Inter-Expert Agreement", IEEE JBHI (under review).
"""
from kcdetector.classifier import KComplexClassifier, extract_windows, row_zscore
from kcdetector.localizer import find_candidates

__all__ = ["find_candidates", "extract_windows", "row_zscore", "KComplexClassifier"]
__version__ = "1.0.0"
