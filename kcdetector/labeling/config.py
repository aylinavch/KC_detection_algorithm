"""Configuration of the labeling tool (a TOML file).

Example (``labeling_config.example.toml`` in the repository root)::

    recordings_dir  = "/path/to/dataset1/raw"         # <subject>.vhdr
    hypnograms_dir  = "/path/to/dataset1/hypnograms"  # <subject>_scoring.txt
    annotations_dir = "/path/to/annotations"          # output folder
    subjects        = ["ExpS11", "ExpS12"]
    eeg_channels    = ["C4_1"]                        # shown and used by the localizer (first one)
    model           = "/path/to/kc_model.joblib"      # only for the automatic mode

    [bands]                                           # band-pass per channel type (Hz)
    eeg = [0.16, 35]
    eog = [0.16, 10]
    emg = [10, 90]
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:                       # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


@dataclass
class LabelingConfig:
    """Paths and parameters of a labeling session."""

    recordings_dir: Path
    hypnograms_dir: Path
    annotations_dir: Path
    subjects: list[str]
    eeg_channels: list[str] = field(default_factory=lambda: ["C4_1"])
    bands: dict[str, list[float]] = field(default_factory=lambda: {"eeg": [0.16, 35], "eog": [0.16, 10],
                                                                   "emg": [10, 90]})
    model: Path | None = None

    def recording(self, subject: str) -> Path:
        return self.recordings_dir / f"{subject}.vhdr"

    def hypnogram(self, subject: str) -> Path:
        return self.hypnograms_dir / f"{subject}_scoring.txt"

    def annotations(self, subject: str, scorer: str, mode: str) -> Path:
        """Output file: ``<subject>_annotations_<scorer>_<mode>.txt`` (MNE annotation format)."""
        return self.annotations_dir / f"{subject}_annotations_{scorer}_{mode}.txt"


def load_config(path: str | os.PathLike) -> LabelingConfig:
    """Read a TOML configuration file."""
    with open(path, "rb") as f:
        c = tomllib.load(f)
    missing = {"recordings_dir", "hypnograms_dir", "annotations_dir", "subjects"} - set(c)
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    cfg = LabelingConfig(recordings_dir=Path(c["recordings_dir"]).expanduser(),
                         hypnograms_dir=Path(c["hypnograms_dir"]).expanduser(),
                         annotations_dir=Path(c["annotations_dir"]).expanduser(),
                         subjects=list(c["subjects"]))
    if "eeg_channels" in c:
        cfg.eeg_channels = list(c["eeg_channels"])
    if "bands" in c:
        cfg.bands.update({k: list(v) for k, v in c["bands"].items()})
    if c.get("model"):
        cfg.model = Path(c["model"]).expanduser()
    cfg.annotations_dir.mkdir(parents=True, exist_ok=True)
    return cfg
