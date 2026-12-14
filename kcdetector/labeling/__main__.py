"""Command line of the labeling tool.

Usage::

    python -m kcdetector.labeling --config labeling_config.toml --mode semiauto
    python -m kcdetector.labeling --config labeling_config.toml --mode blind --subjects ExpS11

The scorer is asked for a code name, which is part of the output file name.
"""
from __future__ import annotations

import argparse

from kcdetector.labeling import session, viewer
from kcdetector.labeling.config import load_config


def label_subject(subject: str, cfg, mode: str, scorer: str) -> None:
    """Prepare one recording, open the browser and save when the scorer is done."""
    path = cfg.annotations(subject, scorer, mode)
    raw = session.load_previous(session.prepare(subject, cfg, mode), path)
    raw.set_annotations(session.drop_repeated_onsets(raw.annotations))
    initial = raw.annotations.copy()
    while True:
        before = raw.annotations.copy()
        shown = viewer.browse(raw, title=f"{subject} ({mode})")
        raw.set_annotations(session.drop_repeated_onsets(shown.annotations))   # keep the edits
        if session.ready_to_save(raw.annotations, before, mode):
            if raw.annotations != initial:
                session.save(raw.annotations, path, mode)
            return


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m kcdetector.labeling", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="TOML configuration file")
    ap.add_argument("--mode", choices=session.MODES, default="blind")
    ap.add_argument("--subjects", nargs="*", help="subset of the subjects in the configuration")
    ap.add_argument("--scorer", help="scorer code name (asked if omitted)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    scorer = a.scorer or input("\nScorer code name: ").strip()
    for subject in a.subjects or cfg.subjects:
        print(f"\n{'-' * 30} {subject} {'-' * 30}\n")
        label_subject(subject, cfg, a.mode, scorer)


if __name__ == "__main__":
    main()
