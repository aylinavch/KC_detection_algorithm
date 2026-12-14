"""Labeling tool: annotation handling and save checks (no GUI)."""
import mne
import numpy as np

from kcdetector.labeling import session


def ann(rows):
    return mne.Annotations([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])


def test_merge_confirmations():
    a = ann([(10.0, 0.8, "noKC"), (20.0, 0.6, "noKC"), (9.9, 1.0, "KC"), (30.0, 0.7, "KC")])
    out = session.merge_confirmations(a)
    got = sorted(zip(out.onset.round(2), out.duration.round(2), out.description))
    # the candidate at 10 s is confirmed (keeps its own interval); the KC at 30 s is an added KC
    assert got == [(10.0, 0.8, "KC"), (20.0, 0.6, "noKC"), (30.0, 0.7, "KC")]


def test_one_mark_confirms_one_candidate():
    a = ann([(10.0, 0.5, "noKC"), (10.2, 0.5, "noKC"), (9.9, 0.6, "KC"), (9.95, 0.6, "KC")])
    out = session.merge_confirmations(a)
    assert sorted(out.onset.round(2)) == [10.0, 10.2] and list(out.description) == ["KC", "KC"]


def test_kc_labels_and_counts():
    a = ann([(0, 30, "2.0"), (5.0, 0.5, "KC"), (6.0, 0.5, "noKC"), (7.0, 0.5, "noKC_x")])
    k = session.kc_labels(a)
    assert list(k.description) == ["KC", "noKC", "noKC_x"]
    assert session.count_labels(k) == (1, 2)


def test_drop_repeated_onsets():
    a = ann([(1.0, 0.5, "noKC"), (1.0, 0.5, "noKC"), (2.0, 0.5, "KC")])
    assert len(session.drop_repeated_onsets(a)) == 2


def test_ready_to_save_blind_asks_for_balance():
    before = ann([])
    after = ann([(1.0, 0.5, "KC"), (3.0, 0.5, "KC"), (5.0, 0.5, "noKC")])
    asked = []
    keep_labeling = lambda q: asked.append(q) or "y"
    assert session.ready_to_save(after, before, "blind", ask=keep_labeling) is False
    assert asked
    balanced = ann([(1.0, 0.5, "KC"), (5.0, 0.5, "noKC")])
    assert session.ready_to_save(balanced, before, "blind", ask=keep_labeling) is True


def test_save_merges_and_keeps_old(tmp_path):
    path = tmp_path / "S_annotations_X_semiauto.txt"
    path.write_text("old")
    a = ann([(0, 30, "2.0"), (10.0, 0.8, "noKC"), (9.9, 0.5, "KC")])
    session.save(a, path, "semiauto")
    assert (tmp_path / "S_annotations_X_semiauto_old.txt").read_text() == "old"
    saved = mne.read_annotations(path)
    assert list(saved.description) == ["KC"] and np.isclose(saved.onset[0], 10.0)


def test_display_montage_and_stages():
    info = mne.create_info(["EOG1", "C4_1", "C3_1", "EMG1"], 200, ["eog", "eeg", "eeg", "emg"])
    raw = mne.io.RawArray(np.zeros((4, 200 * 90)), info, verbose="ERROR")
    ch = {"eog": ["EOG1"], "eeg": ["C4_1", "C3_1"], "emg": ["EMG1"]}
    shown = session.display_montage(raw, ch, ["C4_1"])
    assert shown.ch_names == ["EOG", "C4_1", "EMG"]
    st = session.stage_annotations(shown, np.array([0, 2, 2]))
    assert list(st.description) == ["0.0", "2.0", "2.0"] and list(st.onset) == [0, 30, 60]
