"""Integrity of the published label tables (labels/*.csv)."""
from pathlib import Path

import pandas as pd
import pytest

LABELS = Path(__file__).resolve().parents[1] / "labels"


@pytest.fixture(scope="module")
def cand():
    return pd.read_csv(LABELS / "candidates.csv")


def test_candidate_counts(cand):
    assert len(cand) == 3571 and cand.candidate_id.is_unique
    assert cand.subject.nunique() == 10
    assert cand.category.value_counts().to_dict() == {"Not scored": 3095, "Disagreement": 224,
                                                      "Both KC": 126, "Both non-KC": 126}
    assert (cand.reference_label == "KC").sum() == 240


def test_categories_follow_expert_marks(cand):
    both = cand.expert_C.notna() & cand.expert_L.notna()
    assert both.sum() == 476 == (cand.category != "Not scored").sum()
    agree = both & (cand.expert_C == cand.expert_L)
    assert (cand.loc[agree, "category"] != "Disagreement").all()
    assert (cand.loc[both & ~agree, "category"] == "Disagreement").all()


def test_reference_label(cand):
    dis = cand.category == "Disagreement"
    assert cand.loc[dis, "adjudication_A"].value_counts().to_dict() == {"KC": 114, "non-KC": 110}
    assert cand.loc[~dis, "adjudication_A"].isna().all()
    kc = (cand.category == "Both KC") | (dis & (cand.adjudication_A == "KC"))
    assert ((cand.reference_label == "KC") == kc).all()


def test_model_set(cand):
    m = cand[cand.in_model_set == 1]
    assert len(m) == 480 and (m.reference_label == "KC").sum() == 240
    per = m.groupby("subject").reference_label.value_counts().unstack()
    assert (per["KC"] == per["non-KC"]).all()                # balanced within each subject
    assert m[m.reference_label == "non-KC"].category.value_counts().to_dict() == {
        "Both non-KC": 124, "Not scored": 115, "Disagreement": 1}


def test_troughs_inside_candidates(cand):
    # the window centre is the C4 minimum of the candidate (4 lie one sample before the onset)
    early = cand.trough_s < cand.onset_s - 1e-9
    assert early.sum() == 4 and (cand.onset_s - cand.trough_s)[early].max() <= 0.005 + 1e-9
    assert (cand.trough_s <= cand.onset_s + cand.duration_s + 0.005).all()
    assert ((cand.duration_s >= 0.5 - 1e-9) & (cand.duration_s <= 2.0 + 1e-9)).all()


def test_expert_marks():
    m = pd.read_csv(LABELS / "expert_marks.csv")
    assert set(m.scorer) == {"C", "L"} and set(m.condition) == {"blind", "semiautomatic"}
    assert set(m.label) == {"KC", "non-KC"}
    # each expert scored five recordings in each condition
    assert (m.groupby(["scorer", "condition"]).recording.nunique() == 5).all()


def test_rescoring(cand):
    r = pd.read_csv(LABELS / "rescoring.csv")
    assert len(r) == 177 and r.candidate_id.isin(cand.candidate_id).all()
    assert r.sample_group.value_counts().to_dict() == {"FP_both_nonKC": 42, "TP": 40, "TN": 40,
                                                       "Disagreement_rejected_by_A": 20, "FN": 20, "FP_not_scored": 15}
    for s in "FCL":
        assert set(r[s]) <= {"KC", "non-KC"} and r[f"{s}_confidence"].between(1, 5).all()
