"""Dataset 2: the DREAMS K-complex database.

For each excerpt: CZ-A1, band-pass 0.3-30 Hz (as in the original analysis), 5-s
hypnogram converted to 30-s epochs by majority vote, localizer on N2
(and, separately, on all sleep stages), 2-s windows centred on the candidate trough.
The DREAMS EDF files store EEG in microvolts without a unit MNE recognises; the
signal is passed to the localizer with signal_unit="uV" so that the 75 uV
criterion is applied. The localizer window is 1 s, as for Dataset 1.

Evaluations
  external   model trained on the 480 Dataset-1 events, applied to all DREAMS candidates
  internal   leave-one-excerpt-out, trained on DREAMS candidates (1:1 undersampling)
  pooled     trained on Dataset 1 (480) + DREAMS (other excerpts, 1:1)
Metrics are reported at candidate level and at
event level with one-to-one matching of expert annotations to detections, and the
event-level recall is decomposed into localizer recall x classifier recall.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

os.environ.setdefault("MPLBACKEND", "Agg")
import mne
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.svm import SVC

from common import DREAMS_DIR, SVM_PARAMS, load_candidates, metrics, n2_minutes, out_dir, row_zscore, windows
from kcdetector.localizer import find_candidates

FS = 200
STAGE_NAME = {"5": "W", "4": "REM", "3": "N1", "2": "N2", "1": "N3", "0": "N3"}   # R&K S3/S4 -> N3


def hypno_30s(path5: str) -> list[str]:
    st = [l.strip() for l in open(path5) if l.strip() and not l.strip().startswith("[")]
    return [Counter(st[i:i + 6]).most_common(1)[0][0] for i in range(0, len(st), 6)]


def load_annot(path: str) -> np.ndarray:
    rows = [l.split() for l in open(path).readlines()[1:] if len(l.split()) >= 2]
    return np.array([[float(a), float(a) + float(b)] for a, b, *_ in rows]) if rows else np.zeros((0, 2))


def stage_of(intervals: np.ndarray, stages: list[str]) -> np.ndarray:
    mid = ((intervals[:, 0] + intervals[:, 1]) / 2 // 30).astype(int)
    return np.array([stages[i] if i < len(stages) else "?" for i in mid])


def match(ref: np.ndarray, det: np.ndarray) -> np.ndarray:
    """One-to-one matching (max overlap). Returns a boolean array over det."""
    out = np.zeros(len(det), bool)
    if len(ref) and len(det):
        lo = np.maximum(ref[:, None, 0], det[None, :, 0]); hi = np.minimum(ref[:, None, 1], det[None, :, 1])
        ov = np.clip(hi - lo, 0, None); r, c = linear_sum_assignment(-ov)
        out[c[ov[r, c] > 0]] = True
    return out


def overlaps_any(det: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if len(ref) == 0:
        return np.zeros(len(det), bool)
    return ((ref[None, :, 0] <= det[:, None, 1]) & (ref[None, :, 1] >= det[:, None, 0])).any(1)


def run_excerpt(folder: str, k: int, lw: float, allowed: list[float], band=(0.3, 30)):
    """Localize candidates in DREAMS excerpt ``k`` (CZ-A1) and cut their trough-centred windows (uV)."""
    raw = mne.io.read_raw_edf(f"{folder}/excerpt{k}.edf", preload=True, verbose=False)
    x = raw.copy().filter(band[0], band[1], picks="CZ-A1", verbose=False).get_data(picks="CZ-A1").flatten()
    stages = hypno_30s(f"{folder}/Hypnogram_excerpt{k}.txt")
    st_loc = list(stages)
    if len(allowed) > 1:                                  # all-stage run: skip first/last epoch (localizer filter needs padding)
        st_loc[0] = st_loc[-1] = "5"
    kw = dict(stages=tuple(allowed), window_s=lw, signal_unit="uV", deduplicate=False)
    try:
        cands = find_candidates(x, FS, np.array(st_loc, float), **kw)
    except ValueError:                                    # candidate at the record edge: localizer filter cannot pad
        st_loc[0] = st_loc[-1] = "5"
        print(f"  excerpt {k}: first/last epoch excluded (record edge)", flush=True)
        cands = find_candidates(x, FS, np.array(st_loc, float), **kw)
    det = np.array([[o, o + d] for o, d in cands]) if cands else np.zeros((0, 2))
    W, keep = [], []
    for o, e in det:
        i0, i1 = int(o * FS), int(e * FS)
        t0 = i0 + int(np.argmin(x[i0:i1 + 1]))
        ok = t0 - FS >= 0 and t0 + FS <= len(x)          # drop windows truncated at the record edges
        keep.append(ok)
        if ok:
            W.append(x[t0 - FS:t0 + FS])                 # already in uV (EDF unit not recognised by MNE)
    det = det[np.array(keep, bool)] if len(det) else det
    return det, np.array(W).reshape(-1, 2 * FS), stages, len([s for s in stages if s == "2"]) * 0.5


def evaluate(name: str, df: pd.DataFrame, dec: np.ndarray, e1: dict) -> dict:
    """Candidate-level and event-level (Expert 1, N2) metrics."""
    p = (dec > 0).astype(int); cand = metrics(df.kc_cand, p)
    n_ref = n_loc = n_det_matched = n_pos = 0
    for k, g in df.groupby("excerpt"):
        ref = e1[k]; det = g[["start", "end"]].to_numpy(); pk = p[g.index]
        n_ref += len(ref); n_loc += match(ref, det).sum()
        n_det_matched += match(ref, det[pk == 1]).sum(); n_pos += pk.sum()
    rec_e = 100 * n_det_matched / n_ref; prec_e = 100 * n_det_matched / n_pos if n_pos else np.nan
    return dict(evaluation=name, cand_recall=cand["recall"], cand_specificity=cand["specificity"],
                cand_precision=cand["precision"], cand_f1=cand["f1"], TP=cand["TP"], FP=cand["FP"], FN=cand["FN"], TN=cand["TN"],
                expert1_kc_n2=n_ref, localizer_recall=100 * n_loc / n_ref,
                classifier_recall_given_localized=100 * n_det_matched / n_loc if n_loc else np.nan,
                event_recall=rec_e, event_precision=prec_e, event_f1=2 * rec_e * prec_e / (rec_e + prec_e))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(out_dir("dreams")))
    ap.add_argument("--band", type=float, nargs=2, default=[0.3, 30], help="band-pass for DREAMS (Hz)")
    ap.add_argument("--window_length", type=float, default=1.0, help="localizer sliding window (s); Dataset 1 used 1 s")
    a = ap.parse_args()
    mne.set_log_level("ERROR")
    folder = str(DREAMS_DIR)
    tag = f"lw{a.window_length:g}" + ("" if list(a.band) == [0.3, 30] else f"_band{a.band[0]:g}-{a.band[1]:g}")
    rng = np.random.default_rng(11)
    rows, W_all, e1, e1_all, e2, n2min, stage_rows = [], [], {}, {}, {}, {}, []
    for k in range(1, 11):
        det, W, stages, mins = run_excerpt(folder, k, a.window_length, [2.0], a.band)
        a1 = load_annot(f"{folder}/Visual_scoring1_excerpt{k}.txt"); s1 = stage_of(a1, stages)
        e1[k], e1_all[k], n2min[k] = a1[s1 == "2"], (a1, s1), mins
        if k <= 5:
            a2 = load_annot(f"{folder}/Visual_scoring2_excerpt{k}.txt"); e2[k] = a2[stage_of(a2, stages) == "2"]
        kc_cand = overlaps_any(det, e1[k])
        for j, (o, e) in enumerate(det):
            rows.append(dict(excerpt=k, start=o, end=e, kc_cand=int(kc_cand[j]), p2p=np.ptp(W[j]), dur=e - o))
        W_all.append(W)
        # outside N2: localizer on all sleep stages, recall of Expert-1 KCs per stage
        det_all, W_s, _, _ = run_excerpt(folder, k, a.window_length, [0.0, 1.0, 2.0, 3.0, 4.0], a.band)
        st_det = stage_of(det_all, stages) if len(det_all) else np.array([])
        for code in ["3", "2", "1", "0", "4"]:
            ref = a1[s1 == code]; d = det_all[st_det == code] if len(det_all) else det_all
            stage_rows.append(dict(excerpt=k, stage=STAGE_NAME[code], minutes=stages.count(code) * 0.5,
                                   expert1_kc=len(ref), localized=int(match(ref, d).sum()), candidates=len(d),
                                   _W=W_s[st_det == code] if len(d) else np.zeros((0, 2 * FS))))
        print(f"excerpt {k}: {len(det)} N2 candidates, Expert-1 N2 KCs {len(e1[k])}", flush=True)
    df = pd.DataFrame(rows); X2 = row_zscore(np.vstack(W_all))
    # Dataset 1 model set
    d1 = load_candidates(); ms = d1[d1.in_model_set]; X1 = windows(ms); y1 = ms.y.to_numpy()
    res = []
    # external
    clf = SVC(**SVM_PARAMS).fit(X1, y1); dec_ext = clf.decision_function(X2)
    res.append(evaluate("external (trained on Dataset 1)", df, dec_ext, e1))
    # internal and pooled, leave-one-excerpt-out with 1:1 undersampling
    dec_int, dec_pool = np.zeros(len(df)), np.zeros(len(df))
    for k in range(1, 11):
        tr = df.index[df.excerpt != k]; pos = tr[df.kc_cand[tr] == 1]; neg = tr[df.kc_cand[tr] == 0]
        sel = np.r_[pos, rng.choice(neg, len(pos), replace=False)]; te = df.index[df.excerpt == k]
        dec_int[te] = SVC(**SVM_PARAMS).fit(X2[sel], df.kc_cand[sel]).decision_function(X2[te])
        dec_pool[te] = SVC(**SVM_PARAMS).fit(np.r_[X1, X2[sel]], np.r_[y1, df.kc_cand[sel]]).decision_function(X2[te])
    res.append(evaluate("internal (leave-one-excerpt-out, 1:1)", df, dec_int, e1))
    res.append(evaluate("pooled (Dataset 1 + DREAMS)", df, dec_pool, e1))
    # pooled model evaluated on Dataset 1 (leave-one-subject-out; all DREAMS balanced in training)
    pos = df.index[df.kc_cand == 1]; neg = rng.choice(df.index[df.kc_cand == 0], len(pos), replace=False)
    sel = np.r_[pos, neg]; p1 = np.zeros(len(ms), int)
    for s in ms.Subject.unique():
        trm = (ms.Subject != s).to_numpy()
        p1[~trm] = SVC(**SVM_PARAMS).fit(np.r_[X1[trm], X2[sel]], np.r_[y1[trm], df.kc_cand[sel]]).predict(X1[~trm])
    pooled_d1 = metrics(y1, p1)
    df.assign(dec_external=dec_ext, dec_internal=dec_int, dec_pooled=dec_pool).to_csv(
        os.path.join(a.out, f"dreams_candidates_{tag}.csv"), index=False)    # per-candidate predictions
    out = pd.DataFrame(res); out.to_csv(os.path.join(a.out, f"dreams_metrics_{tag}.csv"), index=False)
    # candidate distributions D1 vs D2
    d1w = d1[["Subject", "y", "duration"]].copy(); d1w["p2p"] = np.ptp(d1[[f"sample{i + 1}" for i in range(400)]].to_numpy(float), axis=1)
    dist = pd.DataFrame([dict(dataset="Dataset 1", cls=c, n=len(g), p2p_median=g.p2p.median(), dur_median=g.duration.median())
                         for c, g in d1w.groupby("y")] +
                        [dict(dataset="DREAMS", cls=c, n=len(g), p2p_median=g.p2p.median(), dur_median=g.dur.median())
                         for c, g in df.groupby("kc_cand")])
    dist["candidates_per_n2_min"] = [len(d1) / sum(n2_minutes(s) for s in d1.Subject.unique())] * 2 + [len(df) / sum(n2min.values())] * 2
    dist.to_csv(os.path.join(a.out, f"candidate_distributions_{tag}.csv"), index=False)
    # expert agreement per excerpt (event level, N2): F1 of one-to-one matching
    agr = [dict(excerpt=k, expert1=len(e1[k]), expert2=len(e2[k]), matched=int(match(e1[k], e2[k]).sum()),
                f1=200 * match(e1[k], e2[k]).sum() / (len(e1[k]) + len(e2[k])) if len(e1[k]) + len(e2[k]) else np.nan)
           for k in range(1, 6)]
    pd.DataFrame(agr).to_csv(os.path.join(a.out, "expert_agreement_dreams.csv"), index=False)
    # outside N2 (external model applied to all-stage candidates)
    st = pd.DataFrame(stage_rows)
    st["external_kc_detections"] = [int((clf.decision_function(row_zscore(w)) > 0).sum()) if len(w) else 0 for w in st._W]
    st = st.drop(columns="_W").groupby("stage")[["minutes", "expert1_kc", "localized", "candidates", "external_kc_detections"]].sum()
    st["localizer_recall"] = 100 * st.localized / st.expert1_kc
    st["detections_per_min"] = st.external_kc_detections / st.minutes
    st.to_csv(os.path.join(a.out, f"outside_n2_{tag}.csv"))
    # corrected external waveforms (uV): TP / FP / FN / TN at candidate level
    p = (dec_ext > 0).astype(int); y = df.kc_cand.to_numpy(); Wr = np.vstack(W_all); wv = {}
    for nm, m in [("TP", (y == 1) & (p == 1)), ("FP", (y == 0) & (p == 1)), ("FN", (y == 1) & (p == 0)), ("TN", (y == 0) & (p == 0))]:
        wv[f"{nm}_mean"] = Wr[m].mean(0); wv[f"{nm}_ci"] = 1.96 * Wr[m].std(0, ddof=1) / np.sqrt(m.sum()); wv[f"{nm}_n"] = m.sum()
    np.savez_compressed(os.path.join(a.out, f"external_waveforms_{tag}.npz"), **wv)
    pd.set_option("display.width", 250)
    print(out.round(1).to_string()); print("pooled model on Dataset 1:", {k: round(v, 1) for k, v in pooled_d1.items()})
    print(dist.round(2).to_string()); print(pd.DataFrame(agr).round(1).to_string()); print(st.round(2).to_string())


if __name__ == "__main__":
    main()
