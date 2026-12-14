"""Waveform descriptors, topography and event-related physiology of the TP / FP /
TN / FN of the 480-event model set (LOSO outcomes from loso.py).

Per event (trough located on C4 inside the candidate, as in the model input):
  * C4 and F4 descriptors: negative and positive peak, peak-to-peak, min-to-max
    latency, descending/ascending slopes, negative half-wave duration, candidate
    duration, and prominence over the 30-s background (p2p / background RMS).
  * Topography: peak-to-peak on F3, F4, C3, C4, P3, P4; frontal/central and
    frontal/parietal ratios.
  * Time-frequency (Morlet, 2-30 Hz, -3..+3 s, dB vs -2.5..-1.5 s) on C4 and F4:
    sigma (11-16 Hz, 0.5-2.0 s), alpha (8-12 Hz, 1-3 s), high beta (20-30 Hz, -0.5..1.5 s).
  * EMG (EMG1-EMG2) RMS ratio 0..2 s vs -3..-1 s; spindle (YASA) starting within -0.5..2 s.
Statistics: linear mixed models (value ~ outcome, random intercept per subject),
FP as reference; cluster-based permutation tests on the C4 waveform; DTW barycenters.
Outputs: results/event_characterization/
"""
from __future__ import annotations

import argparse
import os

import mne
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yasa
from mne.stats import permutation_cluster_test
from statsmodels.stats.multitest import multipletests
from tslearn.barycenters import dtw_barycenter_averaging

from common import PAPER_ID, RESULTS, SUBJECTS, hypnogram, load_candidates, out_dir, read_raw

FS = 200
EEG = ["F3_1", "F4_1", "C3_1", "C4_1", "P3_1", "P4_1"]
FREQS = np.arange(2, 31, 1.0)
T = np.arange(-3 * FS, 3 * FS) / FS


def descriptors(x: np.ndarray, t0: int, onset_i: int, dur: float, bg_rms: float) -> dict:
    """Waveform parameters around the trough sample t0 of signal x (uV)."""
    trough = x[t0]
    post = x[t0:t0 + FS]                       # positive peak within 1 s after trough
    ip = int(np.argmax(post)); peak = post[ip]
    pre = x[t0 - FS // 2:t0 + 1]               # preceding maximum within 0.5 s
    jm = int(np.argmax(pre)); premax = pre[jm]
    # negative half-wave: zero crossings around the trough
    left = t0
    while left > t0 - FS and x[left] < 0:
        left -= 1
    right = t0
    while right < t0 + FS and x[right] < 0:
        right += 1
    return dict(neg_peak=trough, pos_peak=peak, p2p=peak - trough, min_to_max_s=ip / FS,
                desc_slope=(premax - trough) / max((len(pre) - 1 - jm) / FS, 1 / FS),
                asc_slope=(peak - trough) / max(ip / FS, 1 / FS),
                neg_halfwave_s=(right - left) / FS, duration_s=dur, prominence=(peak - trough) / bg_rms)


def band_db(tfr: np.ndarray, flo, fhi, tlo, thi) -> float:
    f = (FREQS >= flo) & (FREQS <= fhi)
    tt = (T >= tlo) & (T < thi)
    return float(tfr[f][:, tt].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", default=str(RESULTS / "loso"))
    ap.add_argument("--out", default=str(out_dir("event_characterization")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mne.set_log_level("ERROR")
    df = load_candidates()
    pred = pd.read_csv(os.path.join(a.loso, "loso_predictions.csv"))
    df["pred"], df["decision"] = pred.pred.values, pred.decision.values
    ev = df[df.in_model_set].copy()
    ev["outcome"] = np.select([(ev.y == 1) & (ev.pred == 1), (ev.y == 0) & (ev.pred == 1),
                               (ev.y == 0) & (ev.pred == 0)], ["TP", "FP", "TN"], "FN")
    rows, waves, tfr_store = [], {k: [] for k in ["TP", "FP", "TN", "FN"]}, {}
    for s in SUBJECTS:
        raw = read_raw(s)
        raw.pick(EEG + ["EMG1_1", "EMG2_1"])
        raw.filter(0.16, 35, picks=EEG)
        raw.filter(10, 90, picks=["EMG1_1", "EMG2_1"])
        X = raw.get_data() * 1e6
        emg = X[EEG.__len__()] - X[EEG.__len__() + 1]
        stages = hypnogram(s)
        rep = np.repeat(stages, 30 * FS)[:X.shape[1]]
        hyp = np.full(X.shape[1], -1.0); hyp[:len(rep)] = rep   # unscored tail = -1
        sp = {}
        for ch in ["F4_1", "C4_1"]:
            det = yasa.spindles_detect(X[EEG.index(ch)], sf=FS, hypno=hyp, include=(2,), verbose=False)
            sp[ch] = det.summary()["Start"].to_numpy() if det is not None else np.array([])
        sub = ev[ev.Subject == s]
        epochs, keep = [], []
        for idx, r in sub.iterrows():
            o = int(r.onset * FS); e = int((r.onset + r.duration) * FS)
            t0 = o + int(np.argmin(X[EEG.index("C4_1"), o:e + 1]))
            if t0 - 15 * FS < 0 or t0 + 15 * FS > X.shape[1]:
                continue
            seg = X[:, t0 - 3 * FS:t0 + 3 * FS]
            epochs.append(seg[[EEG.index("C4_1"), EEG.index("F4_1")]]); keep.append(idx)
            bg = np.r_[X[EEG.index("C4_1"), t0 - 15 * FS:t0 - int(1.5 * FS)], X[EEG.index("C4_1"), t0 + int(1.5 * FS):t0 + 15 * FS]]
            bgF = np.r_[X[EEG.index("F4_1"), t0 - 15 * FS:t0 - int(1.5 * FS)], X[EEG.index("F4_1"), t0 + int(1.5 * FS):t0 + 15 * FS]]
            d = {f"C4_{k}": v for k, v in descriptors(X[EEG.index("C4_1")], t0, o, r.duration, np.sqrt(np.mean(bg ** 2))).items()}
            d.update({f"F4_{k}": v for k, v in descriptors(X[EEG.index("F4_1")], t0, o, r.duration, np.sqrt(np.mean(bgF ** 2))).items()})
            p2p = {ch[:2]: np.ptp(X[EEG.index(ch), t0 - int(0.3 * FS):t0 + FS]) for ch in EEG}
            d.update({f"p2p_{k}": v for k, v in p2p.items()})
            d["ratio_F_C"] = (p2p["F3"] + p2p["F4"]) / (p2p["C3"] + p2p["C4"])
            d["ratio_F_P"] = (p2p["F3"] + p2p["F4"]) / (p2p["P3"] + p2p["P4"])
            e_evt = np.sqrt(np.mean(emg[t0:t0 + 2 * FS] ** 2)); e_base = np.sqrt(np.mean(emg[t0 - 3 * FS:t0 - FS] ** 2))
            d["emg_ratio"] = e_evt / e_base
            tsec = t0 / FS
            for ch in ["F4_1", "C4_1"]:
                d[f"spindle_{ch[:2]}"] = int(np.any((sp[ch] >= tsec - 0.5) & (sp[ch] <= tsec + 2.0)))
            rows.append(dict(index=idx, subject=PAPER_ID[s], outcome=r.outcome, category=r.category,
                             decision=r.decision, **d))
            waves[r.outcome].append(X[EEG.index("C4_1"), t0 - FS:t0 + FS])
        ep = np.array(epochs)                                     # n x 2 x samples
        power = mne.time_frequency.tfr_array_morlet(ep, sfreq=FS, freqs=FREQS, n_cycles=FREQS / 2, output="power")
        base = power[..., (T >= -2.5) & (T < -1.5)].mean(-1, keepdims=True)
        db = 10 * np.log10(power / base)                          # n x 2 x f x t
        for k, idx in enumerate(keep):
            row = next(rw for rw in rows if rw["index"] == idx)
            for c, ch in enumerate(["C4", "F4"]):
                row[f"{ch}_sigma_db"] = band_db(db[k, c], 11, 16, 0.5, 2.0)
                row[f"{ch}_alpha_db"] = band_db(db[k, c], 8, 12, 1.0, 3.0)
                row[f"{ch}_beta_db"] = band_db(db[k, c], 20, 30, -0.5, 1.5)
            tfr_store.setdefault(sub.loc[idx, "Subject"], []).append((ev.loc[idx, "outcome"], power[k].astype(np.float32)))
        print(s, len(keep), "events")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "event_descriptors.csv"), index=False)
    # group ERSP per outcome: average power over events first, then dB vs baseline
    # (averaging per-event dB values is biased by noisy single-trial baselines)
    maps = {}
    bmask = (T >= -2.5) & (T < -1.5)
    for o in ["TP", "FP", "TN", "FN"]:
        pw = np.mean([m for v in tfr_store.values() for (oo, m) in v if oo == o], axis=0)
        maps[o] = 10 * np.log10(pw / pw[..., bmask].mean(-1, keepdims=True))
        # robust variant: median power across events (a few high-power events dominate the mean)
        pm = np.median([m for v in tfr_store.values() for (oo, m) in v if oo == o], axis=0)
        maps[f"{o}_median"] = 10 * np.log10(pm / pm[..., bmask].mean(-1, keepdims=True))
    np.savez_compressed(os.path.join(a.out, "tfr_maps.npz"), freqs=FREQS, times=T, **maps)
    # mixed models, FP as reference
    feats = [c for c in res.columns if c not in ("index", "subject", "outcome", "category", "decision")]
    stats = []
    for f in feats:
        d = res[["subject", "outcome", f]].dropna()
        try:
            m = smf.mixedlm(f"{f} ~ C(outcome, Treatment('FP'))", d, groups=d.subject).fit(reml=True, method="lbfgs")
            for o in ["TP", "TN", "FN"]:
                key = f"C(outcome, Treatment('FP'))[T.{o}]"
                stats.append(dict(feature=f, contrast=f"{o} - FP", estimate=m.params[key], p=m.pvalues[key]))
        except Exception as exc:                                # pragma: no cover
            stats.append(dict(feature=f, contrast="error", estimate=np.nan, p=np.nan, note=str(exc)[:80]))
    st = pd.DataFrame(stats)
    ok = st.contrast != "error"                      # Benjamini-Hochberg over all features x contrasts
    st.loc[ok, "p_fdr"] = multipletests(st.loc[ok, "p"], method="fdr_bh")[1]
    st.to_csv(os.path.join(a.out, "mixed_models.csv"), index=False)
    res.groupby("outcome")[feats].median().T.to_csv(os.path.join(a.out, "medians_by_outcome.csv"))
    # cluster permutation tests on C4 waveform (-1..+1 s)
    cl = []
    for other in ["TN", "TP"]:
        Fobs, clusters, pvals, _ = permutation_cluster_test([np.array(waves["FP"]), np.array(waves[other])],
                                                            n_permutations=2000, seed=1, out_type="mask")
        for c, p in zip(clusters, pvals):
            sl = c[0] if isinstance(c, tuple) else slice(np.where(c)[0][0], np.where(c)[0][-1] + 1)
            cl.append(dict(comparison=f"FP vs {other}", t_start=sl.start / FS - 1, t_end=(sl.stop - 1) / FS - 1, p=p))
    pd.DataFrame(cl).to_csv(os.path.join(a.out, "cluster_tests.csv"), index=False)
    # DTW barycenters (100 Hz) and mean +- 95% CI waveforms
    out = {}
    for o, w in waves.items():
        w = np.array(w)
        out[f"{o}_mean"] = w.mean(0); out[f"{o}_ci"] = 1.96 * w.std(0, ddof=1) / np.sqrt(len(w))
        out[f"{o}_dba"] = dtw_barycenter_averaging(w[:, ::2, None], max_iter=20, init_barycenter=w[:, ::2, None].mean(0))[:, 0]
    np.savez_compressed(os.path.join(a.out, "waveforms.npz"), **out)
    print(res.groupby("outcome").size())


if __name__ == "__main__":
    main()
