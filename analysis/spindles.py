"""Spindle co-occurrence and sigma activity after the events.

This replaces the simpler spindle measures of event_characterization.py:

  * YASA's relative-power criterion (sigma power / 1-30 Hz power >= 0.2) is disabled:
    a spindle riding on a large slow wave has low relative sigma power and was rejected,
    which made co-occurrence fall below the chance level. Detection uses only the
    correlation and RMS criteria, on F4 and C4, within N2.
  * Chance level: the same window (-0.5 to 2 s around the trough) placed at random N2
    times of the same subject (1000 per subject).
  * Per-event sigma activity: mean amplitude of the 11-16 Hz envelope (zero-phase FIR,
    Hilbert) from 0.5 to 2.0 s after the trough, divided by the median envelope over all
    N2 of the same subject and log-transformed. No single-trial baseline is involved.
Statistics: linear mixed model (log ratio ~ outcome, random intercept per subject) and
logistic GEE for co-occurrence (exchangeable within subject), FP as reference.
Outputs: results/spindles/spindles_events.csv, spindles_summary.csv, spindles_models.csv
"""
from __future__ import annotations

import argparse
import os
import warnings

import mne
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yasa
from scipy.signal import hilbert

from common import PAPER_ID, RESULTS, SUBJECTS, hypnogram, load_candidates, out_dir, read_raw

warnings.filterwarnings("ignore")
FS = 200
WIN = (-0.5, 2.0)          # spindle onset window around the trough (s)
SIG_WIN = (0.5, 2.0)       # sigma envelope window after the trough (s)
THRESH = {"rel_pow": None, "corr": 0.65, "rms": 1.5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(RESULTS / "event_characterization"))
    ap.add_argument("--out", default=str(out_dir("spindles")))
    a = ap.parse_args()
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(3)
    ev = pd.read_csv(os.path.join(a.events, "event_descriptors.csv"))
    d = load_candidates()
    rows, chance = [], []
    for s in SUBJECTS:
        raw = read_raw(s).pick(["F4_1", "C4_1"])
        raw.filter(0.16, 35)
        X = raw.get_data() * 1e6
        stages = hypnogram(s)
        rep = np.repeat(stages, 30 * FS)[:X.shape[1]]
        hyp = np.full(X.shape[1], -1.0); hyp[:len(rep)] = rep
        n2 = hyp == 2
        sig = mne.filter.filter_data(X, FS, 11, 16, verbose=False)
        env = np.abs(hilbert(sig, axis=1))
        env_med = np.median(env[:, n2], axis=1)
        onsets, dens = {}, {}
        for i, ch in enumerate(["F4", "C4"]):
            det = yasa.spindles_detect(X[i], sf=FS, hypno=hyp, include=(2,), thresh=THRESH, verbose=False)
            onsets[ch] = det.summary()["Start"].to_numpy() if det is not None else np.array([])
            dens[ch] = len(onsets[ch]) / (n2.sum() / FS / 60)
        # chance: random N2 times
        n2_idx = np.where(n2)[0]; n2_idx = n2_idx[(n2_idx > 3 * FS) & (n2_idx < X.shape[1] - 3 * FS)]
        rnd = rng.choice(n2_idx, 1000) / FS
        for ch in ["F4", "C4"]:
            hit = [np.any((onsets[ch] >= t + WIN[0]) & (onsets[ch] <= t + WIN[1])) for t in rnd]
            chance.append(dict(subject=PAPER_ID[s], channel=ch, density_per_min=dens[ch], chance=np.mean(hit)))
        sub = ev[ev.subject == PAPER_ID[s]]
        for _, r in sub.iterrows():
            c = d.loc[r["index"]]
            o, e = int(c.onset * FS), int((c.onset + c.duration) * FS)
            t0 = o + int(np.argmin(X[1, o:e + 1])); tsec = t0 / FS
            row = dict(index=r["index"], subject=r.subject, outcome=r.outcome, category=r.category)
            for i, ch in enumerate(["F4", "C4"]):
                row[f"spindle_{ch}"] = int(np.any((onsets[ch] >= tsec + WIN[0]) & (onsets[ch] <= tsec + WIN[1])))
                seg = env[i, t0 + int(SIG_WIN[0] * FS):t0 + int(SIG_WIN[1] * FS)]
                row[f"sigma_logratio_{ch}"] = float(np.log(seg.mean() / env_med[i]))
            rows.append(row)
        print(s, {k: round(v, 2) for k, v in dens.items()}, flush=True)
    res = pd.DataFrame(rows); ch = pd.DataFrame(chance)
    res.to_csv(os.path.join(a.out, "spindles_events.csv"), index=False)
    summ = res.groupby("outcome")[["spindle_F4", "spindle_C4", "sigma_logratio_F4", "sigma_logratio_C4"]].agg(["mean", "median"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    for c in ["F4", "C4"]:
        summ[f"chance_{c}"] = ch[ch.channel == c].chance.mean()
        summ[f"density_{c}_median"] = ch[ch.channel == c].density_per_min.median()
    summ.to_csv(os.path.join(a.out, "spindles_summary.csv"), index=False)
    ch.to_csv(os.path.join(a.out, "spindles_chance.csv"), index=False)
    stats = []
    for f in ["sigma_logratio_F4", "sigma_logratio_C4"]:
        m = smf.mixedlm(f"{f} ~ C(outcome, Treatment('FP'))", res, groups=res.subject).fit(reml=True, method="lbfgs")
        for o in ["TP", "TN", "FN"]:
            k = f"C(outcome, Treatment('FP'))[T.{o}]"
            stats.append(dict(feature=f, contrast=f"{o} - FP", estimate=m.params[k], p=m.pvalues[k]))
    for f in ["spindle_F4", "spindle_C4"]:
        m = smf.gee(f"{f} ~ C(outcome, Treatment('FP'))", "subject", res, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
        for o in ["TP", "TN", "FN"]:
            k = f"C(outcome, Treatment('FP'))[T.{o}]"
            stats.append(dict(feature=f, contrast=f"{o} - FP", estimate=m.params[k], p=m.pvalues[k]))
    st = pd.DataFrame(stats)
    from statsmodels.stats.multitest import multipletests
    st["p_fdr"] = multipletests(st.p, method="fdr_bh")[1]
    st.to_csv(os.path.join(a.out, "spindles_models.csv"), index=False)
    print(summ.round(3).to_string()); print(st.round(3).to_string())
    # chance vs events (pooled over outcomes)
    for c in ["F4", "C4"]:
        print(c, "events with spindle", round(res[f"spindle_{c}"].mean(), 3), "chance", round(ch[ch.channel == c].chance.mean(), 3))


if __name__ == "__main__":
    main()
