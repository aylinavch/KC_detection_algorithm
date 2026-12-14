"""Paired permutation tests of each variant against the main
waveform model (waveform_C4), on the 480-event model set and on all candidates.
Reads the per-candidate predictions written by variants.py."""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from common import load_candidates, metrics, out_dir

N_PERM, SEED = 10000, 20261210


def paired_perm(y, a, b, stat, rng):
    obs = metrics(y, a)[stat] - metrics(y, b)[stat]
    cnt = 0
    for _ in range(N_PERM):
        sw = rng.random(len(y)) < 0.5
        cnt += abs(metrics(y, np.where(sw, b, a))[stat] - metrics(y, np.where(sw, a, b))[stat]) >= abs(obs) - 1e-12
    return obs, (cnt + 1) / (N_PERM + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(out_dir("variants")))
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    df = load_candidates()
    ref = pd.read_csv(os.path.join(a.out, "pred_waveform_C4.csv")).iloc[:, 0].to_numpy()
    ms = df.in_model_set.to_numpy(); y = df.y.to_numpy()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.out, "pred_*.csv"))):
        name = os.path.basename(path)[5:-4]
        if name == "waveform_C4":
            continue
        p = pd.read_csv(path).iloc[:, 0].to_numpy()
        for setname, m in [("480 model set", ms), ("all candidates", np.ones(len(df), bool))]:
            d, pv = paired_perm(y[m], p[m], ref[m], "f1", rng)
            rows.append(dict(variant=name, set=setname, f1_diff_vs_waveform_C4=d, p=pv))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "paired_tests.csv"), index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
