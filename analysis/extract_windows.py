"""Step 0: cut the 2-s candidate windows from the Dataset 1 recordings.

Run this first; every other analysis reads its output.

* ``model_windows.npz``: the classifier input, C4 (0.16-35 Hz, uV), centred on the
  trough time of each candidate in ``labels/candidates.csv`` (identical to the
  windows used to train and evaluate the model in the paper).
* ``windows_all.npz``: C3, C4, F3 and F4 windows centred on the C4 minimum inside
  the candidate (``windows``), the same channels each centred on its own minimum
  (``windows_own``), and the RMS of C4 over the surrounding 30 s excluding
  +-1.5 s around the trough (``bg_rms``). Used by the representation variants.

Output: results/extract_windows/
"""
from __future__ import annotations

import numpy as np

from common import FS, SUBJECTS, load_candidates, out_dir, read_raw

CH = ["C3_1", "C4_1", "F3_1", "F4_1"]


def main() -> None:
    out = out_dir("extract_windows")
    df = load_candidates(with_windows=False)
    model = np.full((len(df), 2 * FS), np.nan)
    W = np.full((len(df), len(CH), 2 * FS), np.nan, np.float32)
    W_own = np.full_like(W, np.nan)
    bg = np.full(len(df), np.nan)
    for s in SUBJECTS:
        raw = read_raw(s, CH).filter(0.16, 35)
        X = raw.get_data() * 1e6
        c4 = X[CH.index("C4_1")]
        for i in np.where(df.Subject == s)[0]:
            # classifier window: centred on the published trough time
            t = int(round(df.trough_s.iat[i] * FS))
            model[i] = c4[t - FS:t + FS]
            # variant windows: centred on the C4 minimum inside the candidate
            o = int(df.onset.iat[i] * FS); e = int((df.onset.iat[i] + df.duration.iat[i]) * FS)
            t0 = o + int(np.argmin(c4[o:e + 1]))
            W[i] = X[:, t0 - FS:t0 + FS]
            for c in range(len(CH)):
                tc = o + int(np.argmin(X[c, o:e + 1]))
                W_own[i, c] = X[c, tc - FS:tc + FS]
            seg = np.r_[c4[max(t0 - 15 * FS, 0):t0 - int(1.5 * FS)], c4[t0 + int(1.5 * FS):t0 + 15 * FS]]
            bg[i] = np.sqrt(np.mean(seg ** 2))
        print(s, "done", flush=True)
    assert not np.isnan(model).any()
    np.savez_compressed(out / "model_windows.npz", windows=model, candidate_id=df.candidate_id.to_numpy(dtype="U12"))
    np.savez_compressed(out / "windows_all.npz", windows=W, windows_own=W_own, channels=np.array(CH), bg_rms=bg)
    r = np.array([np.corrcoef(model[i], W[i, 1])[0, 1] for i in range(len(df))])
    print(f"model vs variant C4 windows: {int((r < 0.999).sum())} of {len(df)} differ "
          "(trough placed differently inside the candidate)")


if __name__ == "__main__":
    main()
