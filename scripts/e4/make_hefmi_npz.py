# -*- coding: utf-8 -*-
"""本机预处理脚本：从 NEMAR nm000347 v1.0.5 下载的 BDF 生成 HEFMI_ICH epoched npz。
输入目录：NEMAR 下载的 sub-18..37 目录（包含 *_eeg.bdf 与 *_events.tsv）。
用法：python scripts/e4/make_hefmi_npz.py <输入根目录> <输出目录>"""
import os, sys, glob
import numpy as np
import pandas as pd
import mne
from scipy.signal import resample_poly

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
mne.set_log_level("ERROR")
for i, subnum in enumerate(range(18, 38), start=1):
    segs, labels = [], []
    for bdf in sorted(glob.glob(os.path.join(src, f"sub-{subnum:02d}", "**", "*_eeg.bdf"), recursive=True)):
        ev = pd.read_csv(bdf.replace("_eeg.bdf", "_events.tsv"), sep="	", encoding="utf-8-sig")
        raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
        data = raw.get_data() * 1e6
        for _, r in ev.iterrows():
            if r["trial_type"] not in ("left_hand", "right_hand"):
                continue
            st, n = int(r["sample"]), int(4 * raw.info["sfreq"])
            seg = data[:, st:st + n]
            if seg.shape[1] != n:
                continue
            segs.append(resample_poly(seg, 125, 128, axis=-1))
            labels.append(0 if r["trial_type"] == "left_hand" else 1)
    np.savez_compressed(os.path.join(out, f"patient_{i:02d}.npz"),
                        X=np.asarray(segs, dtype=np.float32),
                        y=np.asarray(labels, dtype=int))
