# -*- coding: utf-8 -*-
"""E4 补全基线块：CSP（4–40Hz）与 FBCSP（滤波组）在四个数据集上的被试内结果。

协议与 e4a std 臂完全对齐：同一 loader、同一 make_std 窗化（2s 窗/0.5s 步长、
逐窗逐通道 zscore）、同一 5 折 × 3 seeds 分组折分（seed + sid）。
- csp：4–40 Hz 单次 CSP（6 分量）+ LDA
- fbcsp：(4,8)/(8,13)/(13,30) 三个子带各 CSP（4 分量），log-var 拼接 + LDA

输出：experiments/e4_baselines/{dataset}/{csp,fbcsp}_fold_results.csv
用法：python scripts/e4/e4b_csp_fbcsp.py --dataset physio [--subjects 1]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.e2.e2a_spatial import group_kfold_indices
from scripts.e4.e4a_broadband_veto import LOADERS, make_std

SEEDS = [42, 7, 2026]
OUT = "experiments/e4_baselines"
FB_BANDS = [(4, 8), (8, 13), (13, 30)]


def bandpass_np(X, lo, hi, fs, order=4):
    from scipy.signal import butter, filtfilt
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, X, axis=-1)


def run_csp_fold(Xw, y_all, tr, te, bands):
    """bands: [(lo,hi),...]；单带 = CSP，多带 = FBCSP。窗级准确率。"""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from mne.decoding import CSP

    feats_tr, feats_te = [], []
    for lo, hi in bands:
        Xf = bandpass_np(Xw, lo, hi, 250.0)
        n_csp = 6 if len(bands) == 1 else 4
        csp = CSP(n_components=n_csp, reg="ledoit_wolf", log=True, norm_trace=False)
        Ztr = csp.fit_transform(Xf[tr], y_all[tr])
        Zte = csp.transform(Xf[te])
        feats_tr.append(Ztr)
        feats_te.append(Zte)
    Ztr = np.concatenate(feats_tr, axis=1)
    Zte = np.concatenate(feats_te, axis=1)
    lda = LinearDiscriminantAnalysis()
    lda.fit(Ztr, y_all[tr])
    return float(lda.score(Zte, y_all[te]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(LOADERS.keys()))
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    args = ap.parse_args()
    dspec = LOADERS[args.dataset]
    subjects = args.subjects or dspec["subjects"]
    out_dir = os.path.join(OUT, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    rows = {"csp": [], "fbcsp": []}
    t0 = time.time()
    for sid in subjects:
        try:
            X, y = dspec["loader"](sid)
        except Exception as e:
            print(f"[{args.dataset}] sub-{sid:02d} load fail: {e}", flush=True)
            continue
        Xw, tidx = make_std(X, dspec["sr"])     # 与 std 臂完全同预处理
        y_all = y[tidx]
        for method, bands in (("csp", [(4, 40)]),
                              ("fbcsp", FB_BANDS)):
            for seed in SEEDS:
                for fi, (tr, te) in enumerate(
                        group_kfold_indices(tidx, 5, seed + sid)):
                    acc = run_csp_fold(Xw, y_all, tr, te, bands)
                    rows[method].append((sid, seed, fi, acc))
        m = pd.DataFrame(rows["csp"]).groupby(0).mean()
        print(f"[{args.dataset}] sub-{sid:02d} done "
              f"(csp {m.loc[sid, 3]*100:.2f}%)  ({time.time()-t0:.0f}s)",
              flush=True)

    for method in rows:
        df = pd.DataFrame(rows[method],
                          columns=["subject", "seed", "fold", "acc"])
        path = os.path.join(out_dir, f"{method}_fold_results.csv")
        if os.path.exists(path):
            df = pd.concat([pd.read_csv(path), df], ignore_index=True)
        df.to_csv(path, index=False)
        print(f"===== {args.dataset}/{method} 完成："
              f"{df.groupby('subject')['acc'].mean().mean()*100:.2f}% =====")


if __name__ == "__main__":
    main()
