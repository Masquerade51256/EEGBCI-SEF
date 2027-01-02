# -*- coding: utf-8 -*-
"""E4 经典 trial 级 CSP / FBCSP 基线（替代重叠窗版本作为论文主对照）：
- 在完整 4 s trial（250 Hz × 1000 点，或各数据集原生 epoch 取前 1000 点）上滤波，
  不做逐窗 zscore；分组 5 折 × 3 seeds（group_kfold_indices 按 trial 分组，无重叠泄漏）。
- csp：8–30 Hz（mu+beta）CSP(6) + LDA
- fbcsp：(4,8)/(8,13)/(13,30) 三带各 CSP(4)，log-var 拼接 + LDA

输出：experiments/e4_csp_trial/{dataset}/{csp,fbcsp}_fold_results.csv
用法：python scripts/e4/e4b2_csp_trial.py --datasets xw,hs,wang,hefmi,bcic4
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
from scripts.e4.e4a_broadband_veto import LOADERS, bandpass_np, to_250hz
from scripts.e4.e4b_csp_fbcsp import run_csp_fold

SEEDS = [42, 7, 2026]
OUT = "experiments/e4_csp_trial"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--subjects", default=None)
    args = ap.parse_args()
    for ds in args.datasets.split(","):
        dspec = LOADERS[ds]
        subjects = dspec["subjects"] if args.subjects is None else [int(s) for s in args.subjects.split(",")]
        out_dir = os.path.join(OUT, ds)
        os.makedirs(out_dir, exist_ok=True)
        if os.path.exists(os.path.join(out_dir, "fbcsp_fold_results.csv")):
            print(f"[{ds}] skip (already done)", flush=True)
            continue
        rows = {"csp": [], "fbcsp": []}
        t0 = time.time()
        for sid in subjects:
            X, y = dspec["loader"](sid)
            X = to_250hz(X, dspec["sr"]) if dspec["sr"] in (250, 500) else X
            # 统一到 250Hz 1000 点（XW 经 to_250hz 已为 1000，BCIC4 751 点保持原长）
            Xb = bandpass_np(X, 8.0, 30.0, 250.0) if dspec["sr"] != 160 else X
            y_all = y.astype(int)
            tidx = np.arange(len(y_all))
            for seed in SEEDS:
                for fi, (tr, te) in enumerate(group_kfold_indices(tidx, 5, seed + sid)):
                    # 单带 8–30 Hz 直接传已滤波信号
                    from mne.decoding import CSP
                    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
                    csp = CSP(n_components=6, reg="ledoit_wolf", log=True, norm_trace=False)
                    lda = LinearDiscriminantAnalysis()
                    Ztr = csp.fit_transform(Xb[tr], y_all[tr])
                    Zte = csp.transform(Xb[te])
                    lda.fit(Ztr, y_all[tr])
                    rows["csp"].append((sid, seed, fi, float(lda.score(Zte, y_all[te]))))
                    rows["fbcsp"].append((sid, seed, fi, run_csp_fold(X, y_all, tr, te, [(4, 8), (8, 13), (13, 30)])))
            df = pd.DataFrame(rows["csp"]).groupby(0).apply(lambda g: g[3].mean())
            print(f"[{ds}] sub-{sid:02d} done (trial-csp {df.loc[sid]*100:.2f}%) ({time.time()-t0:.0f}s)", flush=True)
        for method in rows:
            df = pd.DataFrame(rows[method], columns=["subject", "seed", "fold", "acc"])
            path = os.path.join(out_dir, f"{method}_fold_results.csv")
            df.to_csv(path, index=False)
            print(f"===== {ds}/trial-{method} 完成: {df.groupby('subject')['acc'].mean().mean()*100:.2f}% =====", flush=True)


if __name__ == "__main__":
    main()
