# -*- coding: utf-8 -*-
"""E4 近五年 SOTA 深度基线块（6 模型，官方代码 + 官方超参）：
- 近五年池：FBCNet (JNE 2021), EEG Conformer (TNSRE 2023), ATCNet (TII 2023), CTNet (Sci Rep 2024)
- 近两年池：TCFormer (Sci Rep 2025), EEG-Deformer (IEEE JBHI 2025)

公平性口径：五个深度基线（除 FBCNet 固有滤波组输入外）均接收与 B 主干完全一致的
make_broad 输入（0.1–40 Hz、基线校正、T=1000）；FBCNet 按其原始设计吃 4–40Hz 的
9 个 4Hz 子带并配 NLLLoss（其输出为 LogSoftmax）。折分与 e4a/e4b 一致：5 折 × 3 seeds。

用法：
  python scripts/e4/e4c_sota_baselines.py --datasets xw,bcic4 --models all
  python scripts/e4/e4c_sota_baselines.py --datasets wang --models ATCNet,CTNet
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.e2.e2a_spatial import group_kfold_indices
from scripts.e4.e4a_broadband_veto import LOADERS, make_broad, bandpass_np

SEEDS = [42, 7, 2026]
OUT = "experiments/e4_sota"

FB9 = [(4 + 4 * i, 8 + 4 * i) for i in range(9)]   # 4-8, 8-12, ..., 36-40 Hz

MODEL_SPECS = {
    "FBCNet": dict(lr=1e-3, wd=0.0, betas=(0.9, 0.999), batch=32, loss="nll"),
    "Conformer": dict(lr=2e-4, wd=0.0, betas=(0.5, 0.999), batch=72, loss="ce"),
    "ATCNet": dict(lr=9e-4, wd=1e-3, betas=(0.5, 0.999), batch=48, loss="ce"),
    "CTNet": dict(lr=1e-3, wd=1e-3, betas=(0.5, 0.999), batch=72, loss="ce"),
    "TCFormer": dict(lr=9e-4, wd=1e-3, betas=(0.5, 0.999), batch=48, loss="ce"),
    "Deformer": dict(lr=1e-3, wd=0.0, betas=(0.9, 0.999), batch=32, loss="ce"),
}


def build_model(name, n_ch, n_classes):
    from models.sota_tc import ATCNet, TCFormer, EEGConformer, CTNet, EEGDeformer
    from models.sota_tc.fbcnet_official import FBCNet
    kw = dict(n_channels=n_ch, n_classes=n_classes)
    if name == "FBCNet":
        return FBCNet(nChan=n_ch, nTime=1000, nClass=n_classes, nBands=9, m=32)
    if name == "ATCNet":
        return ATCNet(**kw, F1=16, kernel_length_conv=64, pool_length=8, D=2,
                      dropout_conv=0.3, d_model=32, key_dim=8, n_head=2,
                      dropout_attn=0.5, tcn_depth=2, kernel_length_tcn=4,
                      dropout_tcn=0.3, n_windows=5)
    if name == "Conformer":
        return EEGConformer(**kw, embedding_size=40, depth=6, input_size_cls=2440)
    if name == "CTNet":
        return CTNet(**kw, heads=4, depth=6, eeg1_f1=20, eeg1_D=2, emb_size=40,
                     eeg1_kernel_size=64, eeg1_pooling_size1=8,
                     eeg1_pooling_size2=8, eeg1_dropout_rate=0.5, flatten_eeg1=600)
    if name == "TCFormer":
        return TCFormer(**kw, F1=32, temp_kernel_lengths=[20, 32, 64], d_group=16,
                        D=2, pool_length_1=8, pool_length_2=7, dropout_conv=0.4,
                        use_group_attn=True, q_heads=4, kv_heads=2, trans_depth=5,
                        trans_dropout=0.4, tcn_depth=2, kernel_length_tcn=4,
                        dropout_tcn=0.3)
    if name == "Deformer":
        return EEGDeformer(n_channels=n_ch, n_classes=n_classes)
    raise ValueError(name)


def to_tensor_input(name, X_broad):
    """Xs 形状适配：常规模型 (n, ch, T)；FBCNet (n, 1, ch, T, 9)。"""
    if name == "FBCNet":
        return X_broad  # 已在预处理阶段做成 5D
    return X_broad.astype(np.float32)


def _train_one_fold(name, X_in, y, tr, te, seed, fi, n_classes, epochs):
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    spec = MODEL_SPECS[name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lossf = nn.NLLLoss() if spec["loss"] == "nll" else nn.CrossEntropyLoss()
    torch.manual_seed(seed + fi)
    np.random.seed(seed + fi)
    model = build_model(name, X_in.shape[2] if name != "FBCNet" else X_in.shape[2], n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=spec["lr"],
                           betas=spec["betas"], weight_decay=spec["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    batch = max(8, spec["batch"])
    for _ in range(epochs):
        model.train()
        tds = TensorDataset(torch.from_numpy(X_in[tr]),
                            torch.from_numpy(y[tr]).long())
        loader = DataLoader(tds, batch_size=batch, shuffle=True, num_workers=0)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(te), 128):
            xb = torch.from_numpy(X_in[te[s:s + 128]]).to(device)
            preds.append(model(xb).argmax(1).cpu().numpy())
    acc = float((np.concatenate(preds) == y[te]).mean())
    del model, opt, sched
    return acc


def fit_subject(dataset, sid, X, y, sr, name, epochs=100):
    import time
    spec = MODEL_SPECS[name]
    T = (int(X.shape[-1]) // 4) * 4
    if name == "FBCNet":
        Xf = np.stack([bandpass_np(X[:, :, :T].astype(np.float64), lo, hi, sr)
                       for (lo, hi) in FB9], axis=-1)
        X_in = np.ascontiguousarray(Xf[:, None, :, :, :], dtype=np.float32)
    else:
        Xb, _ = make_broad(X, sr)
        X_in = np.ascontiguousarray(Xb, dtype=np.float32)
    n_classes = int(y.max()) + 1
    tidx = np.arange(len(y))
    rows = []
    for seed in SEEDS:
        for fi, (tr, te) in enumerate(group_kfold_indices(tidx, 5, seed + sid)):
            acc = None
            for attempt in range(6):
                try:
                    torch.cuda.empty_cache()
                    acc = _train_one_fold(name, X_in, y, tr, te, seed, fi, n_classes, epochs)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"  OOM retry {attempt+1} {dataset} {name} s{sid} f{fi}", flush=True)
                    time.sleep(60 * (attempt + 1))
            if acc is None:
                raise RuntimeError(f"persistent OOM on {dataset} {name} s{sid}")
            rows.append((sid, seed, fi, acc))
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="xw")
    ap.add_argument("--models", default="all")
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()
    models = list(MODEL_SPECS.keys()) if args.models == "all" else args.models.split(",")
    datasets = args.datasets.split(",")
    for ds in datasets:
        dspec = LOADERS[ds]
        subjects = dspec["subjects"] if args.subjects is None else [int(s) for s in args.subjects.split(",")]
        out_dir = os.path.join(OUT, ds)
        os.makedirs(out_dir, exist_ok=True)
        for name in models:
            out_csv = os.path.join(out_dir, f"{name}_fold_results.csv")
            done_subj = set()
            if os.path.exists(out_csv):
                prev = pd.read_csv(out_csv)
                ok_sids = set(prev.groupby("subject")["seed"].nunique().loc[lambda x: x >= len(SEEDS)].index)
            else:
                prev = None
            t0 = time.time()
            all_rows = []
            for sid in subjects:
                if sid in done_subj:
                    continue
                try:
                    X, y = dspec["loader"](sid)
                except Exception as e:
                    print(f"[{ds}/{name}] sub-{sid:02d} LOAD FAIL: {e}", flush=True)
                    continue
                rs = fit_subject(ds, sid, X, y, dspec["sr"], name, args.epochs)
                df_new = pd.DataFrame(rs, columns=["subject", "seed", "fold", "acc"])
                if prev is not None and len(prev):
                    prev = pd.concat([prev, df_new], ignore_index=True)
                    prev = prev.drop_duplicates(["subject", "seed", "fold"], keep="last")
                    prev.to_csv(out_csv, index=False)
                else:
                    df_new.to_csv(out_csv, index=False)
                    prev = df_new
            full = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
            m = full.groupby("subject")["acc"].mean().mean() * 100 if len(full) else 0
            print(f"===== {ds}/{name} 完成: {m:.2f}% ({time.time()-t0:.0f}s) =====", flush=True)


if __name__ == "__main__":
    main()
