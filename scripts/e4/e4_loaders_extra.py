"""E4 多数据集扩展加载器：SHU（健康多 session）与 PhysioNetMI（健康大 N）。

- SHU：25 健康人 × 5 sessions，32 ch @ 250 Hz，4 s MI 段（EDF 拼接 +
  events.tsv 定界）。主口径 ses-01（与 XW/HS 单会话可比）；labels 0=left,
  1=right。数据修复与接入细节见 01_数据资料/数据集接入与核实/SHU接入记录.md。
- PhysioNetMI（eegmmidb 1.0.0）：109 健康人，64 ch @ 160 Hz。取想象任务
  run R04/R08/R12（左拳 vs 右拳 MI，每 run ~15 trial/类），epoch 0–4 s，
  重采样 160→250 Hz（resample_poly 25/16）。labels 0=left, 1=right。
  已知注释异常被试（S088/S089/S092/S100/S104，MOABB 同款排除名单）在
  读取失败时跳过并打印。

两个加载器输出均为 (X (n,ch,T) float64 uV, y (n,) int)，与 e2e_slowpot
口径一致；e4a 的 std/broad/make_twoband 管线在其上直接复用。
"""
import os

import numpy as np

SHU_DIR = "src/datasets/SHU"
PHYSIO_DIR = os.path.join("src/datasets/PhysioNetMI", "files")
PHYSIO_BAD_SUBJECTS = {88, 89, 92, 100, 104}  # MOABB 已知注释异常名单
PHYSIO_MI_RUNS = [4, 8, 12]                   # 想象左/右拳任务 runs


def load_shu_trials(sid, sessions=(1,)):
    """SHU：EDF + events.tsv → (n_trials, 32, 1000)，labels 0=left/1=right。"""
    import mne
    import pandas as pd

    mne.set_log_level("ERROR")
    sub = f"sub-{sid:03d}"
    data_list, label_list = [], []
    for ses in sessions:
        edf_path = os.path.join(
            SHU_DIR, "edf_raw", "edf",
            f"{sub}_ses-{int(ses):02d}_task_motorimagery_eeg.edf")
        ev_path = os.path.join(
            SHU_DIR, "events_raw", "events",
            f"{sub}_ses-{int(ses):02d}_task_motorimagery_events.tsv")
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        sig = raw.get_data()
        ev_names = ["onset", "duration", "trial_type",
                    "response_time", "sample", "value"]
        events = pd.read_csv(ev_path, sep="\t")
        if "sample" not in events.columns:
            events = pd.read_csv(ev_path, sep="\t",
                                 header=None, names=ev_names)
        for _, row in events.iterrows():
            start = int(row["sample"])
            seg = sig[:, start:start + 1000]
            if seg.shape[1] < 1000:
                continue
            data_list.append(seg * 1e6)          # V -> uV
            label_list.append(
                0 if str(row["trial_type"]).strip() == "left" else 1)
    X = np.asarray(data_list, dtype=np.float64)
    y = np.asarray(label_list, dtype=int)
    return X, y


def load_physio_trials(sid):
    """PhysioNetMI：R04/R08/R12 想象左/右拳 → (n_trials, 64, 1000)@250Hz。"""
    import mne
    from scipy.signal import resample_poly

    if sid in PHYSIO_BAD_SUBJECTS:
        raise ValueError(f"S{sid:03d} 在已知注释异常名单中，跳过")
    mne.set_log_level("ERROR")
    sub_dir = os.path.join(PHYSIO_DIR, f"S{sid:03d}")
    data_list, label_list = [], []
    for run in PHYSIO_MI_RUNS:
        edf = os.path.join(sub_dir, f"S{sid:03d}R{run:02d}.edf")
        if not os.path.exists(edf):
            continue
        raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
        events, ev_id = mne.events_from_annotations(raw, verbose=False)
        # T1=left fist MI, T2=right fist MI
        t1 = events[events[:, 2] == ev_id["T1"]][:, 0]
        t2 = events[events[:, 2] == ev_id["T2"]][:, 0]
        sig = raw.get_data()                     # (64, n_times) V
        n_samples = int(4.0 * 160)               # 4 s @160 Hz = 640
        for onsets, lab in ((t1, 0), (t2, 1)):
            for st in onsets:
                seg = sig[:, st:st + n_samples]
                if seg.shape[1] < n_samples:
                    continue
                data_list.append(seg * 1e6)      # V -> uV
                label_list.append(lab)
    if not data_list:
        raise ValueError(f"S{sid:03d} 无可用 MI trial")
    X = np.asarray(data_list, dtype=np.float64)
    X = resample_poly(X, 25, 16, axis=-1)        # 160 -> 250 Hz, 640->1000
    y = np.asarray(label_list, dtype=int)
    return np.ascontiguousarray(X), y


def load_bcic4_trials(sid):
    """BCIC-IV 2a 四分类（T+E 拼接，0–40 Hz，3 s epoch，labels 0..3 = L/R/F/B）。
    与 e2e_slowpot.load_bcic_trials 同口径，仅不做二分类筛选。"""
    import mne
    import scipy.io as sio

    data_dir = "src/datasets/BCICIV2a"
    all_data, all_labels = [], []
    for is_train in ("T", "E"):
        gdf = os.path.join(data_dir, f"A{sid:02d}{is_train}.gdf")
        matf = os.path.join(data_dir, f"A{sid:02d}{is_train}.mat")
        raw = mne.io.read_raw_gdf(gdf, preload=True, verbose=False)
        events, _ = mne.events_from_annotations(raw)
        raw.load_data()
        raw.filter(0., 40., fir_design="firwin", verbose=False)
        raw.info["bads"] += ["EOG-left", "EOG-central", "EOG-right"]
        picks = mne.pick_types(raw.info, meg=False, eeg=True, eog=False,
                               stim=False, exclude="bads")
        if is_train == "T":
            event_id = ({"769": 7, "770": 8, "771": 9, "772": 10} if sid != 4
                        else {"769": 5, "770": 6, "771": 7, "772": 8})
        else:
            event_id = {"783": 7}
        epochs = mne.Epochs(raw, events, event_id, 0, 3, proj=True, picks=picks,
                            baseline=None, preload=True, verbose=False)
        all_data.append(epochs.get_data() * 1e6)
        all_labels.append(sio.loadmat(matf)["classlabel"].reshape(-1) - 1)
    data = np.concatenate(all_data, 0)
    labels = np.concatenate(all_labels)
    assert set(np.unique(labels)) == {0, 1, 2, 3}
    return np.ascontiguousarray(data), labels.astype(int)


def load_wang_trials(sid):
    """Wang2026（24 名亚急性-慢性卒中）pre 阶段（4 run 合并）：
    患手 MI（type=2，后 0–4 s）vs 其紧邻前静息（type=1，后 1–5 s），1:1 平衡 80 trial。
    labels: 0 = rest, 1 = affected-hand MI。64 ch @250 Hz，1000 点，uV。"""
    import scipy.io as sio

    base = os.path.join("src/datasets/Wang2026", f"sub-{sid:02d}", "pre")
    files = sorted(f for f in os.listdir(base) if f.endswith(".set"))
    segs, labels = [], []
    for fn in files:
        m = sio.loadmat(os.path.join(base, fn), uint16_codec="latin1",
                        squeeze_me=True, struct_as_record=False)
        nbchan, sr = int(m["nbchan"]), int(m["srate"])
        fdt_path = os.path.join(base, fn[:-4] + ".fdt")
        sig = np.fromfile(fdt_path, dtype="<f4").reshape(-1, nbchan).T  # (ch, T) uV，已按自相关 0.9988 核验
        ev = np.atleast_1d(m["event"])
        types = [int(getattr(e, "type")) for e in ev]
        lats = [int(round(float(getattr(e, "latency")))) for e in ev]
        for i, t in enumerate(types):
            if t != 2:
                continue
            prev1 = [lats[j] for j in range(i - 1, -1, -1) if types[j] == 1]
            if not prev1:
                continue
            r0 = prev1[0] + int(1 * sr)
            m0 = lats[i]
            rest = sig[:, r0:r0 + 1000]
            mi = sig[:, m0:m0 + 1000]
            if rest.shape[1] != 1000 or mi.shape[1] != 1000:
                continue
            segs.extend([rest, mi])
            labels.extend([0, 1])
    X = np.asarray(segs, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if X.shape[1] != 64 and X.shape[2] == 64:
        X = X.transpose(0, 2, 1)
    return np.ascontiguousarray(X), y


def load_hefmi_trials(sid):
    """HEFMI-ICH 脑出血卒中患者（NEMAR nm000347 v1.0.5 修正版 sub-18..37 → sid 1..20）。
    本地从 BDF 切 0–4s epoch，256→250Hz resample_poly(125,128)，
    labels 0=left_hand, 1=right_hand；20 人均左右严格平衡。"""
    f = os.path.join("src/datasets/HEFMI_ICH/epoched", f"patient_{sid:02d}.npz")
    d = np.load(f)
    return d["X"].astype(np.float64), d["y"].astype(int)
