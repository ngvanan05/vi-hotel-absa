"""Tạo submission.csv đúng công thức bản nộp chính thức (v19, điểm công khai 0,9389) – chỉ mô hình của nhóm, tự fine-tune trên train.csv.

Công thức:
  P = 0,20 × TB(Qwen3-8B-Base QLoRA: 5 lần chạy × 5 fold)
    + 0,65 × TB(Qwen3.5-9B-Base QLoRA, chỉ phần văn bản: 4 seed × 5 fold)
    + 0,15 × TB(XLM-R-large + đầu label-attention: 2 seed × 5 fold)
  - OOF: mỗi fold lấy TB các lần chạy có fold đó (dùng để chọn ngưỡng).
  - Test: TB tất cả mô hình fold của nhóm.
  - Ngưỡng riêng từng nhãn: chọn trên toàn bộ OOF (absa_utils.tune_thresholds), rồi nhac = max(nhac, khen, che).

Chạy:
  python final_v19.py                       # xác suất test lấy từ outputs/ (lúc train)
  python final_v19.py --test_dir outputs_infer   # xác suất test do infer_all.py vừa suy luận lại từ trọng số
"""
import argparse, json, os
import numpy as np
import pandas as pd
from absa_utils import COLS, tune_thresholds, enforce_nhac, absa_f1

GROUPS = {
    "qwen3":  (0.20, ["qwen3_8b_v2", "qwen3_8b_v2s2", "qwen3_8b_v2s3", "qwen3_8b_v3", "qwen3_8b_v3s2"]),
    "qwen35": (0.65, ["qwen35_9b_v2", "qwen35_9b_v2s2", "qwen35_9b_v2s3", "qwen35_9b_v2s4"]),
    "xlmr_la": (0.15, ["xlmr_la", "xlmr_la_s2"]),
}


def group(tags, oof_dir, test_dir, fold, n):
    o, T = np.zeros((n, len(COLS))), []
    for k in range(5):
        fs = [np.load(f"{oof_dir}/oof_{t}_f{k}.npy") for t in tags if os.path.exists(f"{oof_dir}/oof_{t}_f{k}.npy")]
        assert fs, f"thiếu OOF fold {k} của {tags}"
        o[fold == k] = np.mean(fs, 0)
        for t in tags:
            p = f"{test_dir}/test_{t}_f{k}.npy"
            assert os.path.exists(p), f"thiếu {p}"
            T.append(np.load(p))
    return o, np.mean(T, 0), len(T)


def nested(P, Y, fold):
    pred = np.zeros_like(Y)
    for k in range(5):
        th = tune_thresholds(P[fold != k], Y[fold != k])
        pred[fold == k] = P[fold == k] >= th
    return absa_f1(Y, enforce_nhac(pd.DataFrame(pred, columns=COLS))[COLS].values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--oof_dir", default="outputs")
    ap.add_argument("--test_dir", default="outputs")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--no_nested", action="store_true", help="bỏ tính OOF lồng (nhanh hơn)")
    a = ap.parse_args()
    tr = pd.read_csv(f"{a.data_dir}/train.csv")
    te = pd.read_csv(f"{a.data_dir}/test_blind.csv", usecols=["id"])
    fold = pd.read_csv(f"{a.data_dir}/folds.csv")["fold"].values
    Y = tr[COLS].values
    Po, Pt = 0, 0
    for name, (w, tags) in GROUPS.items():
        o, t, n = group(tags, a.oof_dir, a.test_dir, fold, len(tr))
        print(f"{name:8s} trọng số {w:.2f} | {n} mô hình fold cho test")
        Po, Pt = Po + w * o, Pt + w * t
    if not a.no_nested:
        print(f"ABSA-F1 OOF (ngưỡng lồng): {nested(Po, Y, fold):.4f}")
    th = tune_thresholds(Po, Y)
    sub = enforce_nhac(pd.DataFrame((Pt >= th).astype(int), columns=COLS))[COLS]
    sub.insert(0, "id", te["id"].values)
    sub.to_csv(a.out, index=False)
    json.dump(dict(zip(COLS, map(float, th))), open(os.path.splitext(a.out)[0] + "_thresholds.json", "w"), indent=1)
    print(f"Đã ghi {a.out} ({len(sub)} dòng)")


if __name__ == "__main__":
    main()
