"""Bản v22 = v21 + thêm seed Qwen3.5-9B v2 (s5–s8, hướng 1) và tùy chọn model Qwen3.5 FULL (hướng 2).

  P_v19' = 0,20 × Qwen3-8B + 0,65 × Qwen3.5 (mọi seed có đủ 5 fold) + 0,15 × XLM-R LA      (như final_v19, thêm seed)
  P      = 0,5 × P_v19' + 0,5 × bản 21                                                    (như final_v21)
  - OOF: mỗi fold = TB các seed Qwen3.5 có fold đó → chọn ngưỡng (absa_utils.tune_thresholds), CV lồng theo folds.csv.
  - Test Qwen3.5: TB các model fold; nếu --full: = (1 − w_full) × TB(model fold) + w_full × TB(model FULL)
    (model FULL train 100% train.csv, không có OOF; ngưỡng vẫn lấy từ OOF — giống cách bản 21 trộn fold + _full).

  python final_v22.py --out sub_v22.csv                          # chỉ thêm seed
  python final_v22.py --full --out sub_v22full.csv               # thêm seed + model FULL
  Mặc định đọc outputs/ (đặt thêm oof_/test_ của seed mới và test_<tag>_full.npy vào đây).
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from absa_utils import COLS, tune_thresholds, enforce_nhac
from final_v19 import GROUPS, group, nested

NEW_SEEDS = ["qwen35_9b_v2s5", "qwen35_9b_v2s6", "qwen35_9b_v2s7", "qwen35_9b_v2s8"]
FULL_TAGS = ["qwen35_9b_full", "qwen35_9b_fulls2", "qwen35_9b_fulls3", "qwen35_9b_fulls4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--oof_dir", default="outputs")
    ap.add_argument("--test_dir", default="outputs")
    ap.add_argument("--b21_oof", default="b21/oof.npy")
    ap.add_argument("--b21_test", default="b21/test_probs.npy")
    ap.add_argument("--w_b21", type=float, default=0.5)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--w_full", type=float, default=0.5)
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()
    tr = pd.read_csv(f"{a.data_dir}/train.csv")
    te = pd.read_csv(f"{a.data_dir}/test_blind.csv", usecols=["id"])
    fold = pd.read_csv(f"{a.data_dir}/folds.csv")["fold"].values
    Y = tr[COLS].values
    groups = {k: (w, list(t)) for k, (w, t) in GROUPS.items()}
    seeds = [t for t in NEW_SEEDS if all(os.path.exists(f"{a.oof_dir}/oof_{t}_f{k}.npy") for k in range(5))]
    groups["qwen35"][1].extend(seeds)
    print("seed Qwen3.5:", groups["qwen35"][1])
    Po, Pt = 0, 0
    for name, (w, tags) in groups.items():
        o, t, n = group(tags, a.oof_dir, a.test_dir, fold, len(tr))
        if name == "qwen35" and a.full:
            fulls = [f"{a.test_dir}/test_{x}_full.npy" for x in FULL_TAGS if os.path.exists(f"{a.test_dir}/test_{x}_full.npy")]
            assert fulls, "không có test_*_full.npy"
            print(f"model FULL: {len(fulls)} ({', '.join(os.path.basename(f) for f in fulls)}), w_full {a.w_full}")
            t = (1 - a.w_full) * t + a.w_full * np.mean([np.load(f) for f in fulls], 0)
        print(f"{name:8s} trọng số {w:.2f} | {n} model fold cho test")
        Po, Pt = Po + w * o, Pt + w * t
    Bo, Bt = np.load(a.b21_oof), np.load(a.b21_test)
    Po = (1 - a.w_b21) * Po + a.w_b21 * Bo
    Pt = (1 - a.w_b21) * Pt + a.w_b21 * Bt
    print(f"ABSA-F1 OOF (ngưỡng lồng theo data/folds.csv): {nested(Po, Y, fold):.4f}")
    th = tune_thresholds(Po, Y)
    sub = enforce_nhac(pd.DataFrame((Pt >= th).astype(int), columns=COLS))[COLS]
    sub.insert(0, "id", te["id"].values)
    sub.to_csv(a.out, index=False)
    json.dump(dict(zip(COLS, map(float, th))), open(os.path.splitext(a.out)[0] + "_thresholds.json", "w"), indent=1)
    print(f"Đã ghi {a.out} ({len(sub)} dòng)")


if __name__ == "__main__":
    main()
