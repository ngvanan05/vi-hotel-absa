"""Bản nộp chính thức v21 (điểm công khai 0,9422) = 0,5 × v19 (phần Thức) + 0,5 × bản 21 (phần An).

  P = 0,5 × P_v19 + 0,5 × P_b21
  - P_v19: 0,20 × Qwen3-8B (25 adapter) + 0,65 × Qwen3.5-9B (20 adapter) + 0,15 × XLM-R label-attention (10 mô hình)
           -> lấy từ final_v19.GROUPS, OOF theo data/folds.csv, test = TB 55 mô hình fold (outputs/ hoặc outputs_infer/).
  - P_b21: bản 21 của repo vi-hotel-absa (ens_19: 12 encoder, logit chuẩn hóa, 0,5 fold + 0,5 _full).
           OOF: b21/oof.npy (4688 × 21, theo thứ tự train.csv). Test: b21/test_probs.npy,
           hoặc probs.npy do `scripts/reproduce.py --ensemble submissions/21_ens12_Xavg_che07/ensemble.json` ghi ra.
  - Ngưỡng riêng từng nhãn chọn trên OOF ghép (absa_utils.tune_thresholds), rồi nhac = max(nhac, khen, che).

  python final_v21.py                                         # từ xác suất có sẵn -> đúng submission_v21.csv
  python final_v21.py --test_dir outputs_infer --b21_test reproduce_out/probs.npy   # sau khi suy luận lại từ trọng số
"""
import argparse, json, os
import numpy as np, pandas as pd
from absa_utils import COLS, tune_thresholds, enforce_nhac
from final_v19 import GROUPS, group, nested


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--oof_dir", default="outputs")
    ap.add_argument("--test_dir", default="outputs")
    ap.add_argument("--b21_oof", default="b21/oof.npy")
    ap.add_argument("--b21_test", default="b21/test_probs.npy")
    ap.add_argument("--w_b21", type=float, default=0.5)
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()
    tr = pd.read_csv(f"{a.data_dir}/train.csv")
    te = pd.read_csv(f"{a.data_dir}/test_blind.csv", usecols=["id"])
    fold = pd.read_csv(f"{a.data_dir}/folds.csv")["fold"].values
    Y = tr[COLS].values
    Po, Pt = 0, 0
    for name, (w, tags) in GROUPS.items():
        o, t, n = group(tags, a.oof_dir, a.test_dir, fold, len(tr))
        Po, Pt = Po + w * o, Pt + w * t
    Bo, Bt = np.load(a.b21_oof), np.load(a.b21_test)
    assert Bo.shape == Y.shape and Bt.shape == Pt.shape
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
