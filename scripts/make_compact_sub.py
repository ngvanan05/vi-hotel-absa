"""Bản gọn đóng gói được vào KPW2.18.pkl: dựng submission CHUẨN từ xác suất test đã lưu (.npy).

Công thức (chọn trên fold 0-2, báo cáo fold 3-4: scripts/scan_pkl_combo.py; docs/PLAN.md 02/12):
  P = 0,55 x Qwen3.5-9B + 0,30 x Qwen3.5-9B prompt quy ước (rule) + 0,15 x XLM-R-large LA
  - Ngưỡng 21 cột: dò trên OOF 5 fold (fold Thức) của đúng công thức, Qwen3.5 = TB 8 seed v2 (absa_utils.tune_thresholds), che_k = 1.
  - Test: Qwen3.5 = TB 4 adapter FULL (train 100% train.csv); rule = TB 5 adapter fold; XLM-R = TB 2 seed x 5 fold.
File pkl phải tái tạo đúng submission này (>= 99,5% ô).

  python scripts/make_compact_sub.py [--name v23_01_compact]
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "llm_thuc/v19"))
from scan_pkl_combo import oof_of, score_full, Q35, RULE, XLMR, OOF_DIR   # noqa: E402
from absa_utils import COLS, tune_thresholds, enforce_nhac               # noqa: E402

W = {"q35": 0.55, "rule": 0.30, "xlmr": 0.15}
FULL = ["qwen35_9b_full", "qwen35_9b_fulls2", "qwen35_9b_fulls3", "qwen35_9b_fulls4"]


def test_mean(files):
    return np.mean([np.load(OOF_DIR / f) for f in files], 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="v23_01_compact")
    ap.add_argument("--q35", default="full", choices=["full", "fold4", "fold8"],
                    help="Qwen3.5 phần test: full = TB 4 adapter FULL; foldN = TB N seed x 5 fold (đúng loại model của OOF)")
    a = ap.parse_args()
    tr = pd.read_csv(REPO / "data/train.csv"); fold = pd.read_csv(REPO / "llm_thuc/v19/folds.csv")["fold"].values
    Y = tr[COLS].values; n = len(tr)
    q35, n35 = oof_of(Q35, fold, n); rule, _ = oof_of([RULE], fold, n); xl, nx = oof_of(XLMR, fold, n)
    Po = W["q35"] * q35 + W["rule"] * rule + W["xlmr"] * xl
    th = tune_thresholds(Po, Y)
    cv = score_full(Po, Y, fold)
    Tq = (test_mean([f"test_{t}_full.npy" for t in FULL]) if a.q35 == "full"
          else test_mean([f"test_{t}_f{k}.npy" for t in Q35[:int(a.q35[4:])] for k in range(5)]))
    Tr = test_mean([f"test_{RULE}_f{k}.npy" for k in range(5)])
    Tx = test_mean([f"test_{t}_f{k}.npy" for t in XLMR for k in range(5)])
    Pt = W["q35"] * Tq + W["rule"] * Tr + W["xlmr"] * Tx
    te = pd.read_csv(REPO / "data/test_blind.csv", usecols=["id"])
    sub = enforce_nhac(pd.DataFrame((Pt >= th).astype(int), columns=COLS))[COLS]
    sub.insert(0, "id", te["id"].values)
    out = REPO / "submissions" / a.name; out.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out / "submission.csv", index=False)
    json.dump(dict(zip(COLS, map(float, th))), open(out / "thresholds.json", "w"), indent=1)
    np.save(out / "test_probs.npy", Pt.astype(np.float32))
    print(f"OOF lồng 5 fold (fold Thức): {cv:.4f} | Q35 OOF {n35} seed, test {a.q35} | XLM-R {nx} seed")
    for ref in ["v21z_07_splice_oof", "v21w_02_q35", "v23_01_compact"]:
        p = REPO / "submissions" / ref / "submission.csv"
        if p.exists():
            r = pd.read_csv(p).set_index("id").loc[sub["id"], COLS].values
            print(f"  khác {ref}: {(r != sub[COLS].values).sum()} ô / {r.size}")
    print(f"Đã ghi {out}/submission.csv, thresholds.json, test_probs.npy")
    subprocess.run([sys.executable, str(REPO / "data/score_absa.py"), "--kiem-tra", str(out / "submission.csv"),
                    str(REPO / "data/test_blind.csv")], check=False)


if __name__ == "__main__":
    main()
