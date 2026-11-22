"""Tái lập submission.csv từ weights đã đóng gói (dùng cho giảng viên).

Dùng:
  python scripts/reproduce.py --pack <thư mục weights> --ensemble submissions/05_ens6_full/ensemble.json \
      [--ref submissions/05_ens6_full/submission.csv] [--out reproduce_out] [--device cuda|cpu]

Các bước:
  1. Mỗi run trong ensemble.json: nạp weights gọn (fp16 + bảng từ vựng đã cắt, src/weights_io.py), suy luận test_blind.csv.
  2. Ghép như lúc tạo bản nộp: z-score logit theo nhãn bằng thống kê OOF của bản 5 fold, test = (1 − w) × 5 fold + w × bản full,
     trung bình đều các model, ngưỡng từ ensemble.json, luật nhac = max(nhac, khen, che).
  3. Ghi <out>/submission.csv, <out>/probs.npy; nếu có --ref thì đếm số ô khác và liệt kê độ cách ngưỡng của các ô khác
     (ô lệch do GPU khác nhau chỉ có thể nằm sát ngưỡng).
Không in text review.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, MAIN_LABELS  # noqa: E402
from src.data import load_test  # noqa: E402
from src.evaluate import to_binary  # noqa: E402
from src.predict import predict_run  # noqa: E402

EPS = 1e-6
ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--ensemble", required=True)
ap.add_argument("--ref")
ap.add_argument("--out", default="reproduce_out")
ap.add_argument("--device")
args = ap.parse_args()

pack, out = Path(args.pack), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
ens = json.loads(Path(args.ensemble).read_text(encoding="utf-8"))
th = np.array([ens["thresholds"][c] for c in COLS])
w_full = ens.get("w_full", 0.5)


def lg(p):
    return logit(np.clip(p, EPS, 1 - EPS))


cache = out / "run_probs"
cache.mkdir(exist_ok=True)


def probs(name):
    f = cache / f"{name}.npy"
    if not f.exists():
        t0 = time.time()
        np.save(f, predict_run(name, args.device, run_dir=pack / name).astype(np.float32))
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    return np.load(f)


avg_of = ens.get("avg_of", {})  # thành viên = trung bình xác suất nhiều run (vd R4 XLM-R 2 seed)
full_runs = ens.get("full_runs")  # danh sách thành viên dùng bản _full; không có khóa này = tự dò (bản nộp cũ)


def member_probs(name):
    return np.mean([probs(x) for x in avg_of[name]], 0) if name in avg_of else probs(name)


total = 0
for name in ens["runs"]:
    oof = lg(np.load(pack / name / "oof.npy"))
    mean, std = oof.mean(0), oof.std(0) + 1e-6
    z = (lg(member_probs(name)) - mean) / std
    use_full = (name in full_runs) if full_runs is not None else (pack / f"{name}_full").exists()
    if use_full:
        z = (1 - w_full) * z + w_full * (lg(probs(f"{name}_full")) - mean) / std
    total = total + z / len(ens["runs"])
p = expit(total).astype(np.float32)
np.save(out / "probs.npy", p)
sub = pd.DataFrame(to_binary(p, th), columns=COLS)
sub.insert(0, "id", load_test()["id"].to_numpy())
sub.to_csv(out / "submission.csv", index=False, encoding="utf-8")
print(f"Đã ghi {out / 'submission.csv'}")

if args.ref:
    ref = pd.read_csv(args.ref)
    assert (ref["id"].to_numpy() == sub["id"].to_numpy()).all(), "id không khớp"
    mi = [COLS.index(c) for c in MAIN_LABELS]
    diff = ref[COLS].to_numpy()[:, mi] != sub[COLS].to_numpy()[:, mi]
    print(f"Khác file tham chiếu: {int(diff.sum())} / {diff.size} ô nhãn chính")
    if diff.any():
        r, c = np.where(diff)
        for i, j in zip(r, c):
            print(f"  dòng {i}, {MAIN_LABELS[j]}: xác suất {p[i, mi[j]]:.4f}, ngưỡng {th[mi[j]]:.4f}")
    sys.exit(0 if not diff.any() else 1)
