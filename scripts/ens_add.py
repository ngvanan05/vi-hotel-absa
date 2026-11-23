"""Thêm run mới vào một ensemble đã lưu (ví dụ ens_19 = bản 21), trọng số w trên tổng (k + w), lưu thành run ensemble mới.

Dùng: python scripts/ens_add.py --base ens_19 --k 12 --add qwen35_9b_r3:1 [--add run2:1] --save ens_21_q35
ens_19 lưu expit(trung bình z) nên logit(ens) = trung bình z của k thành viên (test đã gồm bản _full như lúc nộp bản 21).
Run thêm vào: z-score theo mean/std OOF của chính nó (src.ensemble.load_run), test = trung bình 5 fold.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import RUNS_DIR  # noqa: E402
from src.ensemble import load_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--k", type=int, required=True, help="số thành viên của ensemble gốc")
ap.add_argument("--add", action="append", required=True, help="run:trọng số")
ap.add_argument("--save", required=True)
a = ap.parse_args()

eps = 1e-6
b = RUNS_DIR / a.base
oof = a.k * logit(np.clip(np.load(b / "oof.npy").astype(np.float64), eps, 1 - eps))
test = a.k * logit(np.clip(np.load(b / "test_probs.npy").astype(np.float64), eps, 1 - eps))
tot = float(a.k)
for item in a.add:
    name, w = item.rsplit(":", 1)
    o, t = load_run(name)
    oof, test, tot = oof + float(w) * o, test + float(w) * t, tot + float(w)
out = RUNS_DIR / a.save
out.mkdir(parents=True, exist_ok=True)
np.save(out / "oof.npy", expit(oof / tot).astype(np.float32))
np.save(out / "test_probs.npy", expit(test / tot).astype(np.float32))
base_members = json.loads((b / "config.json").read_text(encoding="utf-8"))["ensemble_of"]
(out / "config.json").write_text(json.dumps({"name": a.save, "base": a.base, "k": a.k, "add": a.add,
                                              "ensemble_of": base_members + [i.rsplit(":", 1)[0] for i in a.add],
                                              "weights": "đều (z-score); thêm theo --add"}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Đã lưu {out}")
