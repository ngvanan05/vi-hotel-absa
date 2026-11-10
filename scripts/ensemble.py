"""Đánh giá ensemble trên OOF (nested CV cho ngưỡng) và lưu thành một run mới.

Dùng: python scripts/ensemble.py --runs visobert_mean tfidf_svm [--save ens_01]
Run lưu ra có oof.npy, test_probs.npy, nên make_submission.py dùng được như run thường.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import RUNS_DIR, check_runs_dir  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.ensemble import best_subset, blend, oof_correlation  # noqa: E402
from src.evaluate import score_oof, to_binary  # noqa: E402
from src.threshold import nested_binary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--save", help="tên run ensemble để lưu (dùng tập con tốt nhất)")
args = ap.parse_args()

check_runs_dir(write=bool(args.save))
df = load_train()
y, fold = labels(df), load_folds(df)


def nested_cv(oof):
    return score_oof(df, to_binary(nested_binary(oof, y, fold).astype(np.float32)), n_boot=1)["ABSA_F1"]


print("Tương quan OOF giữa các cặp (thấp hơn = khác nhau hơn):")
for (a, b), c in oof_correlation(args.runs).items():
    print(f"  {a} ~ {b}: {c:.3f}")
results = best_subset(args.runs, nested_cv)
print("\nNested CV theo tập model (trung bình đều):")
for s, subset in results[:10]:
    print(f"  {s:.4f}  {' + '.join(subset)}")

if args.save:
    best = results[0][1]
    oof, test = blend(best)
    out = RUNS_DIR / args.save
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof)
    np.save(out / "test_probs.npy", test)
    (out / "config.json").write_text(json.dumps({"name": args.save, "ensemble_of": best, "weights": "đều"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu {out} từ: {' + '.join(best)}")
