"""Train baseline 5-fold trên train.csv, lưu OOF và ghi log. Không đọc test.

Dùng: python scripts/train_tfidf.py --model lr|svm|nb
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import EXPERIMENTS_CSV, RUNS_DIR, SEED, TRAIN_CSV, check_runs_dir  # noqa: E402
from src.data import labels, load_folds, load_test, load_train  # noqa: E402
from src.evaluate import score_oof, to_binary, weak_labels  # noqa: E402
from src.models.tfidf import fit_predict  # noqa: E402
from src.preprocess import normalize  # noqa: E402

FIELDS = ["run_name", "config", "cv_absa_f1", "ci_low", "ci_high", "f1_khen", "f1_che", "weak_labels", "train_time", "note"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["lr", "svm", "nb"])
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()

check_runs_dir()
random.seed(SEED)
np.random.seed(SEED)

df = load_train()
texts = np.array([normalize(t) for t in df["text"]], dtype=object)
y = labels(df)
fold = load_folds(df)

test_texts = [normalize(t) for t in load_test()["text"]]  # chỉ để dự đoán, không in
oof = np.zeros(y.shape, dtype=np.float32)
test_probs = np.zeros((len(test_texts), y.shape[1]), dtype=np.float32)
fold_scores = []
start = time.time()
for k in sorted(set(fold)):
    tr, va = fold != k, fold == k
    t0 = time.time()
    oof[va], te = fit_predict(args.model, list(texts[tr]), y[tr], list(texts[va]), test_texts)
    test_probs += te / len(set(fold))
    fold_f1 = score_oof(df[va].reset_index(drop=True), to_binary(oof[va]), n_boot=1)["ABSA_F1"]
    fold_scores.append(fold_f1)
    print(f"fold {k}: ABSA-F1 {fold_f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
train_time = time.time() - start

report = score_oof(df, to_binary(oof), n_boot=args.boot, train_path=TRAIN_CSV)
print(f"CV ABSA-F1 {report['ABSA_F1']:.4f} CI95 {report['ABSA_F1_CI95']}")
print(f"Điểm fold: {np.round(fold_scores, 4).tolist()} (độ lệch chuẩn {np.std(fold_scores):.4f})")
print(f"F1 khen {report['F1_theo_cuc']['khen']:.4f} | F1 chê {report['F1_theo_cuc']['che']:.4f}")
print("Nhãn yếu:", weak_labels(report))
print(f"Thời gian train: {train_time:.0f}s")

name = f"tfidf_{args.model}"
run = RUNS_DIR / name
run.mkdir(parents=True, exist_ok=True)
np.save(run / "oof.npy", oof)
np.save(run / "test_probs.npy", test_probs)
report["fold_scores"] = fold_scores
report["train_time_s"] = train_time
(run / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

new = not EXPERIMENTS_CSV.exists()
if not new and any(line.startswith(name + ",") for line in EXPERIMENTS_CSV.read_text(encoding="utf-8").splitlines()):
    sys.exit(0)  # đã ghi log run này
with open(EXPERIMENTS_CSV, "a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    w.writerow({
        "run_name": name, "config": f"tfidf word1-2+char_wb2-5, {args.model}", "cv_absa_f1": round(report["ABSA_F1"], 4),
        "ci_low": round(report["ABSA_F1_CI95"][0], 4), "ci_high": round(report["ABSA_F1_CI95"][1], 4),
        "f1_khen": round(report["F1_theo_cuc"]["khen"], 4), "f1_che": round(report["F1_theo_cuc"]["che"], 4),
        "weak_labels": weak_labels(report), "train_time": round(train_time), "note": "ngưỡng 0,5",
    })
