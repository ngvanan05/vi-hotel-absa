"""Tạo submissions/<tên>/ từ một run: ngưỡng học trên OOF, áp vào xác suất test.

Dùng: python scripts/make_submission.py --run visobert_mean --name 01_visobert_mean
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, ROOT, RUNS_DIR, SCORER, SUBMISSIONS_DIR, TEST_CSV, check_runs_dir  # noqa: E402
from src.data import labels, load_folds, load_test, load_train  # noqa: E402
from src.evaluate import score_oof, to_binary  # noqa: E402
from src.threshold import fit, nested_binary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--che-weight", type=float, default=1.0, help="trọng số mẫu dương _che khi chọn ngưỡng (<1: test ít chê hơn train)")
ap.add_argument("--khen-weight", type=float, default=1.0, help="trọng số mẫu dương _khen khi chọn ngưỡng (>1: test nhiều khen hơn train)")
args = ap.parse_args()

check_runs_dir(write=False)
run_dir = RUNS_DIR / args.run
df = load_train()
y, fold = labels(df), load_folds(df)
oof = np.load(run_dir / "oof.npy")
test_probs = np.load(run_dir / "test_probs.npy")

th = fit(oof, y, args.che_weight, args.khen_weight)
cv_05 = score_oof(df, to_binary(oof), n_boot=1)["ABSA_F1"]
cv_nested = score_oof(df, to_binary(nested_binary(oof, y, fold, args.che_weight, args.khen_weight).astype(np.float32)), n_boot=1)["ABSA_F1"]
print(f"CV ngưỡng 0,5: {cv_05:.4f} | CV ngưỡng tối ưu theo nested: {cv_nested:.4f}")

ids = load_test()["id"].to_numpy()
sub = pd.DataFrame(to_binary(test_probs, th), columns=COLS)
sub.insert(0, "id", ids)
out = SUBMISSIONS_DIR / args.name
out.mkdir(parents=True, exist_ok=True)
sub.to_csv(out / "submission.csv", index=False, encoding="utf-8")
(out / "thresholds.json").write_text(json.dumps(dict(zip(COLS, np.round(th, 4).tolist())), indent=2), encoding="utf-8")

cfg_path = run_dir / "config.json"
members = json.loads(cfg_path.read_text(encoding="utf-8")).get("ensemble_of") if cfg_path.exists() else None
weights_note = ", ".join(f"runs/{m}/weights/" for m in members) if members else f"runs/{args.run}/weights/"
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "chưa có commit"
(out / "NOTE.md").write_text(
    f"# {args.name}\n\n- Run: {args.run}\n- Commit: {commit}\n- CV ngưỡng 0,5: {cv_05:.4f}\n"
    f"- CV ngưỡng tối ưu (nested): {cv_nested:.4f}\n- Trọng số chê khi chọn ngưỡng: {args.che_weight}\n- Trọng số khen khi chọn ngưỡng: {args.khen_weight}\n- Điểm public: (điền sau khi nộp)\n- Weights: {weights_note}\n",
    encoding="utf-8",
)
sys.exit(subprocess.run([sys.executable, str(SCORER), "--kiem-tra", str(out / "submission.csv"), str(TEST_CSV)]).returncode)
