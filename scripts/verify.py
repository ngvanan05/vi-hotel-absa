"""Suy luận lại từ weights và đếm số ô nhãn đổi so với test_probs.npy (giả lập việc thầy chạy lại).

Dùng: python scripts/verify.py --run visobert_mean [--device cpu]
Điều kiện để nộp: changed_cells = 0.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import RUNS_DIR, check_runs_dir  # noqa: E402
from src.data import labels, load_train  # noqa: E402
from src.evaluate import to_binary  # noqa: E402
from src.predict import predict_run  # noqa: E402
from src.threshold import fit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--device")
args = ap.parse_args()

check_runs_dir()
run_dir = RUNS_DIR / args.run
ref = np.load(run_dir / "test_probs.npy")
new = predict_run(args.run, args.device)
# Run train toàn bộ dữ liệu (<tên>_full) không có OOF: dùng ngưỡng học trên OOF của bản 5 fold tương ứng.
oof_dir = run_dir if (run_dir / "oof.npy").exists() else RUNS_DIR / args.run.removesuffix("_full")
th = fit(np.load(oof_dir / "oof.npy"), labels(load_train()))
changed = int((to_binary(ref, th) != to_binary(new, th)).sum())
result = {"device": args.device or "auto", "max_abs_diff": float(np.abs(ref - new).max()), "changed_cells": changed}
np.save(run_dir / f"test_probs_local_{result['device']}.npy", new)
(run_dir / f"verify_{result['device']}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(result)
sys.exit(0 if changed == 0 else 1)
