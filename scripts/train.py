"""Train theo config. Dùng: python scripts/train.py --config configs/visobert_mean.yaml

Chạy thử: thêm --limit 400 --folds 0 --epochs 1 --batch-size 8
Chạy lại lệnh cũ sau khi phiên bị ngắt: các fold đã xong được bỏ qua.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--folds", type=int, nargs="*")
ap.add_argument("--limit", type=int)
ap.add_argument("--epochs", type=int)
ap.add_argument("--batch-size", type=int)
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
if args.epochs:
    cfg["epochs"] = args.epochs
if args.batch_size:
    cfg["batch_size"] = args.batch_size
run(cfg, folds=args.folds, limit=args.limit)
