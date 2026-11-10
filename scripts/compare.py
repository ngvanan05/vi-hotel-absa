"""So hai run trên OOF: bootstrap ghép cặp P(A > B), ở ngưỡng 0,5 và ngưỡng nested.

Dùng: python scripts/compare.py --a visobert_mean --b tfidf_svm
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, RUNS_DIR, check_runs_dir  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.evaluate import _scorer, to_binary  # noqa: E402
from src.threshold import nested_binary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()

check_runs_dir(write=False)
df = load_train()
y, fold = labels(df), load_folds(df)
scorer = _scorer()


def arrays(pred):
    sb = pd.DataFrame(pred, columns=COLS)
    return scorer.to_arrays(sb)[1]


Pt = scorer.to_arrays(df[COLS])[1]
a, b = np.load(RUNS_DIR / args.a / "oof.npy"), np.load(RUNS_DIR / args.b / "oof.npy")
for name, pa, pb in [
    ("ngưỡng 0,5", to_binary(a), to_binary(b)),
    ("ngưỡng nested", to_binary(nested_binary(a, y, fold).astype(np.float32)), to_binary(nested_binary(b, y, fold).astype(np.float32))),
]:
    Pa, Pb = arrays(pa), arrays(pb)
    p, lo, hi = scorer.paired(Pt, Pa, Pb, args.boot)
    print(f"{name}: {args.a} {scorer.core_score(Pt, Pa):.4f} | {args.b} {scorer.core_score(Pt, Pb):.4f} | "
          f"P(A > B) = {p:.3f} | hiệu CI95 [{lo:+.4f}, {hi:+.4f}]")
