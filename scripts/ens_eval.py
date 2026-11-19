"""So nhiều tập ensemble với một tập gốc: nested CV + bootstrap ghép cặp P(tập > gốc).

Dùng: python scripts/ens_eval.py base=r1,r2,r3 "ten:+r4" "ten2:-r1,+r5" ...
  +run: thêm run vào tập gốc; -run: bỏ run khỏi tập gốc. Trộn đều (src.ensemble.blend).
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, MAIN_LABELS  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.ensemble import blend  # noqa: E402
from src.threshold import nested_binary  # noqa: E402

df = load_train()
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]
args = sys.argv[1:]
base = args[0].split("=", 1)[1].split(",")
sets = {"base": base}
for a in args[1:]:
    name, ops = a.split(":", 1)
    s = list(base)
    for op in ops.split(","):
        s.append(op[1:]) if op[0] == "+" else s.remove(op[1:])
    sets[name] = s

pred = {k: nested_binary(blend(v)[0], y, fold) for k, v in sets.items()}


def score(b, idx):
    return np.mean([f1_score(y[idx, j], b[idx, j]) for j in main])


rng = np.random.default_rng(0)
boots = [rng.integers(0, len(y), len(y)) for _ in range(300)]
base_boot = [score(pred["base"], i) for i in boots]
all_idx = np.arange(len(y))
for k, v in sets.items():
    s = score(pred[k], all_idx)
    if k == "base":
        print(f"{k:28s} {s:.4f} ({len(v)} model)")
        continue
    p = np.mean([score(pred[k], i) > b for i, b in zip(boots, base_boot)])
    print(f"{k:28s} {s:.4f} ({len(v)} model) | P(> base) = {p:.2f}")
