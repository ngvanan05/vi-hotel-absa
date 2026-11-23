"""Ghép một model mới (chỉ có một số fold) vào bản 21, chấm trên đúng các fold đã có OOF.

Dùng: python scripts/part_eval.py dl/.../fold0.npz [dl/.../fold1.npz ...]
Ngưỡng nested giữa các fold có mặt (che_weight 0,7 như bản 21). Chỉ có 1 fold thì chia ngẫu nhiên các dòng của
fold đó thành 5 phần để chọn ngưỡng nested. Bootstrap ghép cặp 300 lần: P(tập ghép > bản 21).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, MAIN_LABELS  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.ensemble import load_run  # noqa: E402
from src.threshold import nested_binary  # noqa: E402

df = load_train()
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]
names = json.loads(Path("submissions/21_ens12_Xavg_che07/ensemble.json").read_text())["runs"]
base = np.mean([load_run(n)[0] for n in names], 0)

q = np.zeros_like(base)
rows = []
for f in sys.argv[1:]:
    d = np.load(f)
    q[d["va"]] = d["oof"]
    rows.append(d["va"])
rows = np.concatenate(rows)
lo = logit(np.clip(q[rows], 1e-6, 1 - 1e-6))
qz = (lo - lo.mean(0)) / (lo.std(0) + 1e-6)
fy, ff = y[rows], fold[rows]
if len(set(ff)) == 1:
    ff = np.random.default_rng(0).integers(0, 5, len(rows))
print(f"{len(rows)} dòng, fold {sorted(set(fold[rows]))}")


def sc(p, i=slice(None)):
    return np.mean([f1_score(fy[i, j], p[i, j]) for j in main])


k = len(names)
out = {}
for name, wq in [("bản 21", 0), ("+mới 1/13", 1), ("+mới 2/14", 2), ("+mới 3/15", 3)]:
    out[name] = nested_binary(expit((base[rows] * k + wq * qz) / (k + wq)), fy, ff, che_weight=0.7)
    print(f"{name:10s} {sc(out[name]):.4f}")
print(f"{'mới riêng':10s} {sc(nested_binary(expit(qz), fy, ff, che_weight=0.7)):.4f}")
rng = np.random.default_rng(0)
boots = [rng.integers(0, len(fy), len(fy)) for _ in range(300)]
b0 = [sc(out["bản 21"], i) for i in boots]
for name in list(out)[1:]:
    print(f"{name:10s} P(> bản 21) = {np.mean([sc(out[name], i) > b for i, b in zip(boots, b0)]):.2f}")
