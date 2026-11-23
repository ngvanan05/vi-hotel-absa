"""Chấm nhiều tổ hợp trộn (z-score) trên các dòng có OOF của mọi thành phần; ngưỡng nested theo folds nhóm, chê ×0,7.

Dùng: python scripts/combo_eval.py q35=dl/a_f0.npz,dl/a_f1.npz glm=dl/g_f0.npz,... -- "q35:1" "base:0.4,q35:0.6" ...
Thành phần 'base' = bản 21 (ens_19). Bootstrap ghép cặp so với tổ hợp đầu tiên.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, MAIN_LABELS, RUNS_DIR  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.threshold import nested_binary  # noqa: E402

eps = 1e-6
df = load_train()
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]
i = sys.argv.index("--")
comp, have = {"base": logit(np.clip(np.load(RUNS_DIR / "ens_19" / "oof.npy").astype(np.float64), eps, 1 - eps))}, {}
for spec in sys.argv[1:i]:
    name, files = spec.split("=", 1)
    q, m = np.zeros((len(df), len(COLS))), np.zeros(len(df), bool)
    for f in files.split(","):
        d = np.load(f)
        q[d["va"]], m[d["va"]] = d["oof"], True
    lo = logit(np.clip(q, eps, 1 - eps))
    comp[name] = (lo - lo[m].mean(0)) / (lo[m].std(0) + eps)
    have[name] = m
rows = np.where(np.logical_and.reduce(list(have.values())))[0]
fy, ff = y[rows], fold[rows]
if np.bincount(ff).max() > 0.4 * len(ff):  # fold lệch (một fold chiếm >40%): ngưỡng nested sai → chia ngẫu nhiên 5 phần
    ff = np.random.default_rng(0).integers(0, 5, len(rows))
print(f"{len(rows)} dòng có đủ: {', '.join(have)}")


def sc(p, idx=slice(None)):
    return np.mean([f1_score(fy[idx, j], p[idx, j]) for j in main])


rng = np.random.default_rng(0)
boots = [rng.integers(0, len(rows), len(rows)) for _ in range(300)]
ref = None
for combo in sys.argv[i + 1:]:
    ws = {k: float(v) for k, v in (x.split(":") for x in combo.split(","))}
    z = sum(w * comp[k][rows] for k, w in ws.items()) / sum(ws.values())
    p = nested_binary(expit(z), fy, ff, che_weight=0.7)
    s = [sc(p, b) for b in boots]
    if ref is None:
        ref = s
        print(f"{combo:40s} {sc(p):.4f}")
    else:
        print(f"{combo:40s} {sc(p):.4f}  P(> đầu) = {np.mean(np.array(s) > np.array(ref)):.2f}")
