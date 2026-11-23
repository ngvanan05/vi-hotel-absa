"""Hướng 5 (CPU): trộn bản 21 + LLM theo từng nhãn / stacking, chấm nested theo folds.csv của nhóm.

Dùng: python scripts/perlabel_eval.py dl_tmp/thuc/thuc_f0.npz ... (đủ 5 fold LLM, mọi dòng có OOF)
So với mốc: α chung 0,6 (= bản 49). Mọi lựa chọn (α theo nhãn, hệ số LR, ngưỡng) học trên 4 fold, áp vào fold còn lại.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, MAIN_LABELS, RUNS_DIR  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.threshold import _best, nested_binary  # noqa: E402

eps, CW = 1e-6, 0.7
df = load_train()
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]
kw = {j: (CW if COLS[j].endswith("_che") else 1.0) for j in main}
zb = logit(np.clip(np.load(RUNS_DIR / "ens_19" / "oof.npy").astype(np.float64), eps, 1 - eps))
q, m = np.zeros_like(zb), np.zeros(len(df), bool)
for f in sys.argv[1:]:
    d = np.load(f)
    q[d["va"]], m[d["va"]] = d["oof"], True
assert m.all(), "cần OOF LLM cho mọi dòng"
lo = logit(np.clip(q, eps, 1 - eps))
zq = (lo - lo.mean(0)) / (lo.std(0) + eps)
AL = np.round(np.arange(0, 1.01, 0.1), 1)


def f1s(pred):
    return np.array([f1_score(y[:, j], pred[:, j]) for j in main])


def in_f1(t, p, k):  # F1 (có trọng số chê) tại ngưỡng tối ưu trên chính tập đó
    g = _best(t, p, k)
    pr = p >= g
    tp, fp, fn = k * (pr & t).sum(), (pr & ~t).sum(), k * (~pr & t).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)


res = {}
# A: α chung 0,6
res["A α chung 0,6"] = nested_binary(expit(0.4 * zb + 0.6 * zq), y, fold, CW)

# B: α theo nhãn, chọn trên 4 fold (lưới 0..1), ngưỡng cũng học trên 4 fold
pb = np.zeros_like(y)
alpha_pick = {j: [] for j in main}
for k in range(5):
    tr, va = fold != k, fold == k
    for j in main:
        t = y[tr, j] == 1
        sc = [in_f1(t, expit((1 - a) * zb[tr, j] + a * zq[tr, j]), kw[j]) for a in AL]
        a = float(np.median(AL[np.array(sc) >= max(sc) - 0.002]))
        alpha_pick[j].append(a)
        p = expit((1 - a) * zb[:, j] + a * zq[:, j])
        pb[va, j] = p[va] >= _best(t, p[tr], kw[j])
res["B α theo nhãn"] = pb

# C: stacking LR theo nhãn trên [zb_j, zq_j]; D: trên cả 42 đặc trưng
for name, feat in [("C LR 2 đặc trưng", None), ("D LR 42 đặc trưng", np.hstack([zb, zq]))]:
    ps = np.zeros_like(zb)
    for k in range(5):
        tr, va = fold != k, fold == k
        for j in main:
            X = np.c_[zb[:, j], zq[:, j]] if feat is None else feat
            lr = LogisticRegression(C=1.0 if feat is None else 0.05, max_iter=2000).fit(X[tr], y[tr, j])
            ps[va, j] = lr.predict_proba(X[va])[:, 1]
    res[name] = nested_binary(ps, y, fold, CW)

ref = f1s(res["A α chung 0,6"])
rng = np.random.default_rng(0)
boots = [rng.integers(0, len(y), len(y)) for _ in range(300)]


def sc_b(pred, b):
    return np.mean([f1_score(y[b, j], pred[b, j]) for j in main])


rb = [sc_b(res["A α chung 0,6"], b) for b in boots]
for name, pred in res.items():
    s = f1s(pred)
    extra = "" if name.startswith("A") else f"  P(> A) = {np.mean([sc_b(pred, b) > r for b, r in zip(boots, rb)]):.2f}"
    print(f"{name:22s} {s.mean():.4f}{extra}")
print("\nα chọn theo nhãn (5 fold) và F1 B − A:")
fb = f1s(res["B α theo nhãn"])
for i, j in enumerate(main):
    print(f"  {COLS[j]:16s} α {alpha_pick[j]}  {fb[i] - ref[i]:+.4f}")
