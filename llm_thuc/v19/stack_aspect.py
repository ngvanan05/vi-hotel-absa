"""Stacking theo nhãn: mỗi nhãn khen/chê một bộ trọng số trộn 4 thành phần (Qwen3-8B, Qwen3.5-9B, XLM-R LA, bản 21),
lưới đơn hình bước 0,1. Đánh giá lồng: fold k được dự đoán bằng trọng số + ngưỡng chọn trên 4 fold còn lại (fold Thức).
  python llm_thuc/v19/stack_aspect.py [--out sub.csv] [--shrink 0.5]
shrink: trọng số cuối = shrink × trọng số chọn + (1 − shrink) × trọng số chung (A: 0,6·v19 + 0,4·bản 21) — giảm quá khớp.
"""
import argparse, itertools, numpy as np, pandas as pd
from absa_utils import COLS, tune_thresholds, enforce_nhac, absa_f1
from final_v19 import GROUPS, group
from final_v22 import REPO, HERE

ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--shrink", type=float, default=1.0)
ap.add_argument("--step", type=float, default=0.1); a = ap.parse_args()
tr = pd.read_csv(REPO / "data/train.csv"); Y = tr[COLS].values; n = len(Y)
fold = pd.read_csv(HERE / "folds.csv")["fold"].values
O = str(HERE / "outputs")
comp_o, comp_t = [], []
for name, (_, tags) in GROUPS.items():
    o, t, _ = group(tags, O, O, fold, n); comp_o.append(o); comp_t.append(t)
comp_o.append(np.load(REPO / "runs_nho/ens_19/oof.npy")); comp_t.append(np.load(REPO / "runs_nho/ens_19/test_probs.npy"))
Co, Ct = np.stack(comp_o).astype(float), np.stack(comp_t).astype(float)          # (4, n, 21)
w0 = np.array([0.2 * .6, 0.65 * .6, 0.15 * .6, 0.4])                                # bản A (w_b21 0,4)
m = int(round(1 / a.step))
W = np.array([c for c in itertools.product(range(m + 1), repeat=4) if sum(c) == m], float) / m
grid = np.arange(0.05, 0.951, 0.01)

def best_f1(p, y):                       # F1 tốt nhất trên lưới ngưỡng, vector hóa
    P = p[None, :] >= grid[:, None]; tp = (P & (y == 1)).sum(1); s = P.sum(1) + y.sum()
    return (2 * tp / np.maximum(s, 1)).max()
def thr(p, y):
    return tune_thresholds(p[:, None], y[:, None])[0]
main = [j for j, c in enumerate(COLS) if not c.endswith("_nhac")]

def pick(j, idx):
    sc = [best_f1(np.tensordot(w, Co[:, idx, j], 1), Y[idx, j]) for w in W]
    w = W[int(np.argmax(sc))]
    return a.shrink * w + (1 - a.shrink) * w0

PA = np.tensordot(w0, Co, 1)
pred, predA = np.zeros_like(Y), np.zeros_like(Y)
for k in range(5):
    tr_, va = fold != k, fold == k
    thA = tune_thresholds(PA[tr_], Y[tr_]); predA[va] = PA[va] >= thA
    for j in range(21):
        w = pick(j, tr_) if j in main else w0
        p = np.tensordot(w, Co[:, :, j], 1)
        pred[va, j] = p[va] >= thr(p[tr_], Y[tr_, j])
f = lambda yp: absa_f1(Y, enforce_nhac(pd.DataFrame(yp, columns=COLS))[COLS].values)
fl = lambda yp, j: 2 * (Y[:, j] & yp[:, j]).sum() / max(Y[:, j].sum() + yp[:, j].sum(), 1)
print(f"OOF lồng: A {f(predA):.4f} | stacking theo nhãn (shrink {a.shrink}) {f(pred):.4f}")
for j in main: print(f"  {COLS[j]:15s} A {fl(predA, j):.4f}  stack {fl(pred, j):.4f}")
if a.out:
    sub = np.zeros((Ct.shape[1], 21), int); info = {}
    for j in range(21):
        w = pick(j, np.ones(n, bool)) if j in main else w0
        p, pt = np.tensordot(w, Co[:, :, j], 1), np.tensordot(w, Ct[:, :, j], 1)
        sub[:, j] = pt >= thr(p, Y[:, j]); info[COLS[j]] = np.round(w, 3).tolist()
    te = pd.read_csv(REPO / "data/test_blind.csv", usecols=["id"])
    s = enforce_nhac(pd.DataFrame(sub, columns=COLS))[COLS]; s.insert(0, "id", te["id"].values); s.to_csv(a.out, index=False)
    for c in COLS:
        if not c.endswith("_nhac"): print(f"  w {c}: {info[c]}  (q3, q35, xl, b21)")
