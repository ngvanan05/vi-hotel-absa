"""Trộn xác suất nhiều run. Mọi lựa chọn (tập model, ngưỡng) chỉ dựa trên OOF.

Mỗi run được đưa về thang logit chuẩn hóa theo từng nhãn, dùng mean/std của chính OOF run đó
(áp cùng thống kê cho test), để trộn được cả SVM (điểm chưa phải xác suất) với Transformer.
"""
import itertools

import numpy as np
from scipy.special import expit, logit

from .constants import RUNS_DIR

EPS = 1e-6


def _z(p, mean, std):
    return (logit(np.clip(p, EPS, 1 - EPS)) - mean) / std


def load_run(name):
    oof = np.load(RUNS_DIR / name / "oof.npy")
    test = np.load(RUNS_DIR / name / "test_probs.npy")
    lo = logit(np.clip(oof, EPS, 1 - EPS))
    mean, std = lo.mean(0), lo.std(0) + 1e-6
    return _z(oof, mean, std), _z(test, mean, std)


def blend(names, weights=None):
    """Trả về (oof, test) dạng điểm trong (0, 1) để tối ưu ngưỡng như xác suất."""
    weights = np.ones(len(names)) if weights is None else np.asarray(weights, float)
    weights = weights / weights.sum()
    oof = test = 0
    for w, name in zip(weights, names):
        o, t = load_run(name)
        oof, test = oof + w * o, test + w * t
    return expit(oof).astype(np.float32), expit(test).astype(np.float32)


def best_subset(names, score_fn, min_size=1):
    """Thử mọi tập con (trung bình đều), trả về danh sách (điểm, tập) giảm dần. score_fn nhận oof."""
    results = []
    for r in range(min_size, len(names) + 1):
        for subset in itertools.combinations(names, r):
            results.append((score_fn(blend(list(subset))[0]), list(subset)))
    return sorted(results, key=lambda x: -x[0])


def oof_correlation(names):
    """Tương quan trung bình (theo nhãn) giữa OOF đã chuẩn hóa của từng cặp run."""
    zs = {n: load_run(n)[0] for n in names}
    out = {}
    for a, b in itertools.combinations(names, 2):
        out[(a, b)] = float(np.mean([np.corrcoef(zs[a][:, j], zs[b][:, j])[0, 1] for j in range(zs[a].shape[1])]))
    return out


def blend_with_full(names, w_full=0.5, suffix="_full"):
    """Như blend(), nhưng xác suất test của mỗi model = trộn bản 5 fold với bản train toàn bộ dữ liệu (<tên>_full).

    OOF (để chọn ngưỡng) vẫn là OOF của bản 5 fold, vì bản toàn bộ dữ liệu không có OOF. Bản _full được chuẩn hóa
    bằng đúng mean/std OOF của model 5 fold tương ứng, nên hai bản nằm cùng thang điểm.
    """
    oof = test = 0
    for name in names:
        raw_oof = np.load(RUNS_DIR / name / "oof.npy")
        lo = logit(np.clip(raw_oof, EPS, 1 - EPS))
        mean, std = lo.mean(0), lo.std(0) + 1e-6
        z_fold = _z(np.load(RUNS_DIR / name / "test_probs.npy"), mean, std)
        full_path = RUNS_DIR / f"{name}{suffix}" / "test_probs.npy"
        z_test = z_fold if not full_path.exists() else (1 - w_full) * z_fold + w_full * _z(np.load(full_path), mean, std)
        oof, test = oof + _z(raw_oof, mean, std) / len(names), test + z_test / len(names)
    return expit(oof).astype(np.float32), expit(test).astype(np.float32)
