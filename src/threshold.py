"""Tối ưu ngưỡng 14 nhãn trên OOF. Nhãn nhac giữ 0,5 vì không tính điểm."""
import numpy as np

from .constants import COLS, MAIN_LABELS

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
TOL = 0.002  # gom các ngưỡng gần tối ưu rồi lấy trung vị để đỡ quá khớp


def _best(t, p):
    f1 = np.array([2 * ((p >= g) & t).sum() / max((p >= g).sum() + t.sum(), 1) for g in GRID])
    return float(np.median(GRID[f1 >= f1.max() - TOL]))


def fit(probs, y):
    """Trả về mảng ngưỡng 21 phần tử theo thứ tự COLS."""
    th = np.full(len(COLS), 0.5)
    for c in MAIN_LABELS:
        j = COLS.index(c)
        th[j] = _best(y[:, j] == 1, probs[:, j])
    return th


def nested_binary(probs, y, fold):
    """Mỗi fold dùng ngưỡng học từ các fold còn lại: ước lượng trung thực hiệu quả của ngưỡng."""
    pred = np.zeros_like(y)
    for k in sorted(set(fold)):
        va = fold == k
        th = fit(probs[~va], y[~va])
        pred[va] = (probs[va] >= th).astype(int)
    return pred
