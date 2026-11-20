"""Tối ưu ngưỡng 14 nhãn trên OOF. Nhãn nhac giữ 0,5 vì không tính điểm."""
import numpy as np

from .constants import COLS, MAIN_LABELS

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
TOL = 0.002  # gom các ngưỡng gần tối ưu rồi lấy trung vị để đỡ quá khớp


def _best(t, p, k=1.0):
    """Ngưỡng tối ưu F1; k = trọng số mẫu dương (k < 1 giả lập test có ít mẫu dương hơn train)."""
    f1 = []
    for g in GRID:
        pr = p >= g
        tp, fp, fn = k * (pr & t).sum(), (pr & ~t).sum(), k * (~pr & t).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
    f1 = np.array(f1)
    return float(np.median(GRID[f1 >= f1.max() - TOL]))


def fit(probs, y, che_weight=1.0, khen_weight=1.0):
    """Trả về mảng ngưỡng 21 phần tử theo thứ tự COLS.

    che_weight < 1: chọn ngưỡng nhãn _che như thể mẫu dương chê ít hơn trong train (đề: train lấy dư lời chê).
    khen_weight > 1: ngược lại cho nhãn _khen (public suy ra từ P/R đã công bố: khen ≈ 1,27 lần train).
    """
    th = np.full(len(COLS), 0.5)
    for c in MAIN_LABELS:
        j = COLS.index(c)
        th[j] = _best(y[:, j] == 1, probs[:, j], che_weight if c.endswith("_che") else khen_weight)
    return th


def nested_binary(probs, y, fold, che_weight=1.0, khen_weight=1.0):
    """Mỗi fold dùng ngưỡng học từ các fold còn lại: ước lượng trung thực hiệu quả của ngưỡng."""
    pred = np.zeros_like(y)
    for k in sorted(set(fold)):
        va = fold == k
        th = fit(probs[~va], y[~va], che_weight, khen_weight)
        pred[va] = (probs[va] >= th).astype(int)
    return pred
