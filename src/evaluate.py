"""Chấm OOF bằng đúng bộ chấm của thầy (data/score_absa.py)."""
import importlib.util

import numpy as np
import pandas as pd

from .constants import ASPECTS, COLS, SCORER


def _scorer():
    spec = importlib.util.spec_from_file_location("score_absa", SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_binary(probs, thresholds=0.5):
    """Xác suất (n, 21) thành nhãn int 0/1, luôn áp dụng nhac = max(nhac, khen, che)."""
    pred = (probs >= thresholds).astype(int)
    for k in range(len(ASPECTS)):
        pred[:, 3 * k] = pred[:, 3 * k : 3 * k + 3].max(axis=1)
    return pred


def score_oof(train_df, pred, n_boot=1000, train_path=None):
    """Trả về dict báo cáo của bộ chấm. Chỉ truyền id và nhãn, không truyền text."""
    gt = train_df[["id"] + COLS].copy()
    sb = pd.DataFrame(pred, columns=COLS)
    sb.insert(0, "id", train_df["id"].to_numpy())
    return _scorer().report(gt, sb, n_boot, str(train_path) if train_path else None)


def shifted_scores(train_df, pred, factors=(0.7, 0.5)):
    """ABSA-F1 khi tỷ lệ review có chê chỉ bằng factor × train, mô phỏng bằng trọng số mẫu."""
    y = train_df[COLS].to_numpy(int)
    che = [COLS.index(f"{a}_che") for a in ASPECTS]
    main = [COLS.index(f"{a}_{s}") for a in ASPECTS for s in ("khen", "che")]
    has_che = y[:, che].max(axis=1) == 1
    rate = has_che.mean()
    out = {}
    for factor in factors:
        w = np.where(has_che, factor, (1 - rate * factor) / (1 - rate))
        f1s = []
        for j in main:
            t, p = y[:, j] == 1, pred[:, j] == 1
            tp, fp, fn = w[t & p].sum(), w[~t & p].sum(), w[t & ~p].sum()
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
        out[f"che_{factor}"] = float(np.mean(f1s))
    return out


def per_label_f1(report):
    return {f"{a}_{s}": report["theo_khia_canh"][a][s]["f1"] for a in ASPECTS for s in ("khen", "che")}


def weak_labels(report, n=4):
    items = sorted(per_label_f1(report).items(), key=lambda kv: kv[1])[:n]
    return ";".join(f"{k}={v:.3f}" for k, v in items)
