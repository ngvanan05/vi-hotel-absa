"""Nạp dữ liệu và tạo fold. Mọi mô hình dùng chung data/folds.csv."""
from collections import defaultdict

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from .constants import COLS, DATA_DIR, FOLDS_CSV, MAIN_LABELS, SEED, TEST_CSV, TRAIN_CSV


def load_train():
    return pd.read_csv(TRAIN_CSV)


def load_test():
    """Chỉ dùng để suy luận. Không in cột text (quy tắc 1 trong CLAUDE.md)."""
    return pd.read_csv(TEST_CSV)


def make_folds(df, n_splits=5, seed=SEED):
    """Trả về DataFrame (id, fold), stratify theo 14 nhãn chính."""
    mskf = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.DataFrame({"id": df["id"].to_numpy(), "fold": -1})
    for k, (_, va) in enumerate(mskf.split(df[["id"]], df[MAIN_LABELS].to_numpy())):
        folds.loc[va, "fold"] = k
    return folds


def load_folds(df):
    """Trả về mảng fold khớp đúng thứ tự dòng của df."""
    folds = pd.read_csv(FOLDS_CSV).set_index("id")["fold"]
    if set(folds.index) != set(df["id"]):
        raise ValueError("folds.csv không khớp id của train.csv")
    return folds.loc[df["id"]].to_numpy()


def labels(df):
    """Ma trận nhãn (n, 21) theo đúng thứ tự COLS."""
    return df[COLS].to_numpy(int)


def load_relabel(name="nhan_sua.csv"):
    """R1 (PLAN_R1_R5): các ô nhãn train được user gán lại. File data/nhan_sua.csv: id, cot, y_moi
    (chỉ dòng có sửa; sinh từ data/nhan_nghi_ngo.csv của scripts/flag_nhan.py). Khai báo trong báo cáo."""
    df = pd.read_csv(DATA_DIR / name)
    df = df.dropna(subset=["y_moi"]).copy()
    df["y_moi"] = df["y_moi"].astype(int)
    bad = df[~df["cot"].isin(COLS) | ~df["y_moi"].isin([0, 1])]
    if len(bad):
        raise SystemExit(f"{name}: {len(bad)} dòng có cột/giá trị không hợp lệ, vd {bad.iloc[0].to_dict()}")
    dup = df.duplicated(["id", "cot"], keep=False)
    if dup.any():
        raise SystemExit(f"{name}: {int(dup.sum())} dòng trùng (id, cot)")
    return df[["id", "cot", "y_moi"]]


def apply_relabel(y, ids, fixes):
    """Sửa y (n, 21) tại chỗ theo fixes, cho mọi dòng có id khớp (dữ liệu thêm khớp theo source_id,
    một id gốc có thể ứng nhiều dòng viết lại). Xong áp luật nhac = max(nhac, khen, che). Trả về số ô đã sửa.

    CHỈ dùng cho nhãn huấn luyện: mọi phép đánh giá vẫn chấm trên nhãn gốc (xem train_fold)."""
    rows = defaultdict(list)
    for k, i in enumerate(ids):
        rows[i].append(k)
    col = {c: j for j, c in enumerate(COLS)}
    n = 0
    for _, r in fixes.iterrows():
        for k in rows.get(r["id"], ()):
            y[k, col[r["cot"]]] = r["y_moi"]
            n += 1
    y3 = y.reshape(len(y), -1, 3)
    y3[:, :, 0] = np.maximum(y3[:, :, 0], np.maximum(y3[:, :, 1], y3[:, :, 2]))
    return n
