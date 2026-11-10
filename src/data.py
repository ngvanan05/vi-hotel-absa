"""Nạp dữ liệu và tạo fold. Mọi mô hình dùng chung data/folds.csv."""
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from .constants import COLS, FOLDS_CSV, MAIN_LABELS, SEED, TEST_CSV, TRAIN_CSV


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
