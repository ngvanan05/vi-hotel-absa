"""Tạo data/folds.csv (chạy một lần). Từ chối ghi đè nếu file đã khác."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import FOLDS_CSV, MAIN_LABELS  # noqa: E402
from src.data import load_train, make_folds  # noqa: E402

df = load_train()
folds = make_folds(df)
if FOLDS_CSV.exists() and not pd.read_csv(FOLDS_CSV).equals(folds):
    sys.exit(f"{FOLDS_CSV} đã tồn tại và khác kết quả mới; không ghi đè.")
folds.to_csv(FOLDS_CSV, index=False)
print("Kích thước fold:", folds["fold"].value_counts().sort_index().to_dict())
pos = df[MAIN_LABELS].groupby(folds["fold"]).sum()
print("Số mẫu dương ít nhất/nhiều nhất theo nhãn ở mỗi fold:")
print(pd.DataFrame({"min": pos.min(), "max": pos.max()}).to_string())
