"""Xuất nhãn user đã sửa (R1) ra 2 file dễ dùng. Không in text review ra màn hình.

Dùng: python scripts/xuat_nhan_sua.py
Ra:
  data/nhan_sua_bao_cao.csv  — CHỈ các ô đổi thật: id, cot, y_goc, y_moi, huong (0→1 / 1→0),
                               de_xuat_claude, theo_claude (có/không), ghi_chu. Không có text → dùng cho báo cáo, commit được.
  data/train_nhan_sua.csv    — train.csv đầy đủ (23 cột, cùng thứ tự) đã áp nhãn sửa + luật nhac = max(nhac, khen, che).
                               Có text → dữ liệu dẫn xuất, KHÔNG commit, KHÔNG đưa lên mạng.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, DATA_DIR  # noqa: E402
from src.data import apply_relabel, load_relabel, load_train  # noqa: E402

train = load_train()
fixes = load_relabel()
goc = train.set_index("id")

# 1) bảng các ô đổi thật
dx = pd.read_csv(DATA_DIR / "nhan_sua_de_xuat.csv", dtype={"de_xuat": str}).fillna({"de_xuat": ""})
note = pd.read_csv(DATA_DIR / "nhan_sua.csv", dtype={"ghi_chu": str})[["id", "cot", "ghi_chu"]]
b = fixes.copy()
b["y_goc"] = [int(goc.loc[i, c]) for i, c in zip(b.id, b.cot)]
b = b[b.y_moi != b.y_goc]
b["huong"] = b.y_goc.astype(str) + "→" + b.y_moi.astype(str)
b = b.merge(dx[["id", "cot", "de_xuat"]], on=["id", "cot"], how="left").rename(columns={"de_xuat": "de_xuat_claude"})
b["theo_claude"] = (b.de_xuat_claude == b.y_moi.astype(str)).map({True: "có", False: "không"})
b = b.merge(note, on=["id", "cot"], how="left")
b = b[["id", "cot", "y_goc", "y_moi", "huong", "de_xuat_claude", "theo_claude", "ghi_chu"]].sort_values(["cot", "id"])
b.to_csv(DATA_DIR / "nhan_sua_bao_cao.csv", index=False)

# 2) train đầy đủ đã áp nhãn sửa
y = train[COLS].to_numpy(int).copy()
n = apply_relabel(y, train["id"].tolist(), fixes)
out = train.copy()
out[COLS] = y
out.to_csv(DATA_DIR / "train_nhan_sua.csv", index=False)
n_nhac = int((out[COLS].to_numpy() != train[COLS].to_numpy()).sum()) - len(b)

print(f"data/nhan_sua_bao_cao.csv : {len(b)} ô đổi thật trên {b.id.nunique()} review "
      f"(0→1: {(b.y_moi == 1).sum()}, 1→0: {(b.y_moi == 0).sum()}; theo đề xuất Claude {(b.theo_claude == 'có').sum()})")
print(f"data/train_nhan_sua.csv   : {len(out)} dòng × {out.shape[1]} cột, khác train.csv ở {len(b) + n_nhac} ô "
      f"({len(b)} ô bạn sửa + {n_nhac} ô nhac tự bật theo luật nhac = max(nhac, khen, che))")
print("\nSố ô đổi theo nhãn:")
print(b.groupby("cot").size().sort_values(ascending=False).to_string())

# 3) chỉ các ô user quyết KHÁC đề xuất Claude (bỏ các ô user đồng ý, kể cả gõ tay trùng đề xuất)
#    quyết định cuối của user = y_moi nếu có, không thì giữ y_goc (Enter = giữ nguyên)
xem = pd.read_csv(DATA_DIR / "nhan_sua.csv", dtype={"ghi_chu": str})
xem = xem.merge(dx[["id", "cot", "de_xuat"]], on=["id", "cot"], how="left")
xem = xem[xem.de_xuat.isin(["0", "1"])].copy()
xem["y_goc"] = [int(goc.loc[i, c]) for i, c in zip(xem.id, xem.cot)]
xem["y_cuoi"] = [int(v) if pd.notna(v) else g for v, g in zip(xem.y_moi, xem.y_goc)]
k = xem[xem.y_cuoi.astype(str) != xem.de_xuat].copy()
k["ket_qua"] = ["giữ nguyên gốc" if c == g else "đổi khác đề xuất" for c, g in zip(k.y_cuoi, k.y_goc)]
k = k.rename(columns={"de_xuat": "de_xuat_claude", "y_cuoi": "y_user"})[
    ["id", "cot", "y_goc", "de_xuat_claude", "y_user", "ket_qua", "ghi_chu"]].sort_values(["cot", "id"])
k.to_csv(DATA_DIR / "nhan_sua_tu_quyet.csv", index=False)
print(f"\ndata/nhan_sua_tu_quyet.csv: {len(k)} ô bạn quyết KHÁC đề xuất Claude "
      f"(giữ nguyên gốc: {(k.ket_qua == 'giữ nguyên gốc').sum()}, đổi khác đề xuất: {(k.ket_qua == 'đổi khác đề xuất').sum()}); "
      f"{len(xem) - len(k)} ô bạn đồng ý đã bỏ ra")
