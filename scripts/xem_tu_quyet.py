"""Xem lại các ô bạn quyết KHÁC đề xuất của Claude — USER TỰ CHẠY (in text review, Claude không chạy/đọc).

Đọc data/nhan_sua_tu_quyet.csv (sinh bởi scripts/xuat_nhan_sua.py) rồi in từng ô kèm review,
nhãn gốc, đề xuất + lý do của Claude và quyết định của bạn. Chỉ đọc, không sửa file nào.

Dùng:  python scripts/xem_tu_quyet.py              # cả 24 ô
       python scripts/xem_tu_quyet.py --nhan phong # chỉ một cụm khía cạnh
       python scripts/xem_tu_quyet.py | less       # cuộn từng trang (q để thoát)
Muốn đổi lại quyết định: python scripts/gan_nhan.py --lai --nhan <cot> (hoặc sửa tay data/nhan_sua.csv).
"""
import argparse
import sys
import textwrap
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, DATA_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--nhan", help="chỉ xem nhãn bắt đầu bằng chuỗi này, vd phong hoặc tien_nghi_khen")
args = ap.parse_args()

f = DATA_DIR / "nhan_sua_tu_quyet.csv"
if not f.exists():
    sys.exit("Chưa có data/nhan_sua_tu_quyet.csv — chạy trước: python scripts/xuat_nhan_sua.py")
k = pd.read_csv(f, dtype={"de_xuat_claude": str, "ghi_chu": str})
if args.nhan:
    k = k[k.cot.str.startswith(args.nhan)]
train = pd.read_csv(DATA_DIR / "train.csv").set_index("id")
ly_do = {}
dx = DATA_DIR / "nhan_sua_de_xuat.csv"
if dx.exists():
    for _, r in pd.read_csv(dx, dtype={"de_xuat": str}).iterrows():
        ly_do[(r["id"], r["cot"])] = r.get("ly_do", "")

aspects = [c[: -len("_nhac")] for c in COLS if c.endswith("_nhac")]
print(f"{len(k)} ô bạn quyết khác đề xuất Claude\n")
for n, r in enumerate(k.itertuples(index=False), 1):
    y = train.loc[r.id]
    nhan = []
    for a in aspects:
        nh, kh, ch = (int(y[f"{a}_{s}"]) for s in ("nhac", "khen", "che"))
        if nh or kh or ch:
            nhan.append(a + ":" + ("K" if kh else "") + ("C" if ch else "") + ("~" if nh and not kh and not ch else ""))
    print("─" * 100)
    print(f"[{n}/{len(k)}] {r.id} · ô: {r.cot} · {r.ket_qua}")
    print(f"    gốc = {r.y_goc} · Claude đề xuất = {r.de_xuat_claude} · BẠN QUYẾT = {r.y_user}")
    print(f"    lý do Claude: {ly_do.get((r.id, r.cot), '')}")
    if isinstance(r.ghi_chu, str) and r.ghi_chu.strip():
        print(f"    ghi chú của bạn: {r.ghi_chu}")
    print(f"    nhãn gốc cả review: {' '.join(nhan) or '(không khía cạnh)'}  (K=khen C=chê ~=chỉ nhắc)")
    print(textwrap.fill(str(y["text"]), width=100, initial_indent="    ", subsequent_indent="    "))
print("─" * 100)
