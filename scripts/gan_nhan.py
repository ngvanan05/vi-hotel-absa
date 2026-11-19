"""Công cụ gán lại nhãn R1 — USER TỰ CHẠY trong terminal (in text review, Claude không được chạy/đọc).

Duyệt từng ô trong data/nhan_nghi_ngo.csv (đã sắp theo độ đáng ngờ), hiện review + nhãn hiện tại,
user gõ 0/1/Enter. Kết quả ghi liên tục vào data/nhan_sua.csv — dừng (q hoặc Ctrl+C) rồi chạy lại
sẽ tiếp đúng chỗ cũ (các ô đã xem, kể cả ô bỏ qua, không hỏi lại; --lai để hỏi lại ô đã bỏ qua).

Dùng:  python scripts/gan_nhan.py --chi-sua   # CHỈ các ô Claude đề xuất sửa (~216 ô) — làm cái này trước
       python scripts/gan_nhan.py             # tất cả, ô có đề xuất sửa xếp lên đầu
       python scripts/gan_nhan.py --chi-sua --nhan tien_nghi   # chỉ một cụm khía cạnh
       python scripts/gan_nhan.py --lai       # hỏi lại cả các ô đã bỏ qua

Phím:  d = đồng ý với đề xuất của Claude (nhanh nhất) · 1 = nhãn đúng là 1 · 0 = nhãn đúng là 0
       Enter = lưỡng lự, giữ nguyên nhãn gốc · q = thoát (đã lưu)
       g <ghi chú> = như Enter nhưng kèm ghi chú · 1g/0g <ghi chú> = gán kèm ghi chú

Nếu có data/nhan_sua_de_xuat.csv (Claude đề xuất theo ngoại lệ 15/11, scripts/build_de_xuat.py),
mỗi ô hiện thêm dòng "Claude:" với đề xuất + lý do. Quyết định cuối luôn là của bạn.
"""
import argparse
import sys
import textwrap
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, DATA_DIR  # noqa: E402

NGHI_NGO, SUA = DATA_DIR / "nhan_nghi_ngo.csv", DATA_DIR / "nhan_sua.csv"
DE_XUAT = DATA_DIR / "nhan_sua_de_xuat.csv"

ap = argparse.ArgumentParser()
ap.add_argument("--nhan", help="chỉ duyệt nhãn bắt đầu bằng chuỗi này, vd tien_nghi_che hoặc cả cụm tien_nghi")
ap.add_argument("--lai", action="store_true", help="hỏi lại cả các ô đã bỏ qua (y_moi trống)")
ap.add_argument("--chi-sua", action="store_true", help="chỉ duyệt các ô Claude đề xuất SỬA (bỏ các ô đề xuất giữ nguyên)")
args = ap.parse_args()

train = pd.read_csv(DATA_DIR / "train.csv").set_index("id")
todo = pd.read_csv(NGHI_NGO)
if args.nhan:
    todo = todo[todo["cot"].str.startswith(args.nhan)]

dx = {}
if DE_XUAT.exists():
    for _, r in pd.read_csv(DE_XUAT, dtype={"de_xuat": str}).iterrows():
        dx[(r["id"], r["cot"])] = (r["de_xuat"] if pd.notna(r["de_xuat"]) else "", r.get("ly_do", ""))

done = pd.DataFrame(columns=["id", "cot", "y_moi", "ghi_chu"])
if SUA.exists():
    done = pd.read_csv(SUA, dtype={"ghi_chu": str})
seen = set(zip(done["id"], done["cot"])) if not args.lai else \
    set(zip(done.dropna(subset=["y_moi"])["id"], done.dropna(subset=["y_moi"])["cot"]))
rows = [r for _, r in todo.iterrows() if (r["id"], r["cot"]) not in seen]
if args.chi_sua:  # chỉ giữ ô Claude đề xuất sửa (ô đề xuất "giữ nguyên" không cần người xem)
    rows = [r for r in rows if dx.get((r["id"], r["cot"]), ("", ""))[0] in ("0", "1")]
else:  # ô có đề xuất sửa xếp lên đầu, ô đề xuất giữ/không có đề xuất xuống sau
    rows.sort(key=lambda r: 0 if dx.get((r["id"], r["cot"]), ("", ""))[0] in ("0", "1") else 1)
n_done = len(done.dropna(subset=["y_moi"]))
print(f"Còn {len(rows)} ô cần xem (đã quyết {n_done}, đã bỏ qua {len(done) - n_done}).")
print("Phím: d=đồng ý đề xuất · 1 · 0 · Enter=giữ nguyên · q=thoát\n")


def save(rec):
    global done
    done = done[~((done["id"] == rec["id"]) & (done["cot"] == rec["cot"]))]
    done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
    done.to_csv(SUA, index=False)


for k, r in enumerate(rows):
    rid, cot = r["id"], r["cot"]
    y21 = train.loc[rid, COLS]
    aspect = cot.rsplit("_", 1)[0]
    cur = " ".join(f"{c.removeprefix(aspect + '_')}={y21[c]}" for c in COLS if c.startswith(aspect + "_"))
    print("─" * 100)
    print(f"[{k + 1}/{len(rows)}] {rid} · ô: {cot} (đang = {r['y_goc']}) · model: p={r['p_tb']} ({r['so_model_sai']}/6 ngược) · {r['huong']}")
    print(f"    nhãn {aspect} hiện tại: {cur}")
    khac = []  # bối cảnh: các khía cạnh khác đang được gán gì (K=khen, C=chê, ~=chỉ nhắc)
    for a in [c[: -len("_nhac")] for c in COLS if c.endswith("_nhac")]:
        if a == aspect:
            continue
        n, kh, ch = (int(y21[f"{a}_{s}"]) for s in ("nhac", "khen", "che"))
        if n or kh or ch:
            khac.append(a + ":" + ("K" if kh else "") + ("C" if ch else "") + ("~" if n and not kh and not ch else ""))
    print(f"    khía cạnh khác: {' '.join(khac) or '(không có)'}")
    print(textwrap.fill(str(train.loc[rid, 'text']), width=100, initial_indent="    ", subsequent_indent="    "))
    prop = dx.get((rid, cot))
    if prop:
        print(f"    Claude: {'sửa → ' + prop[0] if prop[0] else 'GIỮ NGUYÊN'} — {prop[1]}")
    try:
        ans = input(f"    {cot} đúng ra là? [1/0/d/Enter/g/q] ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nĐã lưu, thoát.")
        break
    if ans.lower() == "q":
        print("Đã lưu, thoát.")
        break
    note = ""
    if " " in ans:
        ans, note = ans.split(" ", 1)
    if ans.lower() == "d" and prop:  # đồng ý với đề xuất của Claude
        ans, note = (prop[0] or ""), "theo đề xuất Claude"
        if not ans:  # đề xuất giữ nguyên
            save({"id": rid, "cot": cot, "y_moi": "", "ghi_chu": note})
            continue
    if ans in ("1", "0", "1g", "0g"):
        save({"id": rid, "cot": cot, "y_moi": int(ans[0]), "ghi_chu": note})
    else:  # Enter hoặc g: lưỡng lự, giữ nguyên nhãn gốc nhưng đánh dấu đã xem
        save({"id": rid, "cot": cot, "y_moi": "", "ghi_chu": note})

n_done = len(done.dropna(subset=["y_moi"]) if len(done) else done)
print(f"\n{SUA}: {n_done} ô đã quyết / {len(done)} ô đã xem. Train dùng được ngay (dòng y_moi trống được bỏ qua).")
