# -*- coding: utf-8 -*-
"""
CODEBASE CHẤM BÀI ABSA
Đọc CSV đánh giá (cột id, text) -> chạy qua model trong file pickle -> ghi CSV gồm id và 21 nhãn 0/1.

CÁCH DÙNG
  - Đổi tên thành <tên nhóm>.py, để cùng thư mục với <tên nhóm>.pkl (ví dụ KPW1.10.py và KPW1.10.pkl).
  - PHẦN A: cách lưu model ra pickle. PHẦN B: sinh viên viết. PHẦN C: không sửa.

LỆNH CHẠY
    python KPW1.10.py dau_vao.csv ket_qua.csv
    python KPW1.10.py test_blind.csv ket_qua.csv --doi-chieu submission.csv     (so với file đã nộp, cần khớp từ 99,5%)

YÊU CẦU
  - Chạy được với số dòng và id bất kỳ, không cần Internet, trên máy chỉ có CPU.
  - Chỉ dùng đường dẫn tương đối. Mọi bước tiền xử lý, ngưỡng, gộp model, hậu xử lý phải nằm trong file này.
  - Nhãn do model trong pickle sinh ra: không gọi API/LLM, không tra nhãn theo id hay nội dung văn bản.
"""
import argparse
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd

ASPECTS = ["nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi"]
COLS = [f"{a}_{s}" for a in ASPECTS for s in ("nhac", "khen", "che")]      # 21 cột nhãn, đúng thứ tự train.csv


# ======================================================================================================
# PHẦN A. LƯU MODEL RA PICKLE (chép vào notebook huấn luyện, chọn một trong hai cách)
#
# Không pickle object của class tự định nghĩa trong notebook: máy khác sẽ không nạp được. Chỉ lưu dict gồm kiểu dữ liệu
# chuẩn, model scikit-learn, hoặc nội dung thư mục model như dưới đây. Model tự định nghĩa bằng PyTorch: lưu state_dict
# ({k: v.cpu() for k, v in model.state_dict().items()}) và viết lại class model trong PHẦN B.
#
# Cách 1 - scikit-learn (TF-IDF + hồi quy logistic/SVM...):
#     goi = {"vec": vectorizer, "models": [clf_0, ..., clf_20], "nguong": [0.5] * 21}   # 21 model theo thứ tự COLS; LinearSVC: [0.0] * 21
#     with open("KPW1.10.pkl", "wb") as f: pickle.dump(goi, f)
#
# Cách 2 - Hugging Face (PhoBERT, ViSoBERT...), AutoModelForSequenceClassification với num_labels=21:
#     model.save_pretrained("tam"); tokenizer.save_pretrained("tam")
#     goi = {"thu_muc": {p.name: p.read_bytes() for p in Path("tam").iterdir() if p.is_file()},
#            "max_len": 256, "nguong": [0.5] * 21}
#     with open("KPW1.10.pkl", "wb") as f: pickle.dump(goi, f)
# ======================================================================================================


# ======================================================================================================
# PHẦN B. SINH VIÊN VIẾT (ví dụ dưới đây chạy được với cả hai cách lưu ở PHẦN A; sửa lại theo model của nhóm)
# ======================================================================================================
TEN_NHOM = "KPWX.Y"
THANH_VIEN = ["Họ tên - Mã SV", "Họ tên - Mã SV"]
THU_VIEN = "python==3.x.x scikit-learn==x.x.x torch==x.x.x transformers==x.x.x"      # đúng phiên bản đã dùng


def tien_xu_ly(text):
    """Tiền xử lý MỘT đánh giá, giống hệt lúc huấn luyện (chữ thường, từ viết tắt, tách từ...). Trả về chuỗi."""
    return " ".join(text.split())


def nap_model(duong_dan_pkl):
    """Đọc pickle và trả về model sẵn sàng dự đoán."""
    with open(duong_dan_pkl, "rb") as f:
        goi = pickle.load(f)
    if "thu_muc" in goi:                                   # Cách 2: Hugging Face
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tam:
            for ten, noi_dung in goi.pop("thu_muc").items():
                (Path(tam) / ten).write_bytes(noi_dung)
            goi["tokenizer"] = AutoTokenizer.from_pretrained(tam)
            goi["model"] = AutoModelForSequenceClassification.from_pretrained(tam)
            goi["thiet_bi"] = "cuda" if torch.cuda.is_available() else "cpu"
            goi["model"] = goi["model"].to(goi["thiet_bi"]).float().eval()
    return goi


def du_doan(goi, texts):
    """texts: danh sách chuỗi đã tiền xử lý (có thể có chuỗi rỗng). Trả về mảng 0/1 cỡ (len(texts), 21) theo thứ tự COLS.

    Nếu model chỉ dự đoán 14 nhãn khen/chê: để cột nhac = 0, PHẦN C tự đặt nhac = 1 khi có khen hoặc chê.
    """
    nguong = np.array(goi["nguong"])
    if "vec" in goi:                                       # Cách 1: scikit-learn
        X = goi["vec"].transform(texts)
        # LinearSVC không có predict_proba: dùng decision_function, khi đó lưu "nguong": [0.0] * 21
        xac_suat = np.stack([m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)
                             for m in goi["models"]], axis=1)
    else:                                                  # Cách 2: Hugging Face
        import torch
        ra = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                lo = goi["tokenizer"](texts[i:i + 32], padding=True, truncation=True,
                                      max_length=goi["max_len"], return_tensors="pt").to(goi["thiet_bi"])
                ra.append(torch.sigmoid(goi["model"](**lo).logits).cpu().numpy())
        xac_suat = np.concatenate(ra)
    return (xac_suat >= nguong).astype(int)


# ======================================================================================================
# PHẦN C. KHÔNG SỬA
# ======================================================================================================
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="CSV có cột id, text")
    ap.add_argument("output", help="CSV kết quả: id + 21 nhãn 0/1")
    ap.add_argument("--pkl", default=str(Path(__file__).resolve().with_suffix(".pkl")), help="mặc định: cùng tên với file .py")
    ap.add_argument("--doi-chieu", help="submission.csv đã nộp: in tỷ lệ ô nhãn khớp")
    a = ap.parse_args()

    print(f"Nhóm {TEN_NHOM}: {', '.join(THANH_VIEN)}\nThư viện: {THU_VIEN}")
    df = pd.read_csv(a.input, encoding="utf-8-sig", dtype={"id": str}, keep_default_na=False)
    thieu = {"id", "text"} - set(df.columns)
    if thieu:
        sys.exit(f"LỖI: file đầu vào thiếu cột {sorted(thieu)}")
    if df["id"].duplicated().any():
        sys.exit("LỖI: file đầu vào có id trùng")

    t0 = time.time()
    model = nap_model(a.pkl)
    t1 = time.time()
    y = np.asarray(du_doan(model, [tien_xu_ly(str(t)) for t in df["text"]]))
    t2 = time.time()

    if y.shape != (len(df), len(COLS)):
        sys.exit(f"LỖI: du_doan phải trả về mảng ({len(df)}, {len(COLS)}), đang là {y.shape}")
    if not np.isin(y, (0, 1)).all():
        sys.exit("LỖI: nhãn phải là 0 hoặc 1")
    y = y.astype(int).reshape(-1, 7, 3)
    y[..., 0] = np.maximum(y[..., 0], y[..., 1:].max(axis=-1))             # khen/chê = 1 thì nhac = 1
    kq = pd.DataFrame(y.reshape(-1, len(COLS)), columns=COLS)
    kq.insert(0, "id", df["id"].values)
    kq.to_csv(a.output, index=False)
    print(f"Đã ghi {a.output}: {len(kq)} dòng | nạp model {t1 - t0:.1f} giây, dự đoán {t2 - t1:.1f} giây")

    if a.doi_chieu:
        s = pd.read_csv(a.doi_chieu, dtype={"id": str}, encoding="utf-8-sig").set_index("id")
        if set(s.index) != set(kq["id"]) or len(s) != len(kq):
            sys.exit("LỖI: id của file đối chiếu không trùng với file đầu vào")
        z = s.loc[kq["id"], COLS].to_numpy(int).reshape(-1, 7, 3)
        z[..., 0] = np.maximum(z[..., 0], z[..., 1:].max(axis=-1))
        k = float((z == y).mean())
        print(f"Khớp {k:.2%} ô nhãn với {a.doi_chieu} -> {'ĐẠT' if k >= 0.995 else 'CHƯA ĐẠT (cần từ 99,5%)'}")


if __name__ == "__main__":
    main()
