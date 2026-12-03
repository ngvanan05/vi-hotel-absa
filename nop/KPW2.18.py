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
# PHẦN B. SINH VIÊN VIẾT
# ======================================================================================================
TEN_NHOM = "KPW2.18"
THANH_VIEN = ["Trần Thị Anh Xuân - 231124029244", "Nguyễn Văn An - 231121514101", "Huỳnh Bá Thức - 241124029240"]
THU_VIEN = ("python==3.13 torch==2.11.0 torchvision==0.26.0 transformers==5.20.2 peft==0.22.0 bitsandbytes==0.50.2 accelerate==1.15.0 "
            "safetensors==0.8.0 huggingface_hub==1.33.0 numpy==2.1.3 pandas==2.3.3")

# MÔ HÌNH: Qwen3.5-9B-Base fine-tune QLoRA (nạp 4-bit NF4, LoRA r=32 trên mọi lớp chiếu + đầu phân loại 21 nhãn),
#   5 fold x 4 seed = 20 adapter. P = trung bình xác suất sigmoid của 20 adapter; nhãn = 1 khi P >= ngưỡng riêng của
#   cột (21 ngưỡng chọn trên OOF 5 fold); PHẦN C đặt nhac = max(nhac, khen, chê).
#   Mô hình gốc Qwen/Qwen3.5-9B-Base tải từ Hugging Face lúc chạy (cần GPU, Internet). Pickle chỉ chứa adapter LoRA,
#   ngưỡng và cấu hình (prompt, độ dài tối đa).
#
# ĐỊNH DẠNG KPW2.18.pkl: MỘT file gồm nhiều bản ghi pickle nối tiếp (pickle.dump gọi nhiều lần vào cùng file).
#   Bản ghi 1: dict cấu hình (nhỏ). Các bản ghi sau: (tên_file, bytes) cho từng file adapter.
#   nap_model đọc bản ghi cấu hình và lập chỉ mục vị trí từng bản ghi; khi cần adapter nào mới nhảy tới đó và
#   pickle.load đúng bản ghi ấy, nên RAM chỉ cần cỡ một adapter (~321 MB) dù tổng ~6,4 GB.
#   Cách lưu: scripts/build_pkl.py trong mã nguồn của nhóm.
import gc
import re
import shutil
import struct
import unicodedata

N_COT = 21


def chuan_hoa(s):
    """Giống absa_utils.normalize_text lúc huấn luyện: NFC unicode, gộp khoảng trắng; giữ dấu và chữ hoa."""
    s = unicodedata.normalize("NFC", str(s))
    return re.sub(r"\s+", " ", s).strip()


def tien_xu_ly(text):
    return chuan_hoa(text)


def nap_model(duong_dan_pkl):
    """Đọc bản ghi cấu hình; lập chỉ mục vị trí các bản ghi (tên, bytes) phía sau mà chưa nạp dữ liệu lớn."""
    chi_muc = {}
    with open(duong_dan_pkl, "rb") as f:
        goi = pickle.load(f)                                   # bản ghi 1: cấu hình
        for _ in range(goi["so_ban_ghi"]):
            vi_tri = f.tell()
            # khuôn bản ghi: PROTO 5 | BINUNICODE tên | BINBYTES8 độ_dài dữ_liệu | TUPLE2 | STOP
            if f.read(3) != b"\x80\x05X":
                raise ValueError("KPW2.18.pkl hỏng hoặc tải về chưa đủ")
            ten = f.read(struct.unpack("<I", f.read(4))[0]).decode("utf-8")
            if f.read(1) != b"\x8e":
                raise ValueError("KPW2.18.pkl hỏng hoặc tải về chưa đủ")
            f.seek(struct.unpack("<Q", f.read(8))[0] + 2, 1)     # bỏ qua dữ liệu + TUPLE2 + STOP
            chi_muc[ten] = vi_tri
        if f.tell() != os.path.getsize(duong_dan_pkl):         # cụt (tải chưa hết) hoặc có dữ liệu thừa
            raise ValueError("KPW2.18.pkl hỏng hoặc tải về chưa đủ: kích thước không khớp")
    goi["pkl"], goi["chi_muc"] = str(duong_dan_pkl), chi_muc
    return goi


def _doc(goi, ten):
    """pickle.load đúng một bản ghi (tên, bytes)."""
    with open(goi["pkl"], "rb") as f:
        f.seek(goi["chi_muc"][ten])
        t, b = pickle.load(f)
    if t != ten:
        raise ValueError(f"chỉ mục sai: {ten}")
    return b


def _ra_thu_muc(goi, tien_to, thu_muc):
    """Ghi các file của một adapter (tên bắt đầu bằng tien_to/) ra thu_muc để PEFT nạp."""
    Path(thu_muc).mkdir(parents=True, exist_ok=True)
    for ten in goi["chi_muc"]:
        if ten.startswith(tien_to + "/"):
            (Path(thu_muc) / ten[len(tien_to) + 1:]).write_bytes(_doc(goi, ten))
    return str(thu_muc)


def _ma_hoa(tok, text, prompt, max_len):
    """Như lúc huấn luyện: prompt -> token; review dài giữ 60% đầu + 40% cuối; thêm eos làm token cuối."""
    ids = tok(prompt.format(text=chuan_hoa(text)), add_special_tokens=True, truncation=False)["input_ids"]
    if len(ids) > max_len:
        h = int(max_len * 0.6)
        ids = ids[:h] + ids[-(max_len - h):]
    if tok.eos_token_id is not None and tok.eos_token_id != tok.pad_token_id and ids[-1] != tok.eos_token_id:
        ids = ids + [tok.eos_token_id]
    return ids


def _xac_suat(model, ids, pad_id, bs=8):
    """Sigmoid của 21 logit; gom batch theo độ dài để giảm padding (padding bên phải)."""
    import torch
    out = np.zeros((len(ids), N_COT), np.float32)
    thu_tu = np.argsort([len(x) for x in ids], kind="stable")
    model.eval()
    with torch.no_grad():
        for i in range(0, len(thu_tu), bs):
            idx = thu_tu[i:i + bs]
            L = max(len(ids[j]) for j in idx)
            x = torch.full((len(idx), L), pad_id, dtype=torch.long)
            m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                x[r, :len(ids[j])] = torch.tensor(ids[j])
                m[r, :len(ids[j])] = 1
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lg = model(input_ids=x.cuda(), attention_mask=m.cuda()).logits
            out[idx] = torch.sigmoid(lg.float()).cpu().numpy()
    return out


def du_doan(goi, texts):
    os.environ["HF_HUB_OFFLINE"] = "0"                       # mô hình gốc phải tải được từ Hugging Face
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Mô hình Qwen3.5-9B cần GPU. Trên Colab: Runtime > Change runtime type > T4 GPU.")
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, AutoModelForSequenceClassification
    from peft import PeftModel, prepare_model_for_kbit_training
    goc = goi["qwen_goc"]
    tok = AutoTokenizer.from_pretrained(goc)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    Lop = AutoModelForSequenceClassification
    if AutoConfig.from_pretrained(goc).model_type == "qwen3_5":   # đa phương thức: chỉ nạp phần văn bản
        from transformers import Qwen3_5TextForSequenceClassification as Lop
    q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.float16)
    base = Lop.from_pretrained(goc, quantization_config=q4, torch_dtype=torch.float16, device_map={"": 0},
                               num_labels=N_COT, problem_type="multi_label_classification")
    # Giống lúc huấn luyện (QLoRA): tham số không lượng tử hóa ở fp32, bảng embedding fp16, LoRA + đầu score fp32.
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    base.get_input_embeddings().weight.data = base.get_input_embeddings().weight.data.half()
    base.config.pad_token_id = tok.pad_token_id
    ids = [_ma_hoa(tok, t, goi["prompt"], goi["max_len"]) for t in texts]
    tam, model, truoc, P = Path(tempfile.mkdtemp(prefix="kpw218_")), None, None, []
    for i, ten in enumerate(goi["adapter"]):
        t0, a = time.time(), f"a{i}"
        thu_muc = _ra_thu_muc(goi, ten, tam / a)            # chỉ 1 adapter trên đĩa mỗi lúc
        if model is None:
            model = PeftModel.from_pretrained(base, thu_muc, adapter_name=a)
        else:
            model.load_adapter(thu_muc, adapter_name=a)
        shutil.rmtree(thu_muc, ignore_errors=True)
        model.set_adapter(a)
        if truoc is not None:                                 # giữ tối đa 2 adapter trên GPU
            try:
                model.delete_adapter(truoc)
            except Exception as e:
                print(f"  (không xóa được adapter cũ: {e})", flush=True)
        for n, p in model.named_parameters():
            if f".{a}." in n and p.dtype != torch.float32:
                p.data = p.data.float()
        P.append(_xac_suat(model, ids, tok.pad_token_id))
        truoc = a
        print(f"  adapter {i + 1}/{len(goi['adapter'])} {ten}: {time.time() - t0:.0f} giây", flush=True)
    del model, base
    shutil.rmtree(tam, ignore_errors=True)
    gc.collect(); torch.cuda.empty_cache()
    P = np.mean(P, 0)
    if os.environ.get("KPW_LUU_XAC_SUAT"):                    # tùy chọn: lưu xác suất để đối chiếu
        np.save(os.environ["KPW_LUU_XAC_SUAT"], P)
    return (P >= np.asarray(goi["nguong"], dtype=np.float32)).astype(int)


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
