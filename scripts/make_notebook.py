"""Dựng submission.ipynb (chưa chạy). Chạy: python scripts/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace submission.ipynb"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ABSA review khách sạn tiếng Việt — nhóm KPW2.18 (trên trang chấm: KPW2-NHOM18)

Học phần Khai phá dữ liệu Web (ELC3009). Thành viên: Nguyễn Văn An (nhóm trưởng), Huỳnh Bá Thức, Trần Thị Anh Xuân.

**Bài toán:** mỗi review → 21 nhãn 0/1 (7 khía cạnh × nhắc/khen/chê). **Điểm:** ABSA-F1 = trung bình F1 của 14 nhãn khen/chê.

**Bản nộp đại diện:** lần nộp #92 (`submissions/v21z_07_splice_oof`), ABSA-F1 công khai 0,9567.

**Cờ `TRAIN`:**
- `TRAIN = False` (mặc định): dùng xác suất đã lưu của các mô hình (OOF trên train và trên test) → tính mọi bảng báo cáo
  → dựng lại `submission.csv` và đối chiếu với file đã nộp (~10–15 phút CPU).
- `TRAIN = True`: in toàn bộ lệnh train lại từ `train.csv` (≈175 giờ GPU T4) và suy luận lại từ weights — xem `HUONG_DAN.md`.

**Về LLM:** nhóm dùng mô hình mã nguồn mở Qwen3-8B-Base và Qwen3.5-9B-Base (≤ 9B tham số), **tự fine-tune** (QLoRA) trên
`train.csv` thành **bộ phân loại** (lớp phân loại 21 đầu ra trên token cuối, không sinh văn bản), chạy trên máy nhóm/Kaggle
private, **không gọi API**. Cách dùng này được giảng viên cho phép (23/11/2026). Không có nhãn test nào do LLM/API/người gán;
văn bản test không được đưa cho trợ lý AI (Claude, ChatGPT…).
""")
code("""
TRAIN = False
import os, sys, json, subprocess, hashlib, random
import numpy as np, pandas as pd
random.seed(42); np.random.seed(42)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 200)
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
for f in ["data/train.csv", "data/test_blind.csv", "data/folds.csv", "data/score_absa.py"]:
    assert os.path.exists(f), f"thiếu {f} — chép train.csv, test_blind.csv (giảng viên cung cấp) vào data/"
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test_blind.csv", usecols=["id"])
print(f"train: {len(tr)} dòng, {tr.shape[1]} cột | test: {len(te)} dòng (chỉ đọc cột id)")
""")
md("""
## 1. Pipeline

1. **Chia fold:** `data/folds.csv` — MultilabelStratifiedKFold 5 fold, seed 42, phân tầng theo 14 nhãn khen/chê.
   Các LLM của Thức dùng cách chia riêng `llm_thuc/v19/folds.csv` (cùng thuật toán); mọi dự đoán OOF đều out-of-fold trung thực.
2. **Mô hình nền** (train 5 fold, lưu xác suất OOF trên train và xác suất trên test):
   - Encoder: PhoBERT-base, XLM-R-large với đầu *label-attention* (mỗi nhãn một vector truy vấn), một số có tách mệnh đề, dữ liệu thêm.
     12 mô hình → **bản 21** (trung bình logit chuẩn hóa).
   - LLM: Qwen3-8B-Base (5 lần chạy × 5 fold), Qwen3.5-9B-Base (4 seed × 5 fold), XLM-R-large LA (2 seed) → **v19**.
3. **Ghép xác suất:** v21 = 0,5·v19 + 0,5·bản 21 (và các biến thể trọng số, ngưỡng).
4. **Ngưỡng:** riêng từng nhãn, quét 0,05–0,95 bước 0,01 trên OOF, lấy trung vị các ngưỡng gần tối ưu. Luật `nhac = max(nhac, khen, che)`.
5. **Bản nộp:** chọn cột từng nhãn trong vài cấu hình ghép (`scripts/reproduce_chain.py`) → `submission.csv`.

Mọi điểm "OOF" bên dưới: 4.688 dòng train, ngưỡng chọn **lồng** theo `data/folds.csv` (học trên 4 fold, áp vào fold còn lại) —
cùng một validation cho mọi mô hình.
""")
md("## 2. Dữ liệu thêm do LLM tạo (du_lieu_them*.csv)")
code("""
them = {
 "data/du_lieu_them.csv": ("Câu viết lại (paraphrase) review train, v1", "6 encoder trong bản 21", "data/aug/prompt.md"),
 "data/du_lieu_them_v12.csv": ("Câu viết lại v12 (2 bản/review)", "XLM-R aug12, Qwen3.5 + câu viết lại", "data/aug/prompt_v2.md"),
 "data/du_lieu_them_tonghop_abd.csv": ("Review tổng hợp cho nhãn yếu", "4 XLM-R synthABD", "docs/prompt_tong_hop.md"),
 "data/du_lieu_them_bang_chung.csv": ("Đoạn bằng chứng cho nhãn khen/chê có sẵn (nhãn giữ nguyên)", "3 mô hình tách mệnh đề", "docs/prompt_bang_chung.md"),
}
rows = []
for f, (mo_ta, dung_cho, prompt) in them.items():
    d = pd.read_csv(f); rows.append({"file": f, "số dòng": len(d), "nội dung": mo_ta, "mô hình dùng": dung_cho, "prompt": prompt})
display(pd.DataFrame(rows))
print("Công cụ: Claude Sonnet (Anthropic), chỉ đọc review TRAIN; bỏ 11 review có thông tin nhận dạng; KHÔNG dùng văn bản test.")
print("Câu viết lại mang fold của câu gốc và chỉ dùng khi câu gốc nằm ở phần train của fold (không rò rỉ sang validation).")
""")
code("""
for f, (_, _, prompt) in them.items():
    print("=" * 30, prompt, "=" * 30); print(open(prompt, encoding="utf-8").read()[:4000])
""")
code("""
# Hiệu quả dữ liệu thêm: cùng kiến trúc, có / không dữ liệu thêm (OOF, cùng validation)
import bao_cao as B
cap = [("PhoBERT LA", "phobert_la_e10", "phobert_la_e10_aug", "du_lieu_them.csv"),
       ("XLM-R-large LA e15", "xlmr_large_la_e15", "xlmr_large_la_e15_aug", "du_lieu_them.csv"),
       ("XLM-R-large LA e15 + aug", "xlmr_large_la_e15_aug", "xlmr_large_la_e15_aug_synthABD_w", "+ du_lieu_them_tonghop_abd.csv")]
rows = []
for ten, a, b, du_lieu in cap:
    fa, fb = (B.tom_tat(B.nested(B.run_oof(x)), 100)["ABSA-F1"] for x in (a, b))
    rows.append({"mô hình": ten, "dữ liệu thêm": du_lieu, "không thêm": round(fa, 4), "có thêm": round(fb, 4), "chênh": round(fb - fa, 4)})
fa = B.tom_tat(B.nested(B.llm_group(["qwen35_9b_v2s4"])), 100)["ABSA-F1"]; fb = B.tom_tat(B.nested(B.llm_group(["qwen35_9b_aug"])), 100)["ABSA-F1"]
rows.append({"mô hình": "Qwen3.5-9B (seed 314)", "dữ liệu thêm": "du_lieu_them_v12.csv", "không thêm": round(fa, 4), "có thêm": round(fb, 4), "chênh": round(fb - fa, 4)})
display(pd.DataFrame(rows))
""")
md("""
Nhận xét: câu viết lại giúp rõ ở encoder (PhoBERT, XLM-R) và ở từng LLM riêng lẻ; khi đã ghép nhiều mô hình, phần tăng thêm nhỏ
(ensemble đã bù phần lớn), nên bản nộp chỉ dùng các mô hình có dữ liệu thêm ở mức đã đo được là có lợi.
""")
md("## 3. So sánh mô hình (cùng validation: OOF 4.688 dòng, ngưỡng lồng theo data/folds.csv)")
code("""
bang = B.bang_so_sanh(n_boot=300)
gio = {"TF-IDF + LogisticRegression": "43 s CPU", "TF-IDF + LinearSVC": "19 s CPU", "PhoBERT-base + label-attention": "~26 phút GPU",
       "ViSoBERT + label-attention + câu viết lại": "~1 giờ GPU", "XLM-R-large + label-attention": "~1,5 giờ T4",
       "Bản 21: ensemble 12 encoder (PhoBERT, XLM-R)": "~27 giờ T4", "XLM-R-large LA, FGM (Thức, 2 seed)": "~9 giờ T4",
       "Qwen3-8B QLoRA (25 adapter)": "~49 giờ T4", "Qwen3.5-9B QLoRA (20 adapter)": "~38 giờ T4",
       "v19: 0,2·Qwen3 + 0,65·Qwen3.5 + 0,15·XLM-R": "~96 giờ T4", "v21: 0,5·v19 + 0,5·bản 21": "~123 giờ T4",
       "Bản đại diện #92 (ghép cột 8 nguồn)": "~175 giờ T4"}
bang["Thời gian train"] = bang["Mô hình / hướng"].map(gio)
display(bang)
""")
md("## 4. Chỉ số độ tin cậy của bản đại diện (OOF, bộ chấm data/score_absa.py)")
code("""
p_dd = B.oof_dai_dien()
B.ghi_oof_csv(p_dd, "oof_dai_dien.csv")
r = subprocess.run([sys.executable, "data/score_absa.py", "data/train.csv", "oof_dai_dien.csv", "--train", "data/train.csv",
                    "--boot", "1000", "--json", "chi_so_oof.json"], capture_output=True, text=True)
print(r.stdout[-6000:])
""")
md("## 5. F1 theo khía cạnh và khía cạnh khó nhất")
code("""
kc = B.bang_khia_canh(p_dd); display(kc)
print("Khía cạnh khó nhất:", kc.iloc[0]["Khía cạnh"], "| nhãn yếu nhất:",
      min(((c, B.f1s(B.Y, p_dd)[0][i]) for i, c in enumerate(B.COLS) if not c.endswith("_nhac")), key=lambda x: x[1]))
""")
md("""
## 6. Chi phí

| | Phần cứng | Thời gian |
|---|---|---|
| Train toàn bộ mô hình góp vào bản nộp | Kaggle 2 × T4 15 GB (LLM, XLM-R-large); laptop RTX 4050 6 GB (PhoBERT, ghép) | ≈175 giờ GPU T4 (chi tiết `cau_hinh_may.md`) |
| Suy luận 732 review test | 1 × T4 | Qwen ~85–90 s / mô hình fold; XLM-R ~5–45 s; tổng ≈2–3 giờ cho mọi mô hình |
| Ghép, chọn ngưỡng, dựng submission.csv | CPU laptop | ~5 phút |

Chi phí lớn nhất là LLM (Qwen 8–9B QLoRA ~1,7–2,3 giờ/fold trên T4); đổi lại LLM tăng ABSA-F1 OOF từ 0,923 (bản 21) lên 0,931 (v21).
""")
md("## 7. Phân tích lỗi (≥ 5 ví dụ sai trên OOF)")
code("""
vd = pd.read_csv("docs/vi_du_loi.csv")
trx = tr.set_index("id"); pdd = pd.DataFrame(p_dd, columns=B.COLS, index=tr["id"])
lab = [c for c in B.COLS if not c.endswith("_nhac")]
out = []
for _, x in vd.iterrows():
    out.append({"id": x.id, "review (train)": trx.loc[x.id, "text"], "nhãn gốc": [c for c in lab if trx.loc[x.id, c] == 1],
                "dự đoán": [c for c in lab if pdd.loc[x.id, c] == 1], "nhãn xét": x.nhan, "lỗi": x.loai_loi,
                "nhóm lỗi": x.nhom_loi, "nhận xét": x.nhan_xet})
display(pd.DataFrame(out))
""")
md("""
Tổng kết lỗi: (1) **nhầm khía cạnh** nhiều nhất — phòng ↔ tiện nghi, phòng ↔ vị trí (tiếng ồn); (2) **chê ngầm / câu cụt** ở ô
"điểm trừ"; (3) **góp ý** và lời chung cho cả khách sạn; (4) **review không dấu, teencode**; (5) **nhãn train có nhiễu** ở ranh giới
(một số "báo thừa" thực ra mô hình đúng theo quy ước). Khía cạnh khó nhất: **tiện nghi** (phạm vi rộng, chồng lấn với phòng).
""")
md("## 8. Tái lập submission.csv")
code("""
if TRAIN:
    print(open("HUONG_DAN.md", encoding="utf-8").read())   # lệnh train lại / suy luận lại từ weights (chạy bằng terminal, GPU)
r = subprocess.run([sys.executable, "scripts/reproduce_best.py", "--out", "submission.csv"], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
r = subprocess.run([sys.executable, "data/score_absa.py", "--kiem-tra", "submission.csv", "data/test_blind.csv"], capture_output=True, text=True)
print(r.stdout[-1000:])
a = pd.read_csv("submission.csv"); b = pd.read_csv("submissions/v21z_07_splice_oof/submission.csv")
print("Số ô khác file đã nộp (#92):", int((a.values != b.values).sum()))
print("md5 submission.csv:", hashlib.md5(open("submission.csv", "rb").read()).hexdigest())
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "submission.ipynb")
print("Đã ghi submission.ipynb", len(C), "ô")
