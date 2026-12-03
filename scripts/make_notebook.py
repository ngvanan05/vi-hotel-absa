"""Dựng submission.ipynb (chưa chạy) cho bản nộp KPW2.18 = Qwen3.5-9B QLoRA 20 adapter (#72).
Chạy: python scripts/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace submission.ipynb"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ABSA review khách sạn tiếng Việt — nhóm KPW2.18

Học phần Khai phá dữ liệu Web (ELC3009), GV Nguyễn Thành Thủy.

| Thành viên | Mã SV |
|---|---|
| Trần Thị Anh Xuân | 231124029244 |
| Nguyễn Văn An (nhóm trưởng) | 231121514101 |
| Huỳnh Bá Thức | 241124029240 |

**Bài toán:** mỗi review → 21 nhãn 0/1 (7 khía cạnh × nhắc/khen/chê). **Điểm:** ABSA-F1 = trung bình F1 của 14 nhãn khen/chê.

**Mô hình nộp (`KPW2.18.pkl`, chạy bằng `KPW2.18.py`):** Qwen3.5-9B-Base fine-tune QLoRA thành bộ phân loại 21 nhãn,
4 seed × 5 fold = **20 adapter LoRA**; xác suất = trung bình sigmoid của 20 adapter; 21 ngưỡng chọn trên OOF.
Đúng bản nộp **#72** (ABSA-F1 công khai **0,9465**), nộp lại ở lần **#100** để là bản nộp cuối. Bản có điểm công khai cao
nhất (#92, 0,9567) ghép cột từ 8 nguồn (~115 checkpoint, ~64 GB trọng số) nên không đóng gói chạy được trên Colab T4 và phần
cao hơn chủ yếu do khớp 220 mẫu công khai — lý do chọn #72 ở mục 3.

**Huấn luyện** chạy trên Kaggle (GPU T4, notebook private của thành viên) vì máy nhóm chỉ có 6 GB VRAM. Notebook này:
hiển thị **log huấn luyện thật** của 20 lần train (mục 2), so sánh mô hình và tính chỉ số trên validation (mục 3–7), dựng lại
`submission.csv` từ xác suất đã lưu và đối chiếu file đã nộp, kèm log chạy `KPW2.18.py` trên GPU T4 (mục 9).

**Cờ `TRAIN`:** `False` (mặc định) dùng log và xác suất đã lưu (~10 phút CPU). `True`: in lệnh train lại 20 adapter
(`llm_thuc/v19/train_llm.py`, ≈35 giờ GPU T4).

**Về LLM:** Qwen3.5-9B-Base là mô hình mã nguồn mở (≤ 9B tham số), nhóm **tự fine-tune** (QLoRA) trên `train.csv` thành
**bộ phân loại** (lớp tuyến tính 21 đầu ra trên token cuối, không sinh văn bản), không gọi API. Không có nhãn test nào do
LLM/API/người gán; văn bản test không được đưa cho trợ lý AI.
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
import bao_cao as B
""")
md("""
## 1. Pipeline

1. **Chia fold:** MultilabelStratifiedKFold 5 fold, phân tầng theo nhãn. Các mô hình Qwen dùng `llm_thuc/v19/folds.csv`;
   encoder và mô hình nền dùng `data/folds.csv`. Mọi dự đoán OOF đều out-of-fold trung thực cho từng dòng.
2. **Mô hình nộp:** `Qwen/Qwen3.5-9B-Base` nạp 4-bit NF4, LoRA r=32 trên mọi lớp chiếu (attention + MLP + linear attention),
   đầu phân loại 21 nhãn (`score`) train đầy đủ, BCE, 3 epoch, đánh giá 2 lần/epoch, giữ checkpoint có ABSA-F1 validation cao
   nhất. Đầu vào: prompt "Đánh giá khách sạn: {text} / Phân loại khen/chê theo 7 khía cạnh…", tối đa 320 token (review dài giữ
   60% đầu + 40% cuối). 5 fold × 4 seed (2024, 7, 99, 314) = 20 adapter.
3. **Tiền xử lý:** chỉ chuẩn hóa NFC và gộp khoảng trắng (giữ dấu, chữ hoa, teencode, emoji — LLM tự xử lý).
4. **Ngưỡng:** riêng từng cột, quét 0,05–0,95 bước 0,01 trên OOF, lấy trung vị các ngưỡng gần tối ưu; `nhac = max(nhac, khen, che)`.
5. **Dự đoán test:** trung bình xác suất 20 adapter → so ngưỡng → `submission.csv`.

Mọi điểm "OOF" ở mục 3–7: 4.688 dòng train, ngưỡng chọn **lồng** theo `data/folds.csv` (học trên 4 fold, áp fold còn lại) —
cùng một validation cho mọi mô hình.
""")
md("## 2. Huấn luyện: cấu hình và log của 20 lần train (Kaggle T4)")
code("""
TAGS = B.Q35   # qwen35_9b_v2 (seed 2024), _v2s2 (7), _v2s3 (99), _v2s4 (314)
logs = {(t, k): json.load(open(f"llm_thuc/v19/logs/log_{t}_f{k}.json", encoding="utf-8")) for t in TAGS for k in range(5)}
a = logs[(TAGS[0], 0)]["args"]
print("Lệnh (mỗi seed s, mỗi fold k):")
print(f"  python llm_thuc/v19/train_llm.py --model {a['model']} --tag <tag> --folds <k> --seed <s> --max_len {a['max_len']} "
      f"--bs {a['bs']} --accum {a['accum']} --epochs {a['epochs']} --lr {a['lr']} --head_lr {a['head_lr']} --wd {a['wd']} "
      f"--warmup {a['warmup']} --lora_r {a['lora_r']} --lora_alpha {a['lora_alpha']} --lora_dropout {a['lora_dropout']} "
      f"--evals_per_epoch {a['evals_per_epoch']} --emb_fp16 --lora_targets {a['lora_targets']}")
print("Prompt:", repr(logs[(TAGS[0], 0)]["prompt"]))
print("Phần cứng/thư viện:", logs[(TAGS[0], 0)]["hardware"])
rows = [{"adapter": f"{t}/fold{k}", "seed": d["seed"], "fold": k, "số câu train": d["n_train"],
         "ABSA-F1 val tốt nhất": round(d["best_val"], 4), "train (giờ)": round(d["train_time_s"] / 3600, 2),
         "suy luận 732 test (s)": round(d["test_infer_time_s"], 1), "VRAM đỉnh (GB)": d["peak_vram_gb"]}
        for (t, k), d in logs.items()]
bang_train = pd.DataFrame(rows); display(bang_train)
print(f"Tổng thời gian train 20 adapter: {bang_train['train (giờ)'].sum():.1f} giờ GPU T4 | VRAM đỉnh lớn nhất "
      f"{bang_train['VRAM đỉnh (GB)'].max()} GB")
""")
code("""
# Log trong lúc train: ABSA-F1 trên fold validation tại mỗi lần đánh giá (2 lần/epoch), với ngưỡng tối ưu và ngưỡng 0,5
hist = []
for (t, k), d in logs.items():
    for h in d["history"]:
        hist.append({"adapter": f"{t}/fold{k}", "epoch": h["epoch"], "F1 val (ngưỡng tối ưu)": round(h["val_absa_f1_tuned"], 4),
                     "F1 val (ngưỡng 0,5)": round(h["val_absa_f1_05"], 4), "phút": round(h["t"] / 60, 1)})
hist = pd.DataFrame(hist)
display(hist.pivot(index="adapter", columns="epoch", values="F1 val (ngưỡng tối ưu)"))
print("Chi tiết từng lần đánh giá (adapter đầu tiên):"); display(hist[hist.adapter == hist.adapter.iloc[0]])
""")
code("""
if TRAIN:   # lệnh train lại (chạy bằng terminal/Kaggle có GPU T4; mỗi fold ~1,8 giờ)
    for t, s in zip(TAGS, [2024, 7, 99, 314]):
        for k in range(5):
            print(f"python llm_thuc/v19/train_llm.py --model Qwen/Qwen3.5-9B-Base --tag {t} --folds {k} --seed {s} --max_len 320 "
                  "--bs 4 --accum 2 --epochs 3 --lora_r 32 --lora_alpha 64 --emb_fp16 "
                  "--lora_targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")
else:
    print("TRAIN = False: dùng adapter và xác suất đã lưu từ 20 lần train ở trên.")
""")
md("## 3. So sánh mô hình (cùng validation: OOF 4.688 dòng, ngưỡng lồng theo data/folds.csv)")
code("""
bang = B.bang_so_sanh(n_boot=300)
gio = {"TF-IDF + LogisticRegression": "43 s CPU", "TF-IDF + LinearSVC": "19 s CPU", "PhoBERT-base + label-attention": "~26 phút GPU",
       "ViSoBERT + label-attention + câu viết lại": "~1 giờ GPU", "XLM-R-large + label-attention": "~1,5 giờ T4",
       "Bản 21: ensemble 12 encoder (PhoBERT, XLM-R)": "~27 giờ T4", "XLM-R-large LA, FGM (Thức, 2 seed)": "~9 giờ T4",
       "Qwen3-8B QLoRA (25 adapter)": "~49 giờ T4", "BẢN ĐẠI DIỆN #72: Qwen3.5-9B QLoRA (20 adapter)": "~35 giờ T4",
       "v19: 0,2·Qwen3 + 0,65·Qwen3.5 + 0,15·XLM-R": "~96 giờ T4", "v21: 0,5·v19 + 0,5·bản 21": "~123 giờ T4",
       "Qwen3.5 0,55 + Qwen3.5 rule 0,30 + XLM-R 0,15": "~66 giờ T4", "Ghép cột 8 nguồn (#92) — không đóng gói được": "~175 giờ T4"}
bang["Thời gian train"] = bang["Mô hình / hướng"].map(gio)
display(bang)
""")
md("""
**Vì sao nộp #72 (chỉ Qwen3.5) dù vài tổ hợp có OOF cao hơn chút?** OOF đo trên phân bố của train (lời chê được lấy dư); điểm
cuối chấm trên phân bố của test. Ba lần nộp cùng ngày 02/12 tách được tác động trên test:

| Lần | Thành phần | F1 chê công khai | ABSA-F1 công khai |
|---|---|---|---|
| #72 | Qwen3.5 20 adapter fold | **0,934** | **0,9465** |
| #99 | + Qwen3.5 prompt quy ước 0,30 + XLM-R 0,15 | 0,919 | 0,9388 |
| #98 | như #99 nhưng Qwen3.5 dùng 4 adapter train 100% dữ liệu | 0,906 | 0,9330 |

Ô dưới đo xem chênh lệch đó có thể chỉ do nhiễu 220 mẫu không: bốc 220 dòng từ OOF 3.000 lần, so tổ hợp với Qwen3.5 đơn.
""")
code("""
from absa_utils import absa_f1
pa = B.oof_dai_dien()
pb = B.nested(0.55 * B.llm_group(B.Q35) + 0.30 * B.llm_group(B.RULE) + 0.15 * B.llm_group(B.XL))
rng = np.random.default_rng(0)
d = np.array([(lambda i: absa_f1(B.Y[i], pb[i]) - absa_f1(B.Y[i], pa[i]))(rng.choice(B.N, 220, replace=False)) for _ in range(3000)])
print(f"OOF toàn bộ: Qwen3.5 {absa_f1(B.Y, pa):.4f} | tổ hợp {absa_f1(B.Y, pb):.4f}")
print(f"220 dòng bốc ngẫu nhiên: chênh (tổ hợp − Qwen3.5) TB {d.mean():+.4f}, độ lệch chuẩn {d.std():.4f}")
print(f"P(tổ hợp thua >= 0,0077 như #99 vs #72) = {(d <= -0.0077).mean():.3f}")
""")
md("""
Nếu quan hệ trên OOF giữ nguyên ở test thì tổ hợp gần như không thể thua Qwen3.5 tới mức đã thấy trên trang chấm (xác suất vài
phần trăm). Kết luận: phần cộng thêm (prompt quy ước, XLM-R, adapter train 100% dữ liệu) có lợi trên phân bố train nhưng không
chuyển sang phân bố test — đúng xu hướng các lần nộp trước (thêm encoder hay mô hình khác vào Qwen3.5 thì điểm công khai giảm).
Nhóm chọn mô hình **đơn giản nhất có bằng chứng ở cả OOF lẫn tập công khai**: Qwen3.5 20 adapter. Bản #92 (ghép cột theo F1
công khai từng nhãn) có điểm công khai cao hơn nhưng mô phỏng chia 220/512 trên OOF cho thấy cách ghép đó làm điểm riêng tư giảm
trong 76% số lần — phần tăng chủ yếu là khớp 220 mẫu.
""")
md("## 4. Chỉ số độ tin cậy của bản nộp #72 (OOF, bộ chấm data/score_absa.py)")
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
md("## 6. Chi phí (thời gian, phần cứng)")
code("""
log_t4 = "nop/log_KPW2.18_T4.txt"
print(f"Huấn luyện: 20 adapter × ~{bang_train['train (giờ)'].mean():.2f} giờ = {bang_train['train (giờ)'].sum():.1f} giờ GPU, "
      f"Kaggle Tesla T4 15 GB, RAM 31 GB, Python 3.13, torch 2.11.0+cu130, transformers 5.20.2; VRAM đỉnh "
      f"{bang_train['VRAM đỉnh (GB)'].max()} GB")
print(f"Suy luận lúc train: ~{bang_train['suy luận 732 test (s)'].mean():.0f} giây / adapter cho 732 review "
      f"→ ~{bang_train['suy luận 732 test (s)'].sum() / 60:.0f} phút cho 20 adapter")
print(f"KPW2.18.pkl: {os.path.getsize('nop/KPW2.18.pkl') / 1e9:.2f} GB" if os.path.exists("nop/KPW2.18.pkl") else "KPW2.18.pkl: 6,43 GB (link tải trong KPW2.18.docx)")
if os.path.exists(log_t4):
    print("Chạy KPW2.18.py trên GPU T4 (thời gian, RAM): xem mục 9")
print("Chọn ngưỡng, dựng submission.csv từ xác suất: < 1 phút CPU")
""")
md("## 7. Phân tích lỗi (≥ 5 ví dụ sai trên OOF của bản #72)")
code("""
vd = pd.read_csv("docs/vi_du_loi.csv")
trx = tr.set_index("id"); pdd = pd.DataFrame(p_dd, columns=B.COLS, index=tr["id"])
lab = [c for c in B.COLS if not c.endswith("_nhac")]
out = []
for _, x in vd.iterrows():
    out.append({"id": x.id, "review (train)": trx.loc[x.id, "text"], "nhãn gốc": [c for c in lab if trx.loc[x.id, c] == 1],
                "dự đoán #72": [c for c in lab if pdd.loc[x.id, c] == 1], "nhãn xét": x.nhan, "lỗi": x.loai_loi,
                "nhóm lỗi": x.nhom_loi, "nhận xét": x.nhan_xet})
display(pd.DataFrame(out))
e = (p_dd[:, B.MAIN] != B.Y[:, B.MAIN])
print(f"Tổng ô sai (14 nhãn) trên OOF: {e.sum()} | số review có ít nhất 1 ô sai: {e.any(1).sum()} / {B.N}")
""")
md("""
Tổng kết lỗi: (1) **nhầm khía cạnh** nhiều nhất — phòng ↔ tiện nghi, phòng ↔ vị trí (tiếng ồn); (2) **chê ngầm / câu cụt** ở ô
"điểm trừ"; (3) **góp ý** và lời chung cho cả khách sạn; (4) **review không dấu, teencode**; (5) **nhãn train có nhiễu** ở ranh
giới (một số "báo thừa" thực ra mô hình đúng theo quy ước). Khía cạnh khó nhất: **tiện nghi** (phạm vi rộng, chồng lấn với phòng);
nhãn yếu nhất: **vị trí chê** (ít mẫu, lẫn với tiếng ồn trong phòng).
Ghi chú: 7 ví dụ do nhóm chọn trong các dòng OOF bị dự đoán sai; phần đọc ví dụ và viết nhận xét có dùng Claude (Anthropic) trên
review **train**, bỏ qua các review có thông tin nhận dạng.
""")
md("""
## 8. Dữ liệu thêm

Mô hình nộp **không dùng dữ liệu thêm**: 20 adapter chỉ train trên `train.csv`, không sửa nhãn (log mục 2: `extra_csv = None`,
`label_fix = None`). Các thử nghiệm dữ liệu do LLM tạo (câu viết lại, review tổng hợp) chỉ nằm ở mô hình so sánh trong mục 3,
nên không nộp `du_lieu_them.csv`.
""")
code("""
print({f"{t}/f{k}": (d["args"].get("extra_csv"), d["args"].get("label_fix")) for (t, k), d in list(logs.items())[:5]}, "...")
assert all(d["args"].get("extra_csv") is None and d["args"].get("label_fix") is None for d in logs.values())
print("20/20 adapter: không dữ liệu thêm, không sửa nhãn")
""")
md("## 9. Dự đoán test và tái lập submission.csv")
code("""
# (a) Từ xác suất test đã lưu của 20 adapter + 21 ngưỡng (đúng thứ KPW2.18.py tính lại từ KPW2.18.pkl)
from absa_utils import enforce_nhac
O = "llm_thuc/v19/outputs"
Pt = np.mean([np.load(f"{O}/test_{t}_f{k}.npy") for t in TAGS for k in range(5)], 0)
th = json.load(open("submissions/v21w_02_q35/thresholds.json")); th = np.array([th[c] for c in B.COLS])
sub = enforce_nhac(pd.DataFrame((Pt >= th).astype(int), columns=B.COLS))[B.COLS]; sub.insert(0, "id", te["id"].values)
sub.to_csv("submission.csv", index=False)
r = subprocess.run([sys.executable, "data/score_absa.py", "--kiem-tra", "submission.csv", "data/test_blind.csv"], capture_output=True, text=True)
print(r.stdout[-500:])
nop = pd.read_csv("submissions/v21w_02_q35/submission.csv")
print("Số ô khác file đã nộp (#72 = #100):", int((sub.values != nop.values).sum()), "/", nop.shape[0] * 21)
print("md5 submission.csv:", hashlib.md5(open("submission.csv", "rb").read()).hexdigest())
""")
code("""
# (b) Chạy KPW2.18.py + KPW2.18.pkl trên GPU T4: Colab (Thử 3) và Kaggle, đúng lệnh giảng viên chấm — log đã lưu
if os.path.exists("nop/log_KPW2.18_T4.txt"):
    print(open("nop/log_KPW2.18_T4.txt", encoding="utf-8").read())
else:
    print("chưa có log chạy T4")
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "submission.ipynb")
print("Đã ghi submission.ipynb", len(C), "ô")
