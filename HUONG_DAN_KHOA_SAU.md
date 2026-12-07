# 🎓 Hướng dẫn cho khóa sau: làm NLP Challenge ABSA từ repo này

Tài liệu này dành cho sinh viên các khóa sau làm bài NLP Challenge môn ELC3009 (ABSA review khách sạn tiếng Việt) muốn đi lại
con đường của nhóm KPW2.18. Repo **không kèm dữ liệu**: dùng `train.csv` / `test_blind.csv` do giảng viên phát cho khóa của bạn,
và làm đúng quy định của đề năm đó (đề có thể đổi).

---

## 1. Lộ trình gợi ý

```mermaid
graph LR
  A[① Đọc đề + metric] --> B[② Chia fold 1 lần]
  B --> C[③ TF-IDF baseline<br/>~0,75]
  C --> D[④ Encoder + label-attention<br/>~0,90]
  D --> E[⑤ LLM QLoRA làm bộ phân loại<br/>~0,93]
  E --> F[⑥ Ngưỡng theo nhãn + ensemble]
  F --> G[⑦ Đóng gói + kiểm tra tái lập]
```

| Bước | Thời gian nhóm mất | Ghi chú |
|---|---|---|
| ①–③ | 1 ngày | Làm ngay tuần đầu, để có mốc so sánh |
| ④ | 3–5 ngày | Laptop GPU 6 GB chạy được PhoBERT-base; XLM-R-large cần Kaggle |
| ⑤ | 1–2 tuần | Mỗi adapter Qwen ~1,8 giờ trên T4; cần nhiều tài khoản Kaggle |
| ⑥–⑦ | 3–5 ngày | Đừng để sát hạn: lỗi môi trường chấm thường chỉ lộ ra ở đây |

## 2. Cài đặt

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # nếu có GPU
```

Đặt dữ liệu giảng viên phát vào `data/`:

```
data/train.csv        data/test_blind.csv
```

`data/score_absa.py` là bộ chấm, `data/folds.csv` là cách chia fold của khóa 2026. **Dữ liệu khóa bạn khác thì tạo lại fold**
(bước 3), đừng dùng file cũ.

## 3. Chia fold một lần, mọi mô hình dùng chung

```bash
python scripts/make_folds.py        # MultilabelStratifiedKFold 5 fold, seed 42 → data/folds.csv
```

Mọi so sánh phải trên **cùng** dự đoán out-of-fold (OOF). Đổi fold giữa chừng là mọi con số trước đó mất giá trị.

## 4. Baseline TF-IDF

```bash
python scripts/train_tfidf.py --model lr      # hoặc svm
```

Nhóm đạt ~0,75 ABSA-F1. Đây là mốc để biết mô hình sau có thật sự tốt hơn không.

## 5. Encoder + label-wise attention

```bash
python scripts/train.py --config configs/phobert_la_e10.yaml --folds 0     # thử fold 0 trước
python scripts/train.py --config configs/phobert_la_e10.yaml               # tốt thì chạy đủ 5 fold
python scripts/make_submission.py --run phobert_la_e10 --name 01_phobert   # chọn ngưỡng trên OOF → file nộp
```

- `configs/*.yaml`: mỗi thí nghiệm một file. Kết quả ghi vào `runs/<tên>/` (`oof.npy`, `test_probs.npy`, `metrics.json`).
- PhoBERT cần tách từ (underthesea); XLM-R thì không.
- Label-wise attention (mỗi nhãn một vector truy vấn) hơn hẳn lấy [CLS] vì một review hay nói nhiều khía cạnh.

## 6. LLM QLoRA làm bộ phân loại (phần mạnh nhất)

Code ở `llm_thuc/v19/`. Chạy trên Kaggle T4 ×2, mỗi GPU một fold:

```bash
cd llm_thuc/v19
python train_llm.py --model Qwen/Qwen3.5-9B-Base --tag qwen35_9b_v2 --folds 0 --max_len 320 --bs 4 --accum 2 --epochs 3 \
  --lr 1e-4 --head_lr 1e-3 --lora_r 32 --lora_alpha 64 --seed 2024 --emb_fp16 \
  --lora_targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj
```

- Ý tưởng: nạp LLM 4-bit, gắn LoRA, thay đầu sinh chữ bằng **một lớp tuyến tính 21 đầu ra trên token cuối**, train bằng BCE.
  Không cần prompt, không cần parse output.
- `kaggle/make_llm_job.py` dựng notebook Kaggle. Notebook nhúng dữ liệu: để **private**, không commit, xóa sau môn.
- Kiểm tra quy định LLM của đề năm bạn (năm 2026 thầy cho dùng LLM ≤ 9B tự fine-tune).

## 7. Những bẫy nhóm đã dính hoặc suýt dính

| ⚠️ Bẫy | Cách tránh |
|---|---|
| Chọn ngưỡng trên chính OOF rồi báo điểm OOF đó | Ngưỡng chọn lồng: học trên 4 fold, áp vào fold còn lại |
| Quét hàng trăm tổ hợp ensemble, lấy cái cao nhất | Chọn trên fold 0–2, báo cáo trên fold 3–4 |
| Tin điểm public 220 mẫu | Rất ồn. Bản ghép theo điểm public cao nhất bảng nhưng mô phỏng cho thấy dễ tụt ở private |
| Train lấy dư lời chê so với test | Mô phỏng lại tỉ lệ nhãn test trên OOF trước khi chỉnh ngưỡng; nhóm thấy chỉnh không giúp gì |
| "Bình thường", "tạm được", lời góp ý | Theo quy ước đề đều là **chê**; xem `docs/quy_uoc_nhan.md` |
| Môi trường chấm khác môi trường train | Chạy thử trên Colab sạch: nhóm gặp lỗi `torchvision::nms` chỉ ở Colab |
| File model lớn hơn RAM | Pickle nhiều bản ghi, nạp theo chỉ mục (`scripts/build_pkl.py`) |
| Nộp lung tung | Mỗi lần nộp lưu `submissions/<NN>/` (file, ngưỡng, ghi chú) để tái lập; nộp ít lần được ưu tiên khi bằng điểm |

## 8. Đọc thêm trong repo

- `docs/PLAN.md`: nhật ký quyết định theo ngày, vì sao chọn và bỏ từng hướng.
- `docs/KET_QUA.md`: kết quả mọi lần thử.
- `docs/quy_uoc_nhan.md`: quy ước gán nhãn cho các ca ranh giới.
- `submission.ipynb`: báo cáo nộp thầy (so sánh 13 hướng, chỉ số tin cậy, chi phí, phân tích lỗi).
- `nop/`: bản đóng gói cuối và hướng dẫn chạy trên Colab.

## 9. Quy định về dữ liệu

Dữ liệu thuộc về học phần. Làm theo yêu cầu của giảng viên năm bạn: không đưa text test vào LLM, không đăng dữ liệu lên repo
công khai, và xóa sau khi xong môn nếu được yêu cầu. Vi phạm có thể khiến cả nhóm 0 điểm.

Chúc các bạn vượt 0,80 sớm và vào top 20% 🚀 — *Nhóm KPW2.18*
