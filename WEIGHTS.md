# Weights đã huấn luyện (file lớn — để link tải)

**Link thư mục Drive:** _(điền sau khi upload)_

Kiểm tra toàn vẹn bằng md5 trong `llm_thuc/v19/MANIFEST_drive.csv` (`md5sum <file>.zip`).

| File | Nội dung | Số model fold | Dung lượng |
|---|---|---|---|
| `qwen3_8b_v2.zip`, `qwen3_8b_v2s2.zip`, `qwen3_8b_v2s3.zip` | LoRA Qwen3-8B-Base r32, 3 seed | 15 | 3 × 1,63 GB |
| `qwen3_8b_v3.zip`, `qwen3_8b_v3s2.zip` | LoRA Qwen3-8B-Base r64, 2 seed | 10 | 2 × 3,25 GB |
| `qwen35_9b_v2.zip`, `qwen35_9b_v2s2.zip`, `qwen35_9b_v2s3.zip`, `qwen35_9b_v2s4.zip` | LoRA Qwen3.5-9B-Base r32, 4 seed | 20 | 4 × 1,50 GB |
| `xlmr_la.zip`, `xlmr_la_s2.zip` | XLM-R-large + label-attention (fp16) | 10 | 2 × 5,22 GB |
| `qwen35_9b_v2s4_f23_anhxuntrn.zip` | LoRA Qwen3.5 seed 314 fold 2–3 (lần chạy riêng, dùng trong `dl_tmp/thuc/thuc_f2/f3.npz`) | 2 | 0,64 GB |
| `qwen35_9b_aug.zip` | LoRA Qwen3.5 + câu viết lại (`du_lieu_them_v12.csv`), seed 314 | 5 | 1,61 GB |
| `qwen35_9b_full_x2.zip` | LoRA Qwen3.5 train 100% train.csv, seed 2024 và 7 | 2 | 0,64 GB |
| `pack_b21.zip` | 12 encoder bản 21 (PhoBERT, XLM-R-large; 5 fold + bản full), fp16, từ vựng đã cắt | 12 run | _(điền)_ |

Mô hình gốc tải từ HuggingFace: `Qwen/Qwen3-8B-Base`, `Qwen/Qwen3.5-9B-Base`, `xlm-roberta-large`, `vinai/phobert-base-v2`.
Cách dùng: `HUONG_DAN.md` mục 3 (chế độ 2).
