# Cấu hình máy và thời gian huấn luyện — nhóm KPW2.18

## 1. Máy dùng

| | Laptop nhóm trưởng | Kaggle Notebook (private) |
|---|---|---|
| Dùng cho | Chuẩn bị dữ liệu, TF-IDF, PhoBERT, ghép ensemble, chọn ngưỡng, tái lập `submission.csv` | Train/suy luận XLM-R-large và LLM (Qwen3-8B, Qwen3.5-9B QLoRA) |
| CPU | AMD Ryzen 5 7535HS (6 nhân / 12 luồng) | 4 vCPU (Kaggle) |
| RAM | 6,4 GiB (+5,2 GiB swap) | ~30 GiB |
| GPU / VRAM | NVIDIA GeForce RTX 4050 Laptop, 6 GB (driver 595.99) | 2 × NVIDIA Tesla T4, 15 GB mỗi GPU |
| Hệ điều hành | Ubuntu 26.04.1 LTS (kernel 7.0) | Linux (ảnh Kaggle) |
| Python | 3.12.16 | 3.13.16 |
| CUDA / torch | 12.8 / torch 2.11.0+cu128 | 13.0 / torch 2.11.0+cu130 |
| Thư viện chính | transformers 5.22.2, accelerate 1.15.0, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.1 (đủ trong `requirements.txt`) | transformers 5.20.2, peft 0.22.0, bitsandbytes 0.50.2 (đủ trong `requirements_llm_gpu.txt`) |

Ghi chú: XLM-R-large cần ~11 GB VRAM và LLM 4-bit cần ~9–11 GB nên chỉ chạy được trên T4; laptop 6 GB chỉ chạy PhoBERT và các bước CPU.

## 2. Thời gian huấn luyện (đo trong log từng fold)

| Nhóm mô hình | Số mô hình fold | Thời gian train TB / fold | Tổng giờ GPU | Suy luận test (732 câu) / fold | VRAM đỉnh |
|---|---|---|---|---|---|
| Qwen3.5-9B-Base QLoRA r32 (v2, các seed, câu viết lại, FULL) | 47 | ~115 phút | ~90 giờ | ~88 s | ~9 GB |
| Qwen3-8B-Base QLoRA r32 (v2, v2s2, v2s3) | 15 | ~104 phút | ~26 giờ | ~86 s | ~9 GB |
| Qwen3-8B-Base QLoRA r64 (v3, v3s2) | 10 | ~139 phút | ~23 giờ | ~84 s | ~10 GB |
| XLM-R-large label-attention (Thức) | 10 | ~52 phút | ~9 giờ | ~5 s | ~11 GB |
| 12 encoder bản 21 (PhoBERT, XLM-R-large; 5 fold + bản full) | 12 run | 26–185 phút / run (5 fold) | ~27 giờ | 10–443 s / run | 2,6–11,6 GB |

Tổng ~175 giờ GPU T4 cho mọi mô hình góp vào bản nộp. Suy luận lại toàn bộ test từ weights: ~2–3 giờ trên 1 T4.
Ghép ensemble, chọn ngưỡng và dựng `submission.csv` từ xác suất đã lưu: ~5 phút CPU (`python scripts/reproduce_best.py`).
