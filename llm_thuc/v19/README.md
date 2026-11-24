# KPW2-NHOM18 – bản nộp chính thức v21 (công khai **0,9422**) và v19 (0,9389)

## 0. Bản nộp chính thức: v21 = 0,5 × v19 (Thức) + 0,5 × bản 21 (An)

| | ABSA-F1 |
|---|---|
| OOF lồng (theo `data/folds.csv`) | **0,9306** (v19: 0,9285; bản 21: 0,9239) |
| Tập công khai (220 mẫu) | **0,9422** (v19: 0,9389; bản 21: 0,9335) |

```bash
# từ xác suất có sẵn (CPU) -> đúng submission_v21.csv (đã kiểm: khác 0/15.372 ô)
python final_v21.py --out submission.csv
# tái lập đầy đủ từ trọng số (GPU T4):
python infer_all.py --weights weights --out_dir outputs_infer                       # phần v19 (55 mô hình)
python scripts/reproduce.py --pack <pack_b21> --ensemble submissions/21_ens12_Xavg_che07/ensemble.json --out b21_out   # repo vi-hotel-absa
python final_v21.py --test_dir outputs_infer --b21_test b21_out/probs.npy --out submission.csv
```
- `b21/oof.npy`, `b21/test_probs.npy`: xác suất của bản 21 (ens_19, repo `ngvanan05/vi-hotel-absa`, thư mục `runs_nho/ens_19`).
- `b21_an/`: code, cấu hình 12 mô hình, `ensemble.json`, dữ liệu thêm + prompt của bản 21 để tái lập phần của An (xem `b21_an/README.md`). Trong lệnh ở trên, `scripts/reproduce.py` là `b21_an/scripts/reproduce.py`.
- Không có ô test nào cách ngưỡng dưới 1e-4, nên suy luận lại không làm lật ô.
- Bản 21 dùng dữ liệu thêm do Claude (Sonnet) tạo từ train (viết lại câu; 333 câu tổng hợp). Đề cho phép LLM "làm giàu dữ liệu huấn luyện", nhưng phải nộp kèm `du_lieu_them*.csv`, công cụ và prompt (xem `docs/prompt_*.md` của repo vi-hotel-absa). Phần v19 không dùng dữ liệu thêm.

---

# Phần v19 (lần nộp #45, công khai 0,9389)

Bộ tài nguyên đầy đủ để **tái lập đúng file `submission_v19.csv`**: lần nộp có điểm công khai cao nhất của nhóm (0,9389).
Phần này do Huỳnh Bá Thức làm. Mọi mô hình đều là mô hình mã nguồn mở ≤ 9B, **tự fine-tune chỉ trên `train.csv`**:
không dùng dữ liệu thêm, không dùng file sửa nhãn, không dùng API thương mại.

> Repo để **private**. Repo không chứa `train.csv`/`test_blind.csv` (dữ liệu của thầy) và không chứa trọng số (~29 GB, xem mục 4).

## 1. Kết quả

| | ABSA-F1 |
|---|---|
| OOF lồng (5 fold, 4.688 dòng; ngưỡng chọn trên 4 fold, áp vào fold còn lại) | **0,9285** (KTC 95% bootstrap ~0,923–0,933) |
| Tập công khai (220 mẫu) | **0,9389** |

## 2. Công thức

```
P = 0,20 × TB(Qwen3-8B-Base QLoRA:   5 lần chạy × 5 fold = 25 adapter)
  + 0,65 × TB(Qwen3.5-9B-Base QLoRA: 4 seed      × 5 fold = 20 adapter)   # chỉ nạp phần văn bản: 7,94 tỷ tham số
  + 0,15 × TB(XLM-R-large + đầu label-attention: 2 seed × 5 fold = 10 mô hình)
```
- **OOF:** mỗi fold lấy trung bình các lần chạy có fold đó. Dùng để chọn ngưỡng.
- **Test:** trung bình cả 55 mô hình fold.
- **Ngưỡng:** riêng từng nhãn, chọn trên toàn bộ OOF (`absa_utils.tune_thresholds`). Sau đó đặt `nhac = max(nhac, khen, che)`.
- **Chia fold:** theo `data/folds.csv` (MultilabelStratifiedKFold, seed 42), khác với `data/folds.csv` trong repo vi-hotel-absa.

| Tag | Mô hình gốc | Cấu hình chính | Seed | Phút/fold (T4) |
|---|---|---|---|---|
| qwen3_8b_v2 / v2s2 / v2s3 | Qwen/Qwen3-8B-Base | QLoRA 4-bit r32/α64, 3 epoch, lr 1e-4 (đầu 1e-3), max_len 320 | 2024 / 777 / 999 | ~105 |
| qwen3_8b_v3 / v3s2 | Qwen/Qwen3-8B-Base | r64/α128, 4 epoch | 31 / 313 | ~140 |
| qwen35_9b_v2 / s2 / s3 / s4 | Qwen/Qwen3.5-9B-Base | r32/α64, 3 epoch, LoRA cả khối linear-attention (`in_proj_qkv,in_proj_z,out_proj`), `--emb_fp16` | 2024 / 7 / 99 / 314 | ~106 |
| xlmr_la / xlmr_la_s2 | xlm-roberta-large | đầu label-attention, lr 1e-5 (đầu 1e-3), tối đa 15 epoch, dừng sớm, FGM | 42 / 2026 | ~52 |

Tham số đầy đủ của từng fold nằm ở `logs/log_<tag>_f<k>.json` (mục `args`). Tổng thời gian train khoảng **93 giờ GPU T4**.

## 3. Tái lập

```bash
pip install -r requirements.txt
# chép train.csv, test_blind.csv (của thầy) vào data/  (đã có data/folds.csv)

# (a) ghép từ xác suất có sẵn (CPU, ~3 phút) -> ra đúng submission_v19.csv (đã kiểm: khác 0/15.372 ô)
python final_v19.py --out submission.csv

# (b) tái lập đầy đủ từ trọng số (1 GPU T4, ~2 giờ): suy luận lại 55 mô hình rồi ghép
python infer_all.py --weights weights --out_dir outputs_infer      # hoặc --hf_repo <repo HuggingFace>
python final_v19.py --test_dir outputs_infer --out submission.csv
```
- `outputs/oof_<tag>_f<k>.npy`: xác suất OOF của fold k (đúng thứ tự các dòng thuộc fold k trong train.csv).
- `outputs/test_<tag>_f<k>.npy`: xác suất test (732 × 21) của mô hình fold k.
- Suy luận lại Qwen3 từ adapter đã đo lệch ~1e-7 so với lúc train. Chỉ 1/15.372 ô test có xác suất cách ngưỡng < 1e-4.

Train lại từ đầu (Kaggle T4×2, mỗi GPU 1 fold):
```bash
python train_llm.py --model Qwen/Qwen3.5-9B-Base --tag qwen35_9b_v2 --folds 0 --max_len 320 --bs 4 --accum 2 --epochs 3 \
  --lr 1e-4 --head_lr 1e-3 --lora_r 32 --lora_alpha 64 --seed 2024 --emb_fp16 \
  --lora_targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj
python train_transformer.py --model xlm-roberta-large --tag xlmr_la --head la --lr 1e-5 --head_lr 1e-3 --patience 6 \
  --epochs 15 --max_len 256 --bs 8 --accum 2 --seed 42 --save_model
```
`kaggle/make_llm_job.py` và `kaggle/make_job.py` dựng notebook Kaggle. Notebook nhúng dữ liệu nên **không commit notebook đã dựng**.

## 4. Trọng số (~29 GB)

Trọng số hiện nằm trong **Output của các notebook Kaggle (private)** dưới đây. Sẽ đưa lên HuggingFace/Drive để nộp.

| Tag | Notebook Kaggle (fold) |
|---|---|
| qwen3_8b_v2 | haozuize/absa-qwen3-8b-v2-f01, -f23 · huynhtun812/absa-qwen3-8b-v2-f4 |
| qwen3_8b_v2s2 | huynhbango/absa-qwen3-8b-v2s2-f01, -f23, -f4 |
| qwen3_8b_v2s3 | huynhbango/absa-qwen3-8b-v2s3-f01, -f23, -f4 |
| qwen3_8b_v3 | haozuize/absa-qwen3-8b-v3-f01, -f23, -f4 |
| qwen3_8b_v3s2 | haozuize/absa-qwen3-8b-v3s2-f01, -f23 · huynhbango/absa-qwen3-8b-v3s2-f4 |
| qwen35_9b_v2 | haozuize/absa-qwen35-9b-v2 (f0–1), -v2-f4 · huynhbango/absa-qwen35-9b-v2-f23 |
| qwen35_9b_v2s2 | huynhtun812/absa-qwen35-9b-v2s2-f01 · haozuize/absa-qwen35-9b-v2s2-f23 · huynhbango/absa-qwen35-9b-v2s2-f4 |
| qwen35_9b_v2s3 | haozuize/absa-qwen35-9b-v2s3-f01, -f23 · huynhbango/absa-qwen35-9b-v2s3-f4 |
| qwen35_9b_v2s4 | huynhbango/absa-qwen35-9b-v2s4-f01, -f23 · huynhtun812/absa-qwen35-9b-v2s4-f4 |
| xlmr_la | huynhbango/absa-xlmr-la |
| xlmr_la_s2 | haozuize/absa-xlmr-la-s2 |

Trong mỗi output: adapter LLM nằm ở `models/<tag>/fold<k>/` (`adapter_config.json`, `adapter_model.safetensors`, có cả đầu phân loại), XLM-R nằm ở `models/<tag>/fold<k>.safetensors` (fp16).
**Không xóa các notebook này trước khi đóng gói.**

## 5. Cấu trúc

```
absa_utils.py         nhãn, chuẩn hóa văn bản, chọn ngưỡng, ABSA-F1
train_llm.py          QLoRA cho Qwen3 / Qwen3.5 (AutoModelForSequenceClassification; Qwen3.5 chỉ nạp phần văn bản)
infer_llm.py          suy luận lại từ adapter
train_transformer.py  XLM-R-large (+ đầu label-attention, FGM, dừng sớm); --predict_only để suy luận lại
infer_all.py          suy luận lại cả 55 mô hình của v19
final_v19.py          ghép -> submission.csv
outputs/              xác suất OOF/test của 55 mô hình fold (11 tag × 5 fold)
logs/                 tham số + thời gian + điểm từng fold
data/folds.csv        cách chia fold (id, fold)
submission_v19.csv    file đã nộp (#45, công khai 0,9389)
kaggle/               dựng job Kaggle
```

## 6. Tuân thủ quy định

- Mô hình mã nguồn mở: Qwen3-8B-Base, Qwen3.5-9B-Base (Apache 2.0), XLM-R-large (MIT). Tất cả ≤ 9B và tự fine-tune.
- Chạy được trên một GPU T4 16 GB: LLM nạp 4-bit, VRAM đỉnh ~11 GB.
- Không dùng API thương mại để dự đoán test hay gán nhãn. **Văn bản test chưa từng được đưa vào bất kỳ LLM hay trợ lý AI nào.**
- Code được viết với sự hỗ trợ của trợ lý AI (Claude). Trợ lý không dự đoán test, không gán nhãn, không đọc văn bản test.
