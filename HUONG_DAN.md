# Hướng dẫn chạy và tái hiện kết quả — nhóm KPW2.18

Bản nộp đại diện: **lần #92, ABSA-F1 công khai 0,9567** — file `submission.csv` (giống `submissions/v21z_07_splice_oof/submission.csv`).

Có 3 chế độ, từ nhanh đến đầy đủ:

| Chế độ | Bắt đầu từ | Máy | Thời gian | Kết quả |
|---|---|---|---|---|
| **1. Nhanh** (mặc định của notebook) | Xác suất đã lưu của mọi mô hình (đi kèm gói nộp) | CPU, RAM ≥ 4 GB | ~10–15 phút | `submission.csv` **giống từng ô** file đã nộp |
| **2. Từ weights** | Weights đã train (link Drive, xem `WEIGHTS.md`) | 1 GPU 16 GB (Kaggle T4) | ~3–4 giờ | Xác suất test → chế độ 1 → `submission.csv` |
| **3. Train lại** | `train.csv` + dữ liệu thêm đã nộp | GPU 16 GB (Kaggle T4 ×2) | ~175 giờ GPU | Mô hình mới → chế độ 2 → 1 |

## 0. Cài môi trường

```bash
# Python 3.12 (xem cau_hinh_may.md)
uv venv -p 3.12 .venv && source .venv/bin/activate        # hoặc: python3.12 -m venv .venv
uv pip install -r requirements.txt                           # chế độ 1 chỉ cần numpy/pandas/scipy/scikit-learn/jupyter
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # chế độ 2–3 (GPU)
```
LLM (chế độ 2–3) chạy trên Kaggle Notebook GPU T4: môi trường ghi ở `requirements_llm_gpu.txt` (Python 3.13, CUDA 13.0).

## 1. Đặt dữ liệu

Chép 2 file giảng viên cung cấp vào `data/` (gói nộp **không** kèm):
```
data/train.csv        data/test_blind.csv
```
Đã có sẵn trong gói: `data/folds.csv` (chia fold), `data/score_absa.py` (bộ chấm), `data/du_lieu_them*.csv` (dữ liệu thêm do LLM tạo).

## 2. Chế độ 1 — nhanh (từ xác suất đã lưu)

```bash
jupyter nbconvert --to notebook --execute --inplace submission.ipynb     # hoặc mở notebook, Run All (TRAIN = False)
# chỉ dựng file nộp, không tính bảng báo cáo (~5 phút):
python scripts/reproduce_best.py --out submission.csv
```
Đối chiếu:
```bash
python data/score_absa.py --kiem-tra submission.csv data/test_blind.csv
python -c "import pandas as pd; a=pd.read_csv('submission.csv'); b=pd.read_csv('submissions/v21z_07_splice_oof/submission.csv'); print((a.values!=b.values).sum(), 'ô khác')"   # phải là 0
md5sum submission.csv submissions/v21z_07_splice_oof/submission.csv
```
`reproduce_best.py` dựng lại 14 bản nguồn từ xác suất (ghép trọng số, chọn ngưỡng trên OOF) rồi ghép cột đúng chuỗi 6 bước
trong `scripts/reproduce_chain.py`. Xác suất đầu vào:
- `llm_thuc/v19/outputs/oof_*.npy`, `test_*.npy`: Qwen3-8B, Qwen3.5-9B, XLM-R LA (Thức), Qwen3.5 + câu viết lại, Qwen3.5 FULL.
- `runs/ens_19/`, `runs_nho/ens_19/`: bản 21 (12 encoder). `dl_tmp/thuc/thuc_f*.npz`: Qwen3.5 5 fold cho một bản nguồn.

## 3. Chế độ 2 — suy luận lại từ weights (GPU)

Tải weights theo `WEIGHTS.md` (kiểm md5 theo `llm_thuc/v19/MANIFEST_drive.csv`), giải nén:
```
weights/<tag>/fold<k>/adapter_model.safetensors     (LoRA Qwen)      weights/<tag>/fold<k>.safetensors   (XLM-R LA)
weights/qwen35_9b_full/full/, weights/qwen35_9b_fulls2/full/        weights/qwen35_9b_aug/fold<k>/
weights/qwen35_9b_v2s4_f23_anhxuntrn/fold2, fold3/                  pack_b21/<run>/  (12 encoder bản 21)
```
Chạy (thư mục `llm_thuc/v19`, trên Kaggle T4; mô hình gốc Qwen/xlm-roberta-large tự tải từ HuggingFace):
```bash
cd llm_thuc/v19
python infer_all.py --weights ../../weights --out_dir outputs_infer                       # 55 model v19, ~1,5–2 giờ
python infer_llm.py --model Qwen/Qwen3.5-9B-Base --tag qwen35_9b_full   --adapter_dir ../../weights/qwen35_9b_full   --folds -1 --out_dir outputs_infer
python infer_llm.py --model Qwen/Qwen3.5-9B-Base --tag qwen35_9b_fulls2 --adapter_dir ../../weights/qwen35_9b_fulls2 --folds -1 --out_dir outputs_infer
python infer_llm.py --model Qwen/Qwen3.5-9B-Base --tag qwen35_9b_aug    --adapter_dir ../../weights/qwen35_9b_aug    --folds 0 1 2 3 4 --out_dir outputs_infer
python infer_llm.py --model Qwen/Qwen3.5-9B-Base --tag qwen35_9b_v2s4   --adapter_dir ../../weights/qwen35_9b_v2s4_f23_anhxuntrn --folds 2 3 --out_dir outputs_infer_f23
cp outputs_infer/test_*.npy outputs/                                                      # thay xác suất test bằng bản vừa suy luận
cd ../..
python scripts/thuc_to_npz.py llm_thuc/v19/outputs_infer_f23 qwen35_9b_v2s4 2 3 --out 'dl_tmp/thuc/thuc_f{k}.npz'   # cập nhật phần test của thuc_f2/f3
python scripts/reproduce.py --pack pack_b21 --ensemble submissions/21_ens12_Xavg_che07/ensemble.json --out b21_out      # bản 21
cp b21_out/probs.npy runs/ens_19/test_probs.npy && cp b21_out/probs.npy runs_nho/ens_19/test_probs.npy
python scripts/reproduce_best.py --out submission.csv                                    # như chế độ 1
```
Suy luận lại Qwen từ adapter lệch ~1e-7 so với lúc train; bản 21 suy luận lại trên GPU khác lệch tối đa ~0,003 nhưng không ô nào
đổi phía ngưỡng (đã kiểm: 0 ô khác).

## 4. Chế độ 3 — train lại từ train.csv

Mọi seed cố định (`src/constants.py` SEED=42, `--seed` trong từng lệnh LLM). Kết quả train lại **rất gần** nhưng không giống từng bit
(cuDNN/GPU không tất định hoàn toàn); để khớp từng ô với `submission.csv` hãy dùng chế độ 2 với weights đã nộp.

1. **Bản 21 (12 encoder, laptop hoặc Kaggle):** mỗi run trong `runs_nho/ens_19/config.json` → `ensemble_of`:
   ```bash
   python scripts/train.py --config configs/<run>.yaml          # 5 fold → runs/<run>/oof.npy, test_probs.npy, weights
   python scripts/train.py --config configs/<run>_full.yaml     # bản train 100% (các run có _full)
   python scripts/ensemble.py ... (xem submissions/21_ens12_Xavg_che07/NOTE.md và ensemble.json)
   ```
2. **LLM của Thức (55 model, Kaggle T4 ×2):** lệnh và tham số từng tag ở `llm_thuc/v19/README.md` mục 3 và
   `llm_thuc/v19/logs/log_<tag>_f<k>.json` (mục `args`); dựng notebook Kaggle bằng `llm_thuc/v19/kaggle/make_llm_job.py`.
   Ví dụ Qwen3.5-9B seed 2024:
   ```bash
   python train_llm.py --model Qwen/Qwen3.5-9B-Base --tag qwen35_9b_v2 --folds 0 --max_len 320 --bs 4 --accum 2 --epochs 3 \
     --lr 1e-4 --head_lr 1e-3 --lora_r 32 --lora_alpha 64 --seed 2024 --emb_fp16 \
     --lora_targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj
   ```
3. **Qwen3.5 FULL (2 model), Qwen3.5 + câu viết lại (5 fold), 2 adapter fold 2–3:** cùng lệnh `train_llm.py` như trên, khác:
   - FULL: `--tag qwen35_9b_full --folds -1 --seed 2024` và `--tag qwen35_9b_fulls2 --folds -1 --seed 7` (train 100% dữ liệu, trọng số cuối epoch 3).
   - Câu viết lại: `--tag qwen35_9b_aug --folds k --seed 314 --extra_csv data/extra_f{k}.csv`, trong đó `extra_f{k}.csv` = các dòng của
     `data/du_lieu_them_v12.csv` có review gốc (`source_id`) **không** thuộc fold k theo `llm_thuc/v19/folds.csv` (không rò rỉ sang validation).
   - 2 adapter fold 2–3: `--tag qwen35_9b_v2s4 --folds 2 3 --seed 314` (công thức v2, chạy lại riêng).
   Notebook Kaggle dựng bằng `llm_thuc/v19/kaggle/make_llm_job.py` (notebook đã dựng nhúng dữ liệu nên không nộp kèm).
4. Sau khi có xác suất mới: chạy chế độ 1 (`scripts/reproduce_best.py`).

## 5. Cấu trúc thư mục chính

```
submission.ipynb        notebook báo cáo (đã chạy, còn output)        submission.csv   bản nộp đại diện (#92)
scripts/                reproduce_best.py, reproduce_chain.py, bao_cao.py, train.py, reproduce.py, ens_llm.py…
src/                    code encoder (dữ liệu, tiền xử lý, mô hình, ngưỡng, đánh giá)
llm_thuc/v19/           code LLM (train_llm.py, infer_llm.py, infer_all.py, final_v19/v22.py, make_splice.py) + outputs/
configs/                cấu hình 12 encoder        data/   folds.csv, score_absa.py, du_lieu_them*.csv, aug/ (prompt)
docs/                   prompt_*.md, quy_uoc_nhan.md, vi_du_loi.csv     runs/, runs_nho/   xác suất bản 21
```
