# LLM QLoRA (Qwen3.5-9B-Base) — code của Thức

Code gốc của Huỳnh Bá Thức (`train_llm.py`, `infer_llm.py`, `absa_utils.py`, `train_transformer.py`), chạy trên Kaggle T4
(notebook private, mỗi GPU một fold). `folds_thuc.csv` = cách chia 5 fold của Thức (chỉ `id, fold`), **khác** `data/folds.csv`
(~73% trùng); OOF vẫn trung thực, khi trộn với bản 21 thì đặt theo file này (`scripts/thuc_to_npz.py`).

## Công thức đang dùng

Chung: `--model Qwen/Qwen3.5-9B-Base --max_len 320 --bs 4 --accum 2 --epochs 3 --lr 1e-4 --head_lr 1e-3 --lora_r 32 --lora_alpha 64 --emb_fp16
--lora_targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj` (~1,6 giờ/fold trên T4).

| tag | fold | seed | khác | kernel |
|---|---|---|---|---|
| qwen35_9b_v2s2 | 0, 1 | 7 | — | huynhtun812/absa-qwen35-9b-v2s2-f01 |
| qwen35_9b_v2s4 | 4 | 314 | — | huynhtun812/absa-qwen35-9b-v2s4-f4 |
| qwen35_9b_v2s4 | 2, 3 | 314 | — | anhxuntrn/absa-qwen35-9b-v2s4-f23 |
| qwen35_9b_aug | 2, 3 | 314 | `--extra_csv data/extra_f{k}.csv` | andrew1805/absa-qwen35-9b-aug-f23 |
| qwen35_9b_aug | 0, 1 / 4 | 314 | như trên | anhxuntrn/absa-qwen35-9b-aug-f01, -aug-f4 |

`extra_f{k}.csv` = câu viết lại `data/du_lieu_them_v12.csv` (Claude Sonnet viết lại review train) có câu gốc **không** thuộc
fold k theo `folds_thuc.csv` (~2.450 câu/fold), dựng ngay trong notebook. ~3,2 giờ/fold.

## Kết quả (nested, chê ×0,7; chi tiết `docs/PLAN.md` mục 0)

- v2 đủ 5 fold: riêng 0,9190; bản 21 + LLM 60% = 0,9288 (bản 49).
- aug fold 2–3: riêng 0,9151 vs v2 0,9043; bản 21 + v2 + aug = 0,9245 vs bản 21 + v2 = 0,9206 (P 0,97).

## Lưu ý quy tắc

Notebook Kaggle nhúng dữ liệu (base64) → **không commit notebook**, chỉ để private, xóa sau 29/11. Không in text ra output.
