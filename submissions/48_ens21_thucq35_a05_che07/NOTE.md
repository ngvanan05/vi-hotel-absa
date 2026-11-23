# 48_ens21_thucq35_a05_che07

- Lệnh: `python scripts/ens_llm.py --npz dl_tmp/thuc/thuc_f0.npz dl_tmp/thuc/thuc_f1.npz dl_tmp/thuc/thuc_f4.npz --alpha 0.5 --name 48_ens21_thucq35_a05_che07`
- Commit: 01440ce
- = (1 − 0.5) · bản 21 (ens_19) + 0.5 · LLM (z-score), ngưỡng học trên 2813 dòng có OOF LLM, chê ×0.7.
- CV nested trên 2813 dòng: bản 21 0.9212 → **0.9268**. 88 ô nhãn chính khác bản 21 trên test.
- LLM = Qwen3.5-9B-Base của Thức (huynhtun812/absa-qwen35-9b-v2s2-f01 fold 0,1 seed 7; absa-qwen35-9b-v2s4-f4 fold 4), cách chia fold riêng của Thức (dl_tmp/thuc/folds), adapter LoRA trong output kernel.
- Điểm public: **0,9278** (lần nộp #47, ~11:34 23/11/2026).
