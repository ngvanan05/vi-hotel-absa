# 47_ens21_thucq35_a06_che07

- Lệnh: `python scripts/ens_llm.py --npz dl_tmp/thuc/thuc_f0.npz dl_tmp/thuc/thuc_f1.npz dl_tmp/thuc/thuc_f4.npz --alpha 0.6 --name 47_ens21_thucq35_a06_che07`
- Commit: 01440ce
- = (1 − 0.6) · bản 21 (ens_19) + 0.6 · LLM (z-score), ngưỡng học trên 2813 dòng có OOF LLM, chê ×0.7.
- CV nested trên 2813 dòng: bản 21 0.9212 → **0.9299**. 108 ô nhãn chính khác bản 21 trên test.
- LLM = Qwen3.5-9B-Base của Thức (huynhtun812/absa-qwen35-9b-v2s2-f01 fold 0,1 seed 7; absa-qwen35-9b-v2s4-f4 fold 4), cách chia fold riêng của Thức (dl_tmp/thuc/folds), adapter LoRA trong output kernel.
- Điểm public: **0,9298** (lần nộp #46, 11:33:06 23/11/2026). Thấp hơn Qwen3.5 đơn của Thức (#44, 0,9334).
