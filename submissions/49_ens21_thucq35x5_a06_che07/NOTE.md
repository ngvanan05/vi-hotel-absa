# 49_ens21_thucq35x5_a06_che07

- Lệnh: `python scripts/ens_llm.py --npz dl_tmp/thuc/thuc_f0.npz dl_tmp/thuc/thuc_f1.npz dl_tmp/thuc/thuc_f2.npz dl_tmp/thuc/thuc_f3.npz dl_tmp/thuc/thuc_f4.npz --alpha 0.6 --name 49_ens21_thucq35x5_a06_che07`
- Commit: 34daef8
- = (1 − 0.6) · bản 21 (ens_19) + 0.6 · LLM (z-score), ngưỡng học trên 4688 dòng có OOF LLM, chê ×0.7.
- CV nested trên 4688 dòng: bản 21 0.9221 → **0.9288**. 101 ô nhãn chính khác bản 21 trên test.
- Qwen3.5-9B công thức Thức đủ 5 fold (f0,f1 seed 7; f2,f3,f4 seed 314, fold theo folds.csv của Thức)
- Điểm public: **0,9221** (lần nộp #48, 15:39:05 23/11/2026).
