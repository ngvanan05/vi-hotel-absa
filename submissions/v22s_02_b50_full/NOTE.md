# v22s_02_b50_full

- Lệnh tái lập (từ gốc repo): `python llm_thuc/v19/final_v22.py --w_b21 0.5 --full --new_seeds qwen35_9b_v2s7,qwen35_9b_v2s8 --full_tags qwen35_9b_full,qwen35_9b_fulls2,qwen35_9b_fulls3,qwen35_9b_fulls4 --out submissions/v22s_02_b50_full/submission.csv`
- Commit: 1630a58
- Thành phần: {'seed_moi': ['qwen35_9b_v2s7', 'qwen35_9b_v2s8'], 'qwen3': 25, 'full': 4, 'qwen35': 30, 'xlmr_la': 10}
- OOF lồng (fold Thức): **0.9306** (v21 0,9306; #55 0,9302). 72 ô khác #55 trên test.
- **Điểm public: 0.9344** (lần nộp #94, 08:48:52 29/11/2026). F1 khen 0.961, F1 chê 0.907, P 0.944, R 0.928, Acc 0.982, kappa 0.922.
