# v22s_01_b60_full

- Lệnh tái lập (từ gốc repo): `python llm_thuc/v19/final_v22.py --w_b21 0.6 --full --new_seeds qwen35_9b_v2s7,qwen35_9b_v2s8 --full_tags qwen35_9b_full,qwen35_9b_fulls2,qwen35_9b_fulls3,qwen35_9b_fulls4 --out submissions/v22s_01_b60_full/submission.csv`
- Commit: 1630a58
- Thành phần: {'seed_moi': ['qwen35_9b_v2s7', 'qwen35_9b_v2s8'], 'qwen3': 25, 'full': 4, 'qwen35': 30, 'xlmr_la': 10}
- OOF lồng (fold Thức): **0.9312** (v21 0,9306; #55 0,9302). 87 ô khác #55 trên test.
- **Điểm public: 0.9300** (lần nộp #93, 08:48:29 29/11/2026). F1 khen 0.957, F1 chê 0.903, P 0.938, R 0.926, Acc 0.980, kappa 0.916.
