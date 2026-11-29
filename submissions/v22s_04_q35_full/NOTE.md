# v22s_04_q35_full

- Lệnh tái lập (từ gốc repo): `python llm_thuc/v19/final_v22.py --w_b21 0 --gw 0,1,0 --full --new_seeds qwen35_9b_v2s7,qwen35_9b_v2s8 --full_tags qwen35_9b_full,qwen35_9b_fulls2,qwen35_9b_fulls3,qwen35_9b_fulls4 --out submissions/v22s_04_q35_full/submission.csv`
- Commit: 1630a58
- Thành phần: {'seed_moi': ['qwen35_9b_v2s7', 'qwen35_9b_v2s8'], 'full': 4, 'qwen35': 30}
- OOF lồng (fold Thức): **0.9278** (v21 0,9306; #55 0,9302). 119 ô khác #55 trên test.
- **Điểm public: 0.9313** (lần nộp #96, ~08:49 29/11/2026). F1 khen 0.959, F1 chê 0.904, P 0.938, R 0.927, Acc 0.981, kappa 0.919.
