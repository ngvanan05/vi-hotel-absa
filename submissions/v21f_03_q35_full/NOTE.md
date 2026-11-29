# v21f_03_q35_full

- Lệnh tái lập (từ gốc repo): `python llm_thuc/v19/final_v22.py --w_b21 0 --gw 0,1,0 --full --new_seeds "" --full_tags qwen35_9b_full,qwen35_9b_fulls2 --out submissions/v21f_03_q35_full/submission.csv`
- Commit: 3ee713e
- Thành phần: {'seed_moi': [], 'full': 2, 'qwen35': 20}
- OOF lồng (fold Thức): **0.9274** (v21 0,9306; #55 0,9302). 111 ô khác #55 trên test.
- **Điểm public: 0.9353** (lần nộp #91, ~00:09 29/11/2026). F1 khen 0.961, F1 chê 0.909, P 0.939, R 0.933, Acc 0.982, kappa 0.923.
