# 21_ens12_Xavg_che07

- Run: ens_19
- Commit: ea9539d
- CV ngưỡng 0,5: 0.7700
- CV ngưỡng tối ưu (nested): 0.9221
- Trọng số chê khi chọn ngưỡng: 0.7
- **Điểm public: 0,9335** (lần nộp #24, 16:32:25 19/11/2026) → **BẢN ĐẠI DIỆN MỚI** (thay 19 0,9308). F1 khen 0,949; F1 chê 0,918; P 0,938; R 0,932; Acc 0,979; kappa 0,919.
- = ens_17 + R4 XLM-R mệnh đề trung bình 2 seed (`xlmr_large_la_e10_clause` seed 42 acc3 train15 + `_s7` acc4 train14) + chê ×0,7; 12 model, CV nested 0,9221.
- Weights CHỈ trên Kaggle: 3 run *_synthABD_w*_320 (train21/22/12 acc1/acc1/acc4), phobert_la_e10_clause (train23 acc1), xlmr_large_la_e10_clause (train15 acc3), xlmr_large_la_e10_clause_s7 (train14 acc4). KHÔNG xóa các kernel này.
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/xlmr_large_aq2_e5_aug_w/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_320/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_s7_320/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_s13_320/weights/, runs/xlmr_large_la_e15_aug12_v2/weights/, runs/phobert_la_e10_clause/weights/, runs/xlmr_large_la_e10_clause_avg2/weights/

- **Tái lập 22/11: 0/10.248 ô lệch.** `python scripts/reproduce.py --pack dl_tmp/pack_b21 --ensemble submissions/21_ens12_Xavg_che07/ensemble.json --ref submissions/21_ens12_Xavg_che07/submission.csv` (GPU RTX 4050 6 GB, float32). Gói: pack05 (4 run + _full), pack21 (6 run 320/R4), dl_tmp/pack21b (synthABD_w, aq2w, aug12_v2 + _full); thành viên R4 XLM-R = TB 2 seed (avg_of); _full chỉ cho 7 thành viên ghi trong full_runs.
