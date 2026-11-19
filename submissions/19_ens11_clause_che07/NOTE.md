# 19_ens11_clause_che07

- Run: ens_17
- Commit: ea9539d
- CV ngưỡng 0,5: 0.7739
- CV ngưỡng tối ưu (nested): 0.9235
- Trọng số chê khi chọn ngưỡng: 0.7
- **Điểm public: 0,9308** (lần nộp #22, 00:38:25 18/11/2026) → **BẢN ĐẠI DIỆN MỚI** (thay 08 0,9260; vượt nhóm dẫn đầu 0,9263). F1 khen 0,948; F1 chê 0,913; P 0,934; R 0,931; Acc 0,978; kappa 0,916.
- = ens_17 (ens_10 + 3 seed synthABD_w_320 + aug12_v2 + R4 mệnh đề trơn, 11 model) + ngưỡng chê ×0,7. So bản 18 (cùng ensemble, chê ×1,0): phong_che 0,935→0,960, an_uong_che 0,939→0,979, tien_nghi_che 0,830→0,846.
- Weights cần cho tái lập: 6 gói ens_10 + _full (có trên máy), 3 run *_320 và phobert_la_e10_clause (CHỈ có trên Kaggle: train21/train22/train12/train23), xlmr_large_la_e15_aug12_v2 (+_full).
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/xlmr_large_aq2_e5_aug_w/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_320/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_s7_320/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_s13_320/weights/, runs/xlmr_large_la_e15_aug12_v2/weights/, runs/phobert_la_e10_clause/weights/
