# 10_ens7_aug12v2

- Run: ens_12
- Commit: ea9539d
- CV ngưỡng 0,5: 0.7719
- CV ngưỡng tối ưu (nested): 0.9210
- Trọng số chê khi chọn ngưỡng: 1.0
- **Điểm public: 0,9240** (lần nộp #9, 23:50:22 16/11/2026 → BẢN ĐẠI DIỆN MỚI, thay 05). F1 khen 0,950; F1 chê 0,898; P 0,927; R 0,925; Acc 0,977; kappa 0,908.
- So bản 05: CV +0,0023 (P 0,96); khác 66 ô nhãn chính. = ens_10 + xlmr_large_la_e15_aug12_v2 (7 model, blend_with_full, tập cố định).
- CẦN LÀM: pack weights + reproduce.py đối chiếu từng byte (bản đại diện phải tái lập).
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/xlmr_large_aq2_e5_aug_w/weights/, runs/xlmr_large_la_e15_aug12_v2/weights/, runs/phobert_la_e10_aug_full/weights/, runs/xlmr_large_mean_e10_full/weights/, runs/xlmr_large_la_e10_full/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_full/weights/, runs/xlmr_large_la_e15_s7_full/weights/, runs/xlmr_large_aq2_e5_aug_w_full/weights/, runs/xlmr_large_la_e15_aug12_v2_full/weights/
