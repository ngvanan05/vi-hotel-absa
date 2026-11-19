# 09_v4_ens8

- Run: ens_v4
- Commit: ea9539d
- CV ngưỡng 0,5: 0.7759
- CV ngưỡng tối ưu (nested): 0.9214
- Trọng số chê khi chọn ngưỡng: 1.0
- **Điểm public: 0,9175** (lần nộp #7, 11:12 14/11/2026). F1 khen 0,947; F1 chê 0,887; P 0,909; R 0,930; Accuracy 0,976; kappa 0,901. Thấp hơn bản 05 (0,9210) → **bản 05 vẫn là bản đại diện**; S0 kết thúc, không nộp thêm.
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/phobert_aq_e5_aug/weights/, runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_aug12_v2/weights/, runs/phobert_la_e10_aug_full/weights/, runs/xlmr_large_mean_e10_full/weights/, runs/xlmr_large_la_e10_full/weights/, runs/xlmr_large_la_e15_aug_full/weights/, runs/xlmr_large_la_e15_s7_full/weights/, runs/phobert_aq_e5_aug_full/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_full/weights/, runs/xlmr_large_la_e15_aug12_v2_full/weights/

Ghi chú:
- Ứng viên S0 **V4** (`docs/PLAN_S0_S3.md` mục 7) = bản 05 (6 model) + `xlmr_large_la_e15_aug_synthABD_w` + `xlmr_large_la_e15_aug12_v2` = 8 model. Trộn bằng `src.ensemble.blend_with_full` (w_full 0,5), cùng công thức tái tạo ens_10 lệch 0,0.
- Nested CV 0,9214 vs bản 05 0,9187 (P 0,98). Khác bản 05: 44/10.248 ô nhãn chính; tỷ lệ dương 0,2050 (05: 0,2064).
- Verify (14/11): 6 run bản 05 đã khớp từng byte qua pack05 (12/11); 2 run mới thay bằng xác suất suy luận lại trên laptop (`test_probs_local_auto.npy`) → ghép ensemble **0/10.248 ô lệch**.
- Kế hoạch: nộp đúng 1 lần ngày 19/11 (S0). Public > 0,9210 → V4 thành bản đại diện, đóng gói = pack05 + 2 model (~+7 GB). Không thì bản 05 giữ nguyên.
