# 08_ens10_che07

- Run: ens_10
- Commit: ea9539d
- CV ngưỡng 0,5: 0.7663
- CV ngưỡng tối ưu (nested): 0.9188
- Trọng số chê khi chọn ngưỡng: 0.7
- **Điểm public: 0,9260** (lần nộp #11, 23:51:36 16/11/2026 → BẢN ĐẠI DIỆN MỚI, thay #9 0,9240). F1 khen 0,949; F1 chê 0,903; P 0,933; R 0,923; Acc 0,977; kappa 0,911.
- So bản 06 (cùng ens_10, không chỉnh chê): +0,0052 public — ngưỡng chê ×0,7 ăn đúng lệch phân bố test ít chê (0,67× train).
- CẦN LÀM: verify tái lập từng byte (weights = đúng 12 gói của ens_10/bản 06 + thresholds.json này).
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/xlmr_large_aq2_e5_aug_w/weights/, runs/phobert_la_e10_aug_full/weights/, runs/xlmr_large_mean_e10_full/weights/, runs/xlmr_large_la_e10_full/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_full/weights/, runs/xlmr_large_la_e15_s7_full/weights/, runs/xlmr_large_aq2_e5_aug_w_full/weights/

**ĐÃ NỘP 16/11 (user bỏ giới hạn số lần nộp) — thành bản đại diện.** Ghi chú cũ 12/11: Thử đề xuất của Fable: ens_10 + ngưỡng học với trọng số mẫu dương chê ×0,7. Trên OOF (nested): phân bố train 0,9216 → 0,9188; phân bố giả lập chê ×0,67: 0,9090 → 0,9080 (giảm). Trên ens_09 cùng phép này cho +0,0012 → hiệu ứng là nhiễu. Khác 06: 13 ô (đều ở nhãn chê), khác 05: 77 ô. Giữ thư mục làm bằng chứng cho báo cáo.
