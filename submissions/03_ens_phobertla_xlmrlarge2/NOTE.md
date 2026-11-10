# 03_ens_phobertla_xlmrlarge2

- Run: ens_03
- Commit: chưa có commit
- CV ngưỡng 0,5: 0.7271
- CV ngưỡng tối ưu (nested): 0.9138
- Điểm public: (điền sau khi nộp)
- Weights: runs/phobert_la_e10/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/

Ghi chú:
- ens_03 = phobert_la_e10 + xlmr_large_mean_e10 + xlmr_large_la_e10 (trung bình đều, thang logit chuẩn hóa theo nhãn).
- Hơn ens_02 (đã nộp, public 0,9102): P = 1,00, hiệu nested CV +0,001 đến +0,007. Mức hơn nhỏ hơn ngưỡng nộp lại (khoảng 0,01), nên **chưa nộp**.
- Tái lập: verify laptop GPU float32, 0 ô lệch so với Kaggle cho cả 3 model.
- Weights nằm trên `/mnt/dual/vi-hotel-absa/runs/` (qua symlink `runs`).
