# 04_ens6

- Run: ens_04
- Commit: f18474b
- CV ngưỡng 0,5: 0.7497
- CV ngưỡng tối ưu (nested): 0.9173
- **Điểm public: 0,9199** (lần nộp #2, 13:57:49 10/11/2026). F1 khen 0,951; F1 chê 0,889; P 0,911; R 0,931; Accuracy 0,978; kappa 0,905.
- Weights: runs/phobert_la_e10/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/phobert_aq_e5/weights/

Ghi chú:
- ens_04 = trung bình đều 6 model: phobert_la_e10, xlmr_large_mean_e10, xlmr_large_la_e10, xlmr_large_la_e15, xlmr_large_la_e15_s7, phobert_aq_e5 (dùng cả 6, không chọn tập con theo OOF).
- Nested CV 0,9173. Hơn ens_02 (đã nộp, public 0,9102): +0,0075, CI95 [+0,004; +0,011], P = 1,00.
- Tái lập: cả 6 model verify laptop GPU float32, 0 ô lệch so với Kaggle.
- Thêm phobert_aq_e8 hoặc xlmr_large_mean_e15 không tăng chắc chắn (ens_05 8 model: 0,9168) → ensemble đã bão hòa quanh 0,917.

Kết quả public theo khía cạnh (220 mẫu):

| Khía cạnh | F1 khen | P khen | R khen | F1 chê | P chê | R chê |
|---|---|---|---|---|---|---|
| Nhân viên | 0,992 | 0,992 | 0,992 | 0,913 | 0,913 | 0,913 |
| Sạch sẽ | 0,993 | 1,000 | 0,987 | 0,875 | 0,778 | 1,000 |
| Vị trí | 0,969 | 0,951 | 0,987 | 0,818 | 0,818 | 0,818 |
| Phòng | 0,930 | 0,948 | 0,912 | 0,933 | 0,972 | 0,897 |
| Giá trị | 0,940 | 0,951 | 0,929 | 0,875 | 0,875 | 0,875 |
| Ăn uống | 0,962 | 0,943 | 0,980 | 0,979 | 0,958 | 1,000 |
| Tiện nghi | 0,870 | 0,870 | 0,870 | 0,830 | 0,786 | 0,880 |

So với lần 1 (ens_02, public 0,9102): +0,0097, khớp mức tăng CV +0,0075. Bản đại diện trên bảng xếp hạng giờ là lần #2.
