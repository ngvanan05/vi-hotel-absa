# 05_ens6_full

- Run: ens_09
- Commit: f18474b
- CV ngưỡng 0,5: 0.7640
- CV ngưỡng tối ưu (nested): 0.9187
- **Điểm public: 0,9210** (lần nộp #3, 11/11/2026). F1 khen 0,953; F1 chê 0,889; P 0,912; R 0,933; Accuracy 0,978; kappa 0,906. Thay bản 04 làm bản đại diện.
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/phobert_aq_e5_aug/weights/, runs/phobert_la_e10_aug_full/weights/, runs/xlmr_large_mean_e10_full/weights/, runs/xlmr_large_la_e10_full/weights/, runs/xlmr_large_la_e15_aug_full/weights/, runs/xlmr_large_la_e15_s7_full/weights/, runs/phobert_aq_e5_aug_full/weights/

Ghi chú:
- ens_09 = 6 model của ens_06 (phobert_la_e10_aug, xlmr_large_mean_e10, xlmr_large_la_e10, xlmr_large_la_e15_aug, xlmr_large_la_e15_s7, phobert_aq_e5_aug), trung bình đều trên thang logit chuẩn hóa. Xác suất test của mỗi model = 0,5 × bản 5 fold + 0,5 × bản train toàn bộ dữ liệu (`<tên>_full`, số epoch = trung vị epoch tốt nhất của 5 fold, không nhìn test).
- Ngưỡng và CV chỉ từ OOF bản 5 fold (bản toàn bộ dữ liệu không có OOF): nested 0,9187, hơn ens_04 (bản 04, public 0,9199) với P = 0,86.
- Weights thêm: runs/<tên>_full/weights/full.safetensors cho 6 model.
- Dữ liệu thêm: các run `_aug` dùng `du_lieu_them.csv` bản 1.593 dòng (trước khi bỏ thêm 6 dòng nhận dạng); bản `_full` dùng bản 1.587 dòng.
- Khác bản 04 ở 64/10.248 ô nhãn chính; tỷ lệ dương 0,2064 so với 0,2052.
- Tái lập: 9 run mới verify laptop GPU float32 đều 0 ô lệch; dựng lại cả bản nộp từ xác suất suy luận trên laptop: 0 ô lệch.
- **Lần nộp #6 (23:21:39 12/11/2026): file sinh lại bằng `scripts/reproduce.py` từ gói weights gọn `pack05` (giống hệt từng byte) → public 0,9210, khớp lần #3.** Bản đại diện vẫn là lần #3 (cùng điểm lấy lần sớm hơn).
