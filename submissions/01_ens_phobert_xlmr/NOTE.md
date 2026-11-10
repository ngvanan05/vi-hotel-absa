# 01_ens_phobert_xlmr

- Run: `ens_01` = trung bình đều (thang logit chuẩn hóa theo nhãn) của `phobert_mean_e10` + `xlmr_base_mean_e10`
- Commit: chưa có commit
- **CV ngưỡng tối ưu (nested): 0,8941** — đây là số dùng để so sánh
- CV ngưỡng 0,5: 0,6863 (không có ý nghĩa với ensemble: điểm trộn không phải xác suất, nên luôn dùng `thresholds.json`)
- CV từng model: PhoBERT 0,8868 (CI95 0,881–0,893), XLM-R base 0,8812 (CI95 0,875–0,887), ngưỡng 0,5
- Tái lập: suy luận lại trên laptop GPU bằng float32, 0 ô lệch so với Kaggle cho cả hai model
- Tỷ lệ review được dự đoán có chê trên test: 0,449 (train: 0,550), phù hợp với việc test ít lời chê hơn
- Weights: `runs/phobert_mean_e10/weights/`, `runs/xlmr_base_mean_e10/weights/` (tổng khoảng 8 GB)
- Điểm public: (điền sau khi nộp)

- **Đã bị thay bởi 02** (nested 0,910). Chưa nộp; không nên nộp bản này.

- 04:45: đã xóa weights của phobert_mean_e10 và xlmr_base_mean_e10 để lấy chỗ; bản này không còn tái lập được nếu không train lại.
