# 02_ens_phobertla_xlmrlarge

- Run: ens_02
- Commit: chưa có commit
- CV ngưỡng 0,5: 0.7187
- CV ngưỡng tối ưu (nested): 0.9098
- **Điểm public: 0,9102** (lần nộp #1, 07:43:36 10/11/2026). F1 khen 0,950; F1 chê 0,870; P 0,916; R 0,908; Accuracy 0,974; kappa 0,893.
- Weights: runs/phobert_la_e10/weights/, runs/xlmr_large_mean_e10/weights/

Ghi chú:
- **Bản đề xuất nộp đầu tiên** (thay cho 01): hơn 01 với P = 1,00, hiệu nested CV +0,011 đến +0,020.
- CV ngưỡng 0,5 không có ý nghĩa với ensemble; luôn dùng `thresholds.json`.
- CV từng model: PhoBERT + label attention 0,901, XLM-R large 0,905 (ngưỡng 0,5).
- Tái lập: suy luận lại trên laptop GPU bằng float32, 0 ô lệch so với Kaggle cho cả hai model.
- Tỷ lệ review dự đoán có chê trên test: 0,443 (train 0,550).

Kết quả public theo khía cạnh (220 mẫu):

| Khía cạnh | F1 khen | P khen | R khen | F1 chê | P chê | R chê |
|---|---|---|---|---|---|---|
| Nhân viên | 0,980 | 0,984 | 0,976 | 0,913 | 0,913 | 0,913 |
| Sạch sẽ | 0,993 | 1,000 | 0,987 | 0,897 | 0,867 | 0,929 |
| Vị trí | 0,951 | 0,918 | 0,987 | 0,818 | 0,818 | 0,818 |
| Phòng | 0,916 | 0,947 | 0,887 | 0,937 | 0,925 | 0,949 |
| Giá trị | 0,964 | 0,976 | 0,952 | 0,857 | 1,000 | 0,750 |
| Ăn uống | 0,962 | 0,943 | 0,980 | 0,864 | 0,905 | 0,826 |
| Tiện nghi | 0,884 | 0,857 | 0,913 | 0,808 | 0,778 | 0,840 |

Nhận xét: public 0,910 khớp nested CV 0,910, nên CV đáng tin và không cần hiệu chỉnh tỷ lệ lời chê. P chê và R chê cân bằng (không báo chê quá nhiều).
