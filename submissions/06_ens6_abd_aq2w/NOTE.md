# 06_ens6_abd_aq2w

- Run: ens_10
- Commit: ea9539d
- CV ngưỡng 0,5: 0.7663
- CV ngưỡng tối ưu (nested): 0.9216
- **Điểm public: 0,9208** (lần nộp #4, 10:36 12/11/2026). F1 khen 0,949; F1 chê 0,893; P 0,915; R 0,930; Accuracy 0,977; kappa 0,905. Thấp hơn bản 05 (0,9210) → **bản 05 vẫn là bản đại diện**.
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/xlmr_large_aq2_e5_aug_w/weights/, runs/phobert_la_e10_aug_full/weights/, runs/xlmr_large_mean_e10_full/weights/, runs/xlmr_large_la_e10_full/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_full/weights/, runs/xlmr_large_la_e15_s7_full/weights/, runs/xlmr_large_aq2_e5_aug_w_full/weights/

Ghi chú:
- ens_10 = bản 05 (ens_09) với 2 phép thay: `xlmr_large_la_e15_aug` → `xlmr_large_la_e15_aug_synthABD_w` (thêm 333 câu tổng hợp A/B/D, `data/du_lieu_them_tonghop_abd.csv`), `phobert_aq_e5_aug` → `xlmr_large_aq2_e5_aug_w` (dạng câu hỏi theo khía cạnh, câu hỏi v2 có định nghĩa ranh giới). Trộn đều, test = 0,5 × 5 fold + 0,5 × full.
- So với bản 05 trên OOF (nested): 0,9216 vs 0,9187, P = 0,99. Lưu ý: từng phép thay riêng lẻ chỉ 0,9185 (P 0,46) và 0,9197 (P 0,77); tổ hợp chọn sau ~6 lần thử nên có phần lạc quan, kỳ vọng thật ~+0,001–0,002.
- Khác bản 05: 70/10.248 ô nhãn chính; tỷ lệ dương 0,2038 (05: 0,2064).
- Weights 2 run mới tải từ Kaggle acc3 train7 (aq2w) và train8 (synthABD_w), lưu fp16.
- **Verify (12/11 10h30): suy luận lại cả 12 run bằng weights fp16 trên laptop (RTX 4050), ghép ensemble → 0/10.248 ô lệch so với submission.csv.** Ở mức từng run riêng lẻ có 3 ô (synthABD_w) và 1 ô (aq2w) đổi do GPU/fp16, nhưng trung bình ensemble triệt tiêu.
- Weights gọn (fp16 + cắt từ vựng, `scripts/pack_weights.py`) cho dự đoán giống hệt từng bit (đã thử 3 file). Ước tính dung lượng nộp bản 06 ~18 GB (05: ~16 GB).
- Chi phí tái lập so với 05: +~5 GB (PhoBERT aq → XLM-R large), suy luận aq2 chậm ~7 lần (7 lượt/review; ~7 phút trên T4 cho 6 file).
