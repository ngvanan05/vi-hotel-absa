# 07_ens4_greedy

- Run: ens_11
- Commit: ea9539d
- CV ngưỡng 0,5: 0.7898
- CV ngưỡng tối ưu (nested): 0.9218
- **Điểm public: 0,9180** (lần nộp #5, 14:28:50 12/11/2026). F1 khen 0,949; F1 chê 0,887; P 0,924; R 0,918; Accuracy 0,976; kappa 0,902. Thấp hơn bản 05 (0,9210) → bản 05 vẫn là bản đại diện.
- Weights: runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_aug12_v2/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/phobert_aq_e5_aug/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_full/weights/, runs/xlmr_large_la_e15_aug12_v2_full/weights/, runs/xlmr_large_la_e15_s7_full/weights/, runs/phobert_aq_e5_aug_full/weights/

Ghi chú:
- ens_11 = 4 model chọn tham lam trên OOF từ 11 run có weights (12/11): `xlmr_large_la_e15_aug_synthABD_w`, `xlmr_large_la_e15_aug12_v2`, `xlmr_large_la_e15_s7`, `phobert_aq_e5_aug`; trộn đều, test = 0,5 × 5 fold + 0,5 × full. Bản full của aug12_v2 = `xlmr_large_la_e15_aug12_v2_full` (= `k14out/.../xlmr_large_la_e15_aug12_full`, cùng lần chạy train14 với bản 5 fold; test_probs trùng md5).
- CV nested 0,9218 (chọn trên chính OOF nên hơi lạc quan; ngang bản 06 0,9216). Khác 05: 63 ô; khác 06: 81 ô.
- **Verify (12/11): suy luận lại 8 run trên laptop (fp16 cho 7 run, fp32 cho aug12_v2_full) → 0/10.248 ô lệch.** Từng run: aug12_v2 1 ô, aug12_v2_full 0 ô.
- Weights aug12_v2 (5 fold) đã đổi sang fp16 trong `runs/xlmr_large_la_e15_aug12_v2/weights/`; fp32 gốc vẫn ở `k14out`. Khi đóng gói phải verify lại bản full ở fp16.
- Dung lượng nộp ước tính (fp16 + cắt từ vựng): ~11 GB (3 XLM-R large + 1 PhoBERT), so với ~16 GB của bản 05.
