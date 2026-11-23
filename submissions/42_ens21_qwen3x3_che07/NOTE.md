# 42_ens21_qwen3x3_che07

- Run: ens_21_q3w3
- Commit: 65070eb
- CV ngưỡng 0,5: 0.7764
- CV ngưỡng tối ưu (nested): 0.9233
- Trọng số chê khi chọn ngưỡng: 0.7
- Trọng số khen khi chọn ngưỡng: 1.0
- Điểm public: **0,9260** (lần nộp #43, 08:29:15 23/11/2026). F1 khen 0,950; F1 chê 0,902 (bản 21: 0,949 / 0,918). Thấp hơn bản 21 0,0075: chủ yếu ở chê (sạch sẽ P 0,778, tiện nghi P 0,786).
- Weights: runs/phobert_la_e10_aug/weights/, runs/xlmr_large_mean_e10/weights/, runs/xlmr_large_la_e10/weights/, runs/xlmr_large_la_e15_aug_synthABD_w/weights/, runs/xlmr_large_la_e15_s7/weights/, runs/xlmr_large_aq2_e5_aug_w/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_320/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_s7_320/weights/, runs/xlmr_large_la_e15_aug_synthABD_w_s13_320/weights/, runs/xlmr_large_la_e15_aug12_v2/weights/, runs/phobert_la_e10_clause/weights/, runs/xlmr_large_la_e10_clause_avg2/weights/, runs/qwen3_8b_last_v2/weights/
- = bản 21 (ens_19, 12 model, test gồm _full như lúc nộp) + Qwen3-8B v2 5 fold (`runs/qwen3_8b_last_v2`, trọng số 3/15), `scripts/ens_add.py --base ens_19 --k 12 --add qwen3_8b_last_v2:3`.
- OOF nested 0,9233 so bản 21 0,9221 (P 0,80). 46 ô nhãn chính khác bản 21 trên test.
- Thầy đồng ý dùng LLM (user báo 23/11). Weights Qwen3-8B (LoRA) chỉ trên Kaggle: andrew1805/train32 (f1), anhxuntrn/train21 (f0), train22 (f2), train23 (f4), huynhtun812/train21 (f3).
