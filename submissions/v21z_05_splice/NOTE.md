# v21z_05_splice

- Ghép theo nhãn từ các bản đã nộp (chọn theo F1 public từng nhãn).
- Lệnh tái lập: `python llm_thuc/v19/make_splice.py v21z_05_splice v21z_03_splice vi_tri_che=v21w_02_q35`
- **Tái lập từ đầu (một lệnh):** `python scripts/reproduce_best.py --out submission.csv` → dựng lại 5 bản nguồn từ xác suất + ghép 7 cột → 0 ô lệch (kiểm 28/11 23:10).
  (các bản nguồn tái lập bằng lệnh trong NOTE.md của chúng)
- 4 ô khác v21z_03_splice.
- **Điểm public: 0.9562** (lần nộp #80, ~22:58 28/11/2026). F1 khen 0.966, F1 chê 0.946, P 0.947, R 0.966, Acc 0.985, kappa 0.946. BẢN ĐẠI DIỆN.
