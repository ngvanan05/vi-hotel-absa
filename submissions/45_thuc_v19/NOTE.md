# 45_thuc_v19 (Thức) — lần nộp #45, public 0,9389

- Nguồn: repo private `huynhtun812/absa-v19` (chép vào `llm_thuc/v19/`, xem `SOURCE.txt`).
- = 0,20 · Qwen3-8B-Base QLoRA (25 adapter) + 0,65 · Qwen3.5-9B-Base QLoRA (20) + 0,15 · XLM-R-large LA (10); ngưỡng trên toàn OOF (fold của Thức).
- Tái lập từ xác suất: `cd llm_thuc/v19 && ln -s ../../data data_root && python final_v19.py --data_dir <dir có train.csv, test_blind.csv, folds.csv của Thức>` → 0/15.372 ô lệch (kiểm 24/11).
- OOF nested: 0,9285 (fold Thức); theo folds.csv nhóm 0,9289 (chê ×1) / 0,9255 (chê ×0,7).
- Weights: output các kernel Kaggle liệt kê trong `llm_thuc/v19/README.md` mục 4.
