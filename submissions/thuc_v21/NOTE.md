# thuc_v21 (Thức) — public 0,9422 (cao nhất nhóm, bản đại diện)

- = 0,5 · v19 (`45_thuc_v19`) + 0,5 · bản 21 (`runs_nho/ens_19`, trùng từng byte với `b21/` của Thức); ngưỡng trên OOF ghép, không nhân hệ số chê.
- Tái lập: `python llm_thuc/v19/final_v21.py --b21_oof runs/ens_19/oof.npy --b21_test runs/ens_19/test_probs.npy ...` → 0/15.372 ô lệch (kiểm 24/11).
- OOF nested: 0,9306 (fold Thức); theo folds.csv nhóm 0,9308 (chê ×1, P 1,00 so với bản 49 = 0,9288) / 0,9285 (chê ×0,7).
- Cần xác nhận với Thức: tài khoản Kaggle haozuize/huynhbango của ai; trọng số 0,5/0,20/0,65/0,15 chọn theo OOF hay public.
