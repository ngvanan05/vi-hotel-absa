# v21u_02_asl

- Lệnh: `python scripts/ens_multi.py --base 0.0 --llm asl:1.0:dl_tmp/thuc/asl_f0.npz,dl_tmp/thuc/asl_f1.npz,dl_tmp/thuc/asl_f2.npz,dl_tmp/thuc/asl_f3.npz,dl_tmp/thuc/asl_f4.npz --name v21u_02_asl`
- Commit: 4321e2c
- = 0.0 · bản 21 + 1.0 · asl (LLM z-score), ngưỡng học trên 4688 dòng, chê ×1.0.
- CV nested trên 4688 dòng: bản 21 0.9232 → **0.9006**. 166 ô nhãn chính khác bản 21 trên test.
- Mô hình đơn lẻ asl (5 fold, fold Thức) — nộp để lấy bảng khía cạnh
- **Điểm public: 0.9244** (lần nộp #87, 23:13:37 28/11/2026). F1 khen 0.954, F1 chê 0.895, P 0.941, R 0.912, Acc 0.979, kappa 0.910.
