# v21u_03_bge

- Lệnh: `python scripts/ens_multi.py --base 0.0 --llm bge_m3:1.0:dl_tmp/thuc/bge_m3_f0.npz,dl_tmp/thuc/bge_m3_f1.npz,dl_tmp/thuc/bge_m3_f2.npz,dl_tmp/thuc/bge_m3_f3.npz,dl_tmp/thuc/bge_m3_f4.npz --name v21u_03_bge`
- Commit: 4321e2c
- = 0.0 · bản 21 + 1.0 · bge_m3 (LLM z-score), ngưỡng học trên 4688 dòng, chê ×1.0.
- CV nested trên 4688 dòng: bản 21 0.9232 → **0.8842**. 225 ô nhãn chính khác bản 21 trên test.
- Mô hình đơn lẻ bge_m3 (5 fold, fold Thức) — nộp để lấy bảng khía cạnh
- **Điểm public: 0.9057** (lần nộp #88, ~23:14 28/11/2026). F1 khen 0.944, F1 chê 0.867, P 0.899, R 0.914, Acc 0.972, kappa 0.888.
