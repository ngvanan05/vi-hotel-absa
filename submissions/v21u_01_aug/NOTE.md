# v21u_01_aug

- Lệnh: `python scripts/ens_multi.py --base 0.0 --llm aug:1.0:dl_tmp/thuc/aug_f0.npz,dl_tmp/thuc/aug_f1.npz,dl_tmp/thuc/aug_f2.npz,dl_tmp/thuc/aug_f3.npz,dl_tmp/thuc/aug_f4.npz --name v21u_01_aug`
- Commit: 4321e2c
- = 0.0 · bản 21 + 1.0 · aug (LLM z-score), ngưỡng học trên 4688 dòng, chê ×1.0.
- CV nested trên 4688 dòng: bản 21 0.9232 → **0.9240**. 184 ô nhãn chính khác bản 21 trên test.
- Mô hình đơn lẻ aug (5 fold, fold Thức) — nộp để lấy bảng khía cạnh
- Điểm public: (điền sau khi nộp)
