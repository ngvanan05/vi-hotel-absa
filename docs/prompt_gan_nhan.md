# Khai báo: làm sạch nhãn train có hỗ trợ LLM (R1, 15/11/2026)

Căn cứ đề: "được dùng bất kỳ công cụ nào (kể cả LLM) để làm sạch/chuẩn hóa/làm giàu dữ liệu huấn luyện"
+ plan nhóm (CLAUDE.md mục 9, hạng B.10: "làm sạch nhãn train dựa trên chỗ OOF ensemble cãi mạnh, phải khai báo").
Ngoại lệ nhóm trưởng duyệt 15/11/2026 (CLAUDE.md quy tắc 8).

## Quy trình

1. **Lọc máy (không LLM):** `scripts/flag_nhan.py` — ô nhãn (14 nhãn chính) mà xác suất OOF trung bình
   của 6 model trong ens_10 rất chắc chắn ngược với nhãn gốc (p > 0,9 mà y = 0, hoặc p < 0,1 mà y = 1)
   → `data/nhan_nghi_ngo.csv`: 578 ô / 479 review. Bỏ 6 ô thuộc 11 id có thông tin nhận dạng → 572 ô / 474 review.
2. **LLM đề xuất:** Claude (Fable 5, trong Claude Code) đọc 474 review này cùng nhãn gốc và đề xuất
   cho từng ô: sửa thành 1, sửa thành 0, hoặc giữ nguyên, kèm một dòng lý do viện dẫn quy ước
   `docs/quy_uoc_nhan.md` (P1–P8, A1–A20). Nguyên tắc Claude được giao: chỉ đề xuất sửa khi lỗi rõ ràng
   so với quy ước đa số của người gán gốc; mọi ca ranh giới thật (vd thiết bị trong phòng ↔ tiện nghi chung,
   "khách sạn cũ" thuộc phong hay tien_nghi) đề xuất giữ nguyên. Kết quả: `scripts/build_de_xuat.py`
   → `data/nhan_sua_de_xuat.csv` (572 ô: 186 đề xuất →1, 30 đề xuất →0, 356 giữ nguyên).
3. **Người quyết:** thành viên nhóm duyệt từng ô bằng `scripts/gan_nhan.py` (hiện review + nhãn gốc
   + đề xuất và lý do; phím 1/0/d/Enter). Quyết định cuối lưu `data/nhan_sua.csv` (id, cot, y_moi, ghi_chu —
   không chứa text). Claude không quyết ô nào.

## Cách dùng khi train

- Nhãn sửa chỉ áp vào **loss của phần train mỗi fold** (config `relabel: true`, `src/data.py::apply_relabel`),
  kể cả câu viết lại (khớp theo `source_id`). `data/train.csv` gốc không bị sửa.
- Mọi phép đánh giá (early stopping, OOF, CV, bootstrap) vẫn chấm trên **nhãn gốc**, nên mức tăng đo được
  không phải do tự chấm trên nhãn mình sửa.
- Không áp dụng bất cứ điều gì cho test.

## Prompt/ngữ cảnh đưa cho LLM

Claude làm việc trực tiếp trong repo với ngữ cảnh: `docs/quy_uoc_nhan.md` (toàn văn), định nghĩa 7 khía cạnh
trong đề, và từng khối gồm (id, các ô bị nghi kèm p, nhãn 21 cột hiện tại, text review). Yêu cầu: với mỗi ô
bị nghi, trả lời sửa→1 / sửa→0 / giữ, kèm lý do ngắn viện dẫn mã quy ước; ưu tiên giữ nguyên khi lưỡng lự.
