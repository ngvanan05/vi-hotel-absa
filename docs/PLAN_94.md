# Plan đẩy điểm (22/11 → hạn 29/11 23:59)

Viết 22/11/2026. Mục tiêu: public ≥ 0,94 (khó), giữ top 5, và private tốt nhất có thể. Bản đại diện hiện tại: `21_ens12_Xavg_che07`
(public 0,9335, hạng 5 lúc 22/11). Mọi thay đổi chỉ dùng train + đề; không đưa test cho Claude; LLM chạy trên Kaggle riêng tư.

## 1. Suy luận: cái gì quyết định điểm

**Khoảng cách cần lấp.** Mức thật của bản 21 ≈ 0,9296 (trung bình 17 bản tương đương); 0,9335 đã gồm ~+0,004 may do nộp nhiều.
Muốn một lần public chạm 0,94 thì mức thật phải ≈ 0,935 → cần **cải thiện thật +0,005–0,006** (≈ bớt 10–15/65 ô sai trên 220 review).

**Cái gì đã chứng minh tăng điểm** (đo trên dữ liệu nhóm): ngưỡng riêng từng nhãn (+0,15 so với 0,5), ensemble model khác kiểu sai (+0,02),
R4 mức mệnh đề (+0,01 public), bù lệch phân bố chê ×0,7 (+0,005, 2 lần), dữ liệu viết lại (+0,002–0,005), bản `_full` (+0,001).
**Đã bão hòa**: thêm seed/model cùng loại, chỉnh trọng số, stacking, loss/mẹo train (ASL, LLRD, EMA, FGM, KD, TAPT), sửa nhãn tay.
→ Đòn bẩy còn lại duy nhất đủ lớn: **một model mạnh hơn XLM-R và sai khác với nó** = LLM 7–9B fine-tune đúng cách.

**Bằng chứng về LLM đến nay.** Qwen2.5-7B: công thức 1 fold 0 = 0,904; công thức 2 (bản Instruct + câu mô tả nhiệm vụ + token cuối +
LoRA r64) = 0,917 / 0,912, vẫn tăng ở epoch cuối; ghép vào bản 21 trên fold 0 +0,001–0,002. Qwen3-8B: epoch 1 = 0,8675 (tốt nhất mọi
model) rồi tràn số fp16 → đã sửa (nhánh LoRA fp32, scale 1,0, lr thấp hơn), đang chạy 5 fold. Nhóm KPW1-NHOM8 đạt 0,9375 sau 6 lần nộp
→ mức ~0,935 là làm được với dữ liệu này.

**Vì sao LLM có thể hơn XLM-R ở đúng chỗ mình sai.** 40% lỗi là ô mọi model cùng sai, tập trung ở **ca ranh giới quy ước** (phòng ↔ tiện
nghi, "bình thường/tạm được" là chê, góp ý là chê, khen chung không thuộc khía cạnh). XLM-R chỉ học quy ước gián tiếp qua nhãn; LLM đọc
được **quy ước viết bằng chữ** trong đầu vào → công thức 3 dưới đây đưa quy ước của đề vào câu mô tả nhiệm vụ.

## 2. Công thức LLM 3 (áp cho model mới)

| Thành phần | Công thức 2 (đang chạy) | Công thức 3 |
|---|---|---|
| Câu mô tả nhiệm vụ | 1 câu chung | **Quy ước nhãn đầy đủ của đề**: phạm vi 7 khía cạnh + luật khen/chê/ranh giới (chỉ lấy từ đề, không dữ liệu) |
| Số epoch | 5–6 (còn tăng) | **7**, patience 2 |
| Chống tràn số | fp32 nhánh LoRA (Qwen3) | giữ |
| Lấy biểu diễn | token cuối | token cuối (giữ; thử trung bình 4 lớp cuối nếu còn GPU) |
| max_len | 320 | **448** (khuôn dài hơn; review p95 ~114 từ) |

Nội dung khuôn (từ đề, mục 3): *"Phân loại đánh giá khách sạn theo 7 khía cạnh. Nhân viên: thái độ, tốc độ phục vụ, nhận/trả phòng, xử lý
sự cố, hóa đơn, 'dịch vụ' chung chung. Sạch sẽ: độ sạch phòng, phòng tắm, ga gối, hồ bơi; mùi, ẩm mốc, côn trùng. Vị trí: khoảng cách tới
biển/trung tâm, đi lại, khu xung quanh, tiếng ồn bên ngoài. Phòng: kích thước, nội thất, giường, phòng tắm, thiết bị trong phòng, view,
cách âm, giấc ngủ. Giá trị: đáng tiền hay không, phụ thu, tính tiền sai. Ăn uống: bữa sáng, nhà hàng, bar, đồ uống, thực đơn. Tiện nghi:
hồ bơi chung, spa, gym, khuôn viên, tour, đưa đón, wifi, bãi đỗ xe, thang máy, sảnh. Khen: có ít nhất một lời khen. Chê: có ít nhất một
lời chê, kể cả chê nhẹ, 'bình thường', 'tạm được', góp ý cải thiện. Có thể vừa khen vừa chê. Khen chê chung cho cả khách sạn không thuộc
khía cạnh nào.\nĐánh giá: {text}\nKết luận:"*

## 3. Lịch và cổng quyết định

| Khi | Việc | Cổng / quyết định |
|---|---|---|
| **22/11 ~17h** | Qwen3-8B v2 (lr 5e-5) + v3 (lr 2e-5) fold 0 xong | **G1**: không tràn số và F1 fold 0 ≥ 0,920 → giữ v2 5 fold (fold 1–4 đang chạy). Tràn số → dừng v2, chạy v3 fold 1–4 |
| 22/11 tối | Qwen3.5-9B: chạy thử 0,8B trên laptop (nạp, tên lớp, LoRA cho lớp attention tuyến tính) → đẩy **fold 0 công thức 3** | Nếu Qwen3.5 không chạy được ổn trên T4 → thay bằng **Qwen3-8B công thức 3** |
| **23/11 sáng** | Qwen3-8B đủ 5 fold → gộp OOF, chấm nested; ghép vào bản 21 bằng `ens_eval.py` (trộn đều, ngưỡng chê ×0,7) | **G2**: OOF ensemble ≥ +0,003 so bản 21 (0,9232) → dựng 1–2 bản nộp (chưa nộp nếu thầy chưa trả lời) |
| 23/11 trưa | Qwen3.5-9B / công thức 3 fold 0 xong | **G3**: F1 fold 0 ≥ Qwen3-8B + 0,005 → chạy 5 fold (~25–30 giờ GPU, 3 tài khoản ≈ 10–12 giờ) |
| 24–25/11 | 5 fold model thắng G3; nếu dư GPU: seed 2 của model tốt nhất | Ensemble cuối = bản 21 + 1–2 LLM; trọng số chọn trên OOF nested (1/13 hoặc 2/14), **không dò theo public** |
| 25–26/11 | Tái lập LLM: tải LoRA adapter (≈ 0,6 GB/fold), ghim revision model gốc, `predict.py` hỗ trợ `load_4bit`/`template`/head `last`; **suy luận lại trên Kaggle T4** đối chiếu từng ô | Lệch > 0 ô → tìm nguyên nhân trước khi nộp |
| 26–27/11 | Nộp 3–5 bản có cơ sở (không bốc thăm), ghi log | Bản đại diện = public cao nhất. **Chỉ nộp bản có LLM khi thầy đã cho phép** |
| 28/11 | Đóng băng. Notebook `submission.ipynb`, `HUONG_DAN.md`, `cau_hinh_may.md`, `requirements.txt` đủ thư viện | Chạy lại notebook từ gói weights → khớp submission.csv |
| 29/11 | Dự phòng; nộp zip cho thầy sau khi trang chấm đóng | |

## 4. Ngân sách GPU (quota mới 22/11, ~90 giờ / 3 tài khoản)

- Qwen3-8B v2 5 fold + v3 fold 0: ~27 giờ (đang chạy).
- Qwen3.5-9B hoặc công thức 3: fold 0 ~5 giờ; 5 fold ~25–30 giờ.
- Dự phòng / seed 2 / suy luận tái lập LLM trên T4: ~10 giờ.
- Tổng ≈ 70 giờ → vừa quota; không còn chỗ cho model thứ 3 đủ 5 fold. Quota tuần sau có thể không kịp trước hạn.

## 5. Rủi ro và phương án

| Rủi ro | Phương án |
|---|---|
| Thầy không cho LLM (đề có câu "không đưa văn bản test vào LLM") | Bản 21 đang tái lập (dl_tmp/repro21.log); giữ làm đại diện. Không nộp bản LLM trước khi có câu trả lời |
| Qwen3-8B vẫn tràn số | Dùng v3 (lr 2e-5); hoặc tính 4-bit bằng fp32 (chậm ~2×) |
| Qwen3.5 attention tuyến tính chạy chậm / lỗi trên T4 | Cài `flash-linear-attention` trên Kaggle; không được thì bỏ, dùng Qwen3-8B công thức 3 |
| LLM không tái lập khớp từng ô trên GPU khác | Suy luận chuẩn trên T4 (thầy cũng dùng T4); ghi rõ trong HUONG_DAN |
| Thành viên nộp file ngoài repo vượt bản đại diện | Nhắc nhóm chỉ nộp file trong `submissions/` |

## 6. Kỳ vọng (thật, không lạc quan hóa)

| Kịch bản | Điều kiện | Public dự kiến | Khả năng |
|---|---|---|---|
| Tốt nhất | LLM (Qwen3-8B/Qwen3.5-9B, công thức 3) fold 0 ≥ 0,93 và sai khác rõ | 0,937–0,942 | ~10–15% |
| Khá | LLM ≈ 0,92 | 0,933–0,937 (giữ/lên hạng 3–4) | ~30% |
| Như hiện tại | LLM ≈ 0,915 hoặc lỗi | ~0,933 | ~55% |

Private: mọi kịch bản quanh mức thật ± 0,007; LLM tốt thì private tăng thật, không chỉ public.
