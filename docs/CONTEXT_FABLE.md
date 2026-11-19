# Context: ABSA review khách sạn tiếng Việt — kẹt ở CV ~0,922, public 0,921; cần ý tưởng tăng điểm

Tài liệu bàn giao cho model khác suy nghĩ. Không chứa review nào. **Cập nhật 13/11/2026 3h (bản 4: thêm ViSoBERT chạy lại, XLM-R XL, đo khoảng trống).**
Bạn đã đọc bản 1–2 và từng đề xuất: CafeBERT, dạng câu hỏi có định nghĩa ranh giới, TAPT, trọng số theo khía cạnh,
câu tổng hợp nhắm nhãn yếu, plan G1–G3. **Mục 8 ghi kết quả của tất cả các đề xuất đó.**
Số liệu chi tiết (58 run, 5 lần nộp, F1 từng khía cạnh public): `docs/KET_QUA.md`.

## 1. Bài toán

- **Input:** 1 review khách sạn tiếng Việt. Tên riêng, SĐT, email, URL đã thay bằng `[TEN]`/`[SO]`/`[EMAIL]`/`[URL]`.
- **Output:** 21 nhãn 0/1 = 7 khía cạnh × {nhac, khen, che}.
  - 7 khía cạnh: nhan_vien, sach_se, vi_tri, phong, gia_tri, an_uong, tien_nghi.
  - Vừa khen vừa chê được phép → sigmoid độc lập. Hậu xử lý: `nhac = max(nhac, khen, che)`.
  - "bình thường", "tạm", góp ý đều tính là chê.
- **Metric — ABSA-F1:** trung bình F1 của 14 nhãn khen/che (macro). `nhac` không tính.
- **Dữ liệu:** train 4.688 review; test 732 = 220 public + 512 private. Train lấy dư lời chê. Trung vị 27 từ, p95 ~110. Nhiều teencode, trộn tiếng Anh.
- **Xếp hạng:** mỗi nhóm 1 dòng = lần nộp có **public cao nhất**; sau hạn xếp theo private (nhiều khả năng private của chính lần đó). Bằng điểm (4 chữ số) thì ít lần nộp hơn xếp trên. **Đề không giới hạn số lần nộp.** File `submission.csv` nộp thầy phải đúng file public cao nhất và phải tái lập được.
- **Thang điểm phần Kết quả (4/10):** private < 0,80 → 0; từ 0,80 xếp hạng theo nhóm: top 20% 4,0 · 20–40% 3,5 · …
- **Thời gian:** đóng băng mô hình 20/11; hạn nộp 29/11 (còn ~8 ngày làm mô hình).

## 2. Luật (vi phạm thì cả nhóm 0 điểm) và quyết định của nhóm

- Không đọc hay in text test. Không đưa text test vào LLM. **Không dùng LLM (Qwen, Llama…, kể cả tự fine-tune) làm model dự đoán test.**
- Không gán nhãn tay cho test. Không tìm review gốc trên mạng. **Không dùng dữ liệu ngoài.**
- **Không pseudo-label**, không dùng text test để train dưới bất kỳ hình thức nào (kể cả MLM). Đừng đề xuất lại.
- Được phép: LLM viết lại review **train**, sinh câu tổng hợp từ mô tả nhãn; TAPT trên text train.
- **Tái lập (ưu tiên ngang với điểm):** lưu weights, thầy chạy lại phải ra 0 ô lệch so với `submission.csv`; zip + link tải weights. Mỗi model XLM-R large thêm vào ensemble = +~3,4 GB (fp16, đã cắt bảng từ vựng) và +~2 phút suy luận cho thầy. Model phải suy luận được trên GPU ~6 GB float32 (XLM-R large trở xuống).

## 3. Tài nguyên

- Kaggle T4×2 (16 GB/GPU, không bf16), 30 giờ GPU/tuần/tài khoản, 2 notebook song song. Tuần này: tài khoản 1 và 3 gần hết quota, tài khoản 4 còn ~10 giờ. Quota mới khoảng 17/11 (~90 giờ cho 3 tài khoản).
- XLM-R large LA 5 fold ≈ 2,5–3 giờ trên 1 T4; dạng câu hỏi (7 lượt/review) ≈ 7,7 giờ; PhoBERT base ≈ 0,5 giờ.
- Laptop RTX 4050 6 GB, **RAM 6 GB** (2 lần treo máy khi chạy 2 việc nặng): chỉ suy luận/kiểm tái lập.

## 4. Pipeline

- **Validation:** 5-fold MultilabelStratifiedKFold cố định. Ngưỡng riêng 14 nhãn chọn bằng **nested CV**. Giữ thay đổi khi bootstrap ghép cặp P(mới > cũ) ≥ 0,9.
- **Model:** encoder + head: `label_attention` (7 truy vấn attention → 21 logit), `mean`, hoặc dạng câu hỏi `aq` ("định nghĩa khía cạnh </s> review" → 3 logit/khía cạnh; v2 = câu hỏi ghi rõ ranh giới).
- **Loss:** BCE + `pos_weight = sqrt(neg/pos)`. max_len 256. lr 1e-5 (large) / 2e-5 (base). Early stopping theo ABSA-F1 fold.
- **Ensemble:** z-score logit theo nhãn (thống kê OOF), trung bình đều. Test = 0,5 × trung bình 5 fold + 0,5 × model train toàn bộ dữ liệu.
- **Dữ liệu thêm:** ~1.590 review train do Claude viết lại (v1; v12 thêm 1 lượt); câu viết lại mang fold câu gốc. 333 câu tổng hợp bộ A (vi_tri_che), B (gia_tri_che), D (quy ước ngầm: "bình thường", góp ý…), lọc dedup + TF-IDF + model bất đồng. Bộ C (tiện nghi theo luật viết tay) đã bỏ vì làm hại.

## 5. Kết quả model đơn (nested CV)

| Model | CV |
|---|---|
| TF-IDF + SVM | 0,760 |
| PhoBERT-base-v2 LA + viết lại | 0,900 |
| PhoBERT câu hỏi + viết lại | 0,898 |
| PhoBERT-large / mDeBERTa / e5-large / bge-m3 | 0,884 / 0,890 / 0,904 / 0,899–0,901 |
| CafeBERT | 0,908 |
| XLM-R large LA + viết lại | 0,9116 |
| XLM-R large LA + v12 | 0,9128 |
| XLM-R large câu hỏi v2 | 0,906–0,908 |
| XLM-R large TAPT + LA | 0,9121 |
| **XLM-R large LA + viết lại + 333 câu tổng hợp A/B/D** | **0,9144–0,9148** (tốt nhất) |

Train trên GPU không lặp lại từng bit dù cùng seed: chạy lại lệch ±0,0015–0,002.

## 6. Ensemble và các lần nộp

| Lần | Bản | Thành phần | CV nested | Public |
|---|---|---|---|---|
| 1 | 02 | PhoBERT LA + XLM-R mean | 0,9098 | 0,9102 |
| 2 | 04 | 6 model | 0,9173 | 0,9199 |
| 3 | **05 (đại diện)** | 6 model + viết lại + bản full (2 PhoBERT, 4 XLM-R) | 0,9187 | **0,9210** |
| 4 | 06 | 05, thay XLM-R aug → synthABD; PhoBERT câu hỏi → XLM-R câu hỏi v2 | 0,9216 | 0,9208 |
| 5 | 07 | 4 model chọn tham lam (3 XLM-R + PhoBERT câu hỏi) | 0,9218 | 0,9180 |

- Chọn tham lam từ 11 model có weights: 1 model 0,9130 → 2: 0,9174 → 3: 0,9204 → **4: 0,9218** → 5–8: 0,9208–0,9217. **Trần ensemble ~0,922.**
- Ensemble nhỏ: XLM-R synthABD + PhoBERT LA = 0,9185.
- Micro-F1 14 nhãn ~0,942; macro 21 nhãn ~0,930.

**F1 theo nhãn (bản 06 = ens_10, OOF nested):**

| Nhãn | Số dương train | F1 | P | R |
|---|---|---|---|---|
| nhan_vien_khen | 2469 | 0,979 | 0,977 | 0,981 |
| nhan_vien_che | 598 | 0,891 | 0,891 | 0,891 |
| sach_se_khen | 1506 | 0,993 | 0,993 | 0,993 |
| sach_se_che | 443 | 0,918 | 0,905 | 0,930 |
| vi_tri_khen | 1536 | 0,963 | 0,969 | 0,956 |
| vi_tri_che | 264 | 0,831 | 0,798 | 0,867 |
| phong_khen | 1556 | 0,949 | 0,964 | 0,934 |
| phong_che | 1270 | 0,932 | 0,939 | 0,924 |
| gia_tri_khen | 656 | 0,959 | 0,963 | 0,956 |
| gia_tri_che | 258 | 0,860 | 0,828 | 0,895 |
| an_uong_khen | 867 | 0,962 | 0,965 | 0,960 |
| an_uong_che | 651 | 0,938 | 0,947 | 0,929 |
| tien_nghi_khen | 790 | 0,866 | 0,859 | 0,872 |
| tien_nghi_che | 648 | 0,861 | 0,861 | 0,861 |

## 7. Chẩn đoán

- **Nhiễu nhãn theo quy ước gán ở ca ranh giới:** 31% ô sai là ô cả 8 model đều sai; cặp review gần trùng chỉ cùng nhãn 91–95%. Quy ước tien_nghi gần như xác suất: "tiện nghi" → tien_nghi_nhac chỉ 54%, phong 75%; điều hòa/TV/tủ lạnh → tien_nghi 28–41%; wifi/thang máy → 96–99%. Lỗi FP ở nhãn yếu chủ yếu là sai phạm vi khía cạnh (vd 68/113 FP tien_nghi_che có phong_che=1). Trần thực tế ước ~0,925–0,93.
- **Các model sai giống nhau:** oracle 8 model 0,975 nhưng mọi cách trộn không khai thác được.
- **Public 220 mẫu không phân biệt được các bản ~0,92:** thứ tự theo CV (07 > 06 > 05 > 04) và theo public (05 > 06 > 04 > 07) gần ngược nhau. Suy từ P/R public: gia_tri_che chỉ 8 mẫu dương (1 ô sai = ±0,0045 điểm), vi_tri_che 11, sach_se_che 14. vi_tri_che sai y hệt ở cả 5 bản (2 FN + 2 FP).
- **Nhiễu private (512 mẫu):** std tuyệt đối 0,0074, nhưng nhiễu **ghép cặp** giữa 2 bản ~0,003 (đây là cái quyết định thứ hạng vì mọi nhóm chấm trên cùng mẫu).
- **Test ít lời chê hơn train:** public có ~0,67× số nhãn chê so với tỷ lệ train, khen ~1,1–1,4×. Trên public nhãn chê có P < R (đoán thừa chê nhẹ). Nhưng public vẫn ≈ CV (lệch −0,004 đến +0,003).
- **phong_khen trên public thấp** (0,91–0,93 vs OOF 0,95; sót 7–11/80, kỳ vọng ~5): có thể nhiễu.

## 8. Đã thử, KHÔNG giúp (đừng đề xuất lại)

| Hướng | Kết quả |
|---|---|
| ASL, LLRD, EMA, giảm pos_weight chê, FGM | Model đơn không tăng hoặc ensemble không tăng |
| Thêm epoch, thêm seed | Bão hòa; seed làm ensemble giảm |
| PhoBERT-large, mDeBERTa, e5-large, **CafeBERT** | Kém hơn; CafeBERT làm ensemble giảm (P 0,02) |
| Stacking LR/LightGBM, **trọng số theo khía cạnh** (Caruana, nested) | = trộn đều (P 0,45) |
| Làm mượt ngưỡng bootstrap, cổng nhac, kNN TF-IDF | ±0,0002, P ≤ 0,3 |
| Distillation α 0,3 / 0,5 | −0,0006 / −0,002 |
| XLM-R trên text tách từ | ens +0,0005 (P 0,76) |
| **TAPT** (MLM 4 epoch trên train + câu viết lại, loss 1,72→1,39) | Đơn 0,9121 vs 0,9116 (P 0,62); ens +0,0005 |
| **Câu hỏi v2 có ranh giới** | PhoBERT: kém v1. XLM-R: đơn 0,906–0,908; ens +0,0005–0,001 (P 0,72–0,91); tốn 7,7 giờ |
| 456 câu tổng hợp đủ bộ (có bộ C) | XLM-R = không tổng hợp; tien_nghi_che giảm |
| **333 câu A/B/D** | Model đơn +0,003 (P 0,92; vi_tri_che +0,022, an_uong_che +0,014, phong_che +0,010, **gia_tri_che −0,007**). Ensemble: thay XLM-R +0,0006; PhoBERT + A/B/D thay PhoBERT LA trong ens_10: **−0,001 (P 0,13)** → không truyền sang ensemble |
| **Hiệu chỉnh ngưỡng theo lệch phân bố chê** (trọng số dương chê ×0,5–0,85 khi chọn ngưỡng) | Trên phân bố giả lập chê ×0,67: +0,0012; ×0,5: +0,0037. Nhỏ hơn nhiễu |
| **ViSoBERT chạy lại công bằng** (LA, max_len 320, 15 epoch, lr 3e-5, dữ liệu viết lại) | Đơn 0,8275; ens 05 + ViSoBERT 0,9174 vs 0,9187 (P 0,11) |
| **XLM-R XL (3,5 tỷ) + LoRA r16 mọi Linear**, encoder fp16 đóng băng, lr 2e-4, 8 epoch, dữ liệu như synthABD (pilot fold 0–1) | F1 (0,5) 0,9147/0,9195, TB 0,9171 vs XLM-R large 0,9179. Nested 2 fold: đơn +0,0028 (P 0,75); ens_10 + XL +0,0016 (P 0,90), thấp hơn cả thêm 1 XLM-R large (+0,0023); XL thay XLM-R tốt nhất −0,0017. ~6 phút/epoch/fold T4 → dừng |
| Nộp thêm các bản ngang CV (06, 07) | Public 0,9208 / 0,9180 < 0,9210 |

## 9. Khoảng trống đo được (13/11, OOF ens_10 = 0,9216)

- 1.533 ô sai trên 14 nhãn; 40% là ô cả 6 model cùng sai.
- Muốn 0,93 phải bớt ~11% số ô sai (~165 ô); cả quá trình từ ens_04 (0,9173) lên ens_10 chỉ bớt ~5%. Nếu chỉ dựa vào 4–5 nhãn yếu thì mỗi nhãn phải +2,5–3 điểm F1.
- Tăng cỡ model (XL) không giúp → giới hạn nằm ở nhãn, không ở năng lực model.

## 10. Đang chạy

Không có. Bản đại diện vẫn là 05 (public 0,9210, CV 0,9187), gói tái lập 16 GB đã kiểm 0 ô lệch. Hạn nộp 29/11.

## 11. Câu hỏi

User vẫn muốn 0,93. Cần ý tưởng **mới, hợp lệ theo mục 2, khác mục 8**. Quota GPU: ~90 giờ T4/tuần trên 3 tài khoản (tuần mới ~17/11); laptop RTX 4050 6 GB. Mỗi model thêm vào bộ nộp làm thầy tải thêm ~3–6 GB.

1. Với 40% lỗi là ô mọi model cùng sai và XL không hơn large, còn đòn bẩy **hợp lệ** nào có thể bớt ~10% số ô sai không? Nếu không, nói thẳng và ước lượng trần thực tế.
2. Có cách thiết kế bài toán/loss nào khai thác cấu trúc 21 nhãn (nhac → khen/chê, quy ước ranh giới khía cạnh) mà chưa có trong mục 8, kiểm chứng rẻ trên 1 fold PhoBERT (~5 phút)?
3. Pseudo-label test và fine-tune LLM (Qwen…) đều cần thầy cho phép. Nếu hỏi thầy, hướng nào đáng hỏi hơn, kỳ vọng tăng bao nhiêu, và rủi ro tái lập ra sao?
4. Nếu không còn gì: chiến lược tốt nhất cho private (giữ 05, hay nộp ens_10/ens_11 có CV cao hơn nhưng public thấp hơn — nhớ public cao nhất mới là bản đại diện)?
