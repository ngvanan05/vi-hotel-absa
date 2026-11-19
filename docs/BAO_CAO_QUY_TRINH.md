# Báo cáo quy trình train — ABSA review khách sạn tiếng Việt (nhóm KPW2.18)

Cập nhật 15/11/2026. Tài liệu bàn giao để thảo luận với agent khác: mô tả **toàn bộ quy trình đã làm, từng bước, kết quả đo được, những gì đã thử và thất bại**, để tìm cách train lại từ đầu tốt hơn. **Không chứa review nào** (luật cuộc thi). Số liệu chi tiết từng run: `docs/KET_QUA.md`; nhật ký quyết định: `docs/PLAN.md`, `docs/PLAN_S0_S3.md`.

**Bối cảnh mới:** có nhóm khác đạt **0,9263** (nhiều khả năng là điểm public 220 mẫu). Nhóm mình: public cao nhất 0,9210, CV nested 0,9187–0,9218. User chấp nhận train lại từ đầu nếu có hướng tốt hơn.

---

## 1. Bài toán và metric

- Input: 1 review tiếng Việt (tên riêng/SĐT/email/URL đã thay bằng `[TEN]`, `[SO]`, `[EMAIL]`, `[URL]`). Có teencode, trộn tiếng Anh, ~3% train không dấu (test 0,1%).
- Output: 21 nhãn 0/1 = 7 khía cạnh (`nhan_vien, sach_se, vi_tri, phong, gia_tri, an_uong, tien_nghi`) × {`nhac`, `khen`, `che`}. `che=1` kể cả chê nhẹ, "bình thường", góp ý. Vừa khen vừa chê → cả hai = 1 (phong có 328 review như vậy) → dùng sigmoid độc lập.
- **Metric: ABSA-F1 = trung bình F1 của 14 nhãn khen/chê** (macro, mỗi nhãn nặng như nhau). `nhac` không tính.
- Dữ liệu: train 4.688 review; test 732 = **220 public** (điểm hiện ngay) + **512 private** (xếp hạng cuối). Độ dài trung vị 27 từ, p95 ~110, 1% > 200 từ.
- Mẫu dương train (khen/chê): nhan_vien 2469/598 · sach_se 1506/443 · vi_tri 1536/**264** · phong 1556/1270 · gia_tri 656/**258** · an_uong 867/651 · tien_nghi 790/648.
- **Train lấy dư lời chê** (đề nói). Suy ra từ P/R public: test có tỷ lệ chê ≈ 0,67× train, khen ≈ 1,1–1,4×.
- Chấm điểm 10: phần Kết quả 4đ (private < 0,80 = 0đ; còn lại xếp hạng giữa các nhóm), tái lập 2đ (thầy chạy lại, phải khớp `submission.csv`), so sánh hướng 1,5đ, chỉ số tin cậy 1đ, chi phí + phân tích lỗi 1,5đ.

## 2. Luật ràng buộc (vi phạm = cả nhóm 0 điểm)

- Không đưa text `test_blind.csv` vào LLM/prompt, không dùng LLM sinh nhãn test, không gán tay test, không tìm review gốc trên mạng. Đề nêu tên "ChatGPT, Gemini, Claude, Llama, Qwen…" → nhóm **không fine-tune LLM sinh (Qwen/Llama) làm model dự đoán**.
- Được dùng LLM để làm sạch/chuẩn hóa/làm giàu **dữ liệu train** (phải nộp `du_lieu_them.csv` + prompt).
- Pipeline phải chạy lại được từ train.csv → submission.csv; seed cố định; nộp weights.
- Quyết định riêng của nhóm: **không pseudo-label test, không dữ liệu ngoài** (chưa được thầy cho phép). Claude chỉ làm việc với train qua code/thống kê, trừ 3 ngoại lệ được duyệt: đọc ví dụ sai OOF (phân tích lỗi), viết lại review train (paraphrase), đánh dấu đoạn bằng chứng trên train.
- Bảng xếp hạng lấy lần nộp có **public cao nhất** làm bản đại diện (bằng điểm thì ít lần nộp hơn xếp trên); file đó phải tái lập được.

## 3. Tài nguyên

- Laptop RTX 4050 6 GB VRAM, RAM 6,4 GB (chỉ chạy model base, đánh giá, đóng gói).
- Kaggle T4×2 (16 GB/GPU), 3 tài khoản thành viên ~30 giờ/tuần mỗi tài khoản, chế độ private. Không có bf16 → train fp16 + GradScaler.

## 4. Quy trình train hiện tại (từng bước)

### 4.1. Chia fold
`MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratify theo 14 nhãn chính → `data/folds.csv`, **mọi model dùng chung**. Câu viết lại mang fold của câu gốc, chỉ vào train khi câu gốc thuộc phần train của fold.

### 4.2. Tiền xử lý (`src/preprocess.py`)
1. NFC Unicode, chữ thường, gộp ký tự lặp ≥ 3 lần.
2. 4 placeholder `[ten] [so] [email] [url]` thêm vào tokenizer làm special token (embedding mới, học khi train).
3. PhoBERT: tách từ bằng underthesea (giữ nguyên placeholder). XLM-R: không tách từ.
4. Không bỏ stopword, dấu câu, emoji.
5. (Tùy chọn, đã thử 14/11, không giúp) chuẩn hóa teencode theo `assets/teencode.json`.

### 4.3. Dữ liệu thêm (do Claude tạo từ train, lưu `data/du_lieu_them*.csv`)
| File | Nội dung | Dùng ở |
|---|---|---|
| `du_lieu_them.csv` (1.587 dòng) | Viết lại (paraphrase) review train, giữ nhãn gốc | "aug" — mọi model bản 05 |
| `du_lieu_them_v12.csv` (3.062) | Viết lại thêm đợt 2 | "aug12" |
| `du_lieu_them_tonghop_abd.csv` (333) | Câu tổng hợp sinh từ mô tả nhãn (không từ review), nhắm nhãn yếu: A = vi_tri_che, B = gia_tri_che, D = an_uong/phong | "synthABD" |
| `du_lieu_them_bang_chung.csv` (16.044 cụm) | Claude chép nguyên văn cụm từ là bằng chứng của từng nhãn khen/chê = 1 (nhãn giữ nguyên) | loss phụ S2 (thất bại) |

### 4.4. Mô hình (`src/models/transformer.py`)
- Encoder Hugging Face + head:
  - `mean`: mean pooling → Linear 21.
  - **`label_attention` (LA, tốt nhất)**: 7 vector truy vấn (1/khía cạnh) attention lên token → vector riêng mỗi khía cạnh → Linear(hidden, 3) dùng chung → 21 logit.
  - Dạng câu hỏi (`aq`): input "định nghĩa khía cạnh </s> review", 7 lượt/review → 3 đầu ra (tốn ×7 compute; dùng làm model đa dạng cho ensemble).
- Loss: `BCEWithLogitsLoss(pos_weight = sqrt(neg/pos))` theo từng nhãn.
- Optimizer AdamW, weight decay 0,01, warmup 10%, linear decay, clip grad 1,0, fp16 AMP, dynamic padding + gom batch theo độ dài.
- Early stopping theo ABSA-F1 của fold validation (ngưỡng 0,5), patience 3.

Siêu tham số chính:

| Model | Backbone | max_len | batch × accum | lr encoder / head | epoch |
|---|---|---|---|---|---|
| PhoBERT LA | vinai/phobert-base-v2 | 256 | 16 × 1 | 2e-5 / 1e-3 | 10 |
| XLM-R LA | FacebookAI/xlm-roberta-large | 256 | 8 × 2 | 1e-5 / 1e-3 | 15 |
| XLM-R mean | xlm-roberta-large | 256 | 8 × 2 | 1e-5 / 1e-3 | 10 |
| câu hỏi aq / aq2 | phobert-base-v2 / xlm-roberta-large | 256 | — | — | 5 |

### 4.5. Ngưỡng và hậu xử lý (`src/threshold.py`)
- Ngưỡng riêng 14 nhãn, quét 0,05–0,95 bước 0,01, lấy trung vị các ngưỡng trong 0,002 của F1 tốt nhất.
- **CV nested**: ngưỡng của mỗi fold học trên 4 fold còn lại → con số dùng để so sánh mọi thứ.
- Luật `nhac = max(nhac, khen, che)`.

### 4.6. Ensemble (`src/ensemble.py`)
- Mỗi model: logit OOF chuẩn hóa z-score theo nhãn (mean/std của OOF chính model đó), trộn **trung bình đều** các model, rồi tối ưu ngưỡng nested.
- Test = 0,5 × trung bình 5 model fold + 0,5 × model train trên toàn bộ dữ liệu (`_full`, số epoch = trung vị best epoch).
- Quy tắc giữ thay đổi: CV nested tăng **và** bootstrap ghép cặp P(mới > cũ) ≥ 0,9.

### 4.7. Tái lập
Weights fp16 + cắt bảng từ vựng (chỉ giữ dòng embedding của token xuất hiện trong train+test) → bản 05 = 16 GB, `scripts/reproduce.py` sinh lại `submission.csv` giống hệt từng byte (6,5 phút trên RTX 4050). Suy luận test bằng float32.

## 5. Kết quả

### 5.1. Model đơn (CV nested, 5 fold)
| Model | CV | Ghi chú |
|---|---|---|
| TF-IDF + LR / SVM | 0,753 / 0,760 | baseline |
| ViSoBERT (chạy lại công bằng) | 0,8275 | kém xa |
| PhoBERT-large LA | 0,884 | kém PhoBERT-base |
| mDeBERTa-v3-base LA | 0,890 | |
| PhoBERT-base LA | 0,898–0,901 | rẻ (~25 phút/5 fold) |
| PhoBERT LA + ghép review (S1, concat_p 0,3) | **0,906** | đơn tăng rõ, ensemble không |
| bge-m3 / e5-large / CafeBERT LA | 0,900 / 0,904 / 0,908 | đều là họ XLM-R |
| XLM-R large mean | 0,904 | |
| XLM-R large LA e15 + aug | 0,912 | |
| **XLM-R large LA e15 + aug + synthABD** | **0,9144–0,9148** | model đơn tốt nhất |
| XLM-R XL (3,5 tỷ) + LoRA r16 (pilot 2 fold) | ~0,917 ở ngưỡng 0,5 (large cùng fold 0,918) | không hơn large |

Dao động khi **chạy lại y hệt cùng config/seed** (GPU không tất định): model đơn ±0,0015; ensemble ±0,002 khi chỉ thay 1 model bằng bản chạy lại.

### 5.2. Ensemble và các lần nộp
| Lần | Bản | Thành phần | CV nested | Public |
|---|---|---|---|---|
| 1 | 02 | PhoBERT LA + XLM-R mean | 0,9098 | 0,9102 |
| 2 | 04 | 6 model (PhoBERT LA, XLM-R mean, XLM-R LA e10, LA e15, LA e15 seed 7, PhoBERT câu hỏi) | 0,9173 | 0,9199 |
| 3 | **05 (đại diện)** | 6 model như 04 nhưng dùng dữ liệu viết lại + trộn bản `_full` | 0,9187 | **0,9210** |
| 4 | 06 (ens_10) | 05, thay XLM-R aug → synthABD, PhoBERT câu hỏi → XLM-R câu hỏi v2 | **0,9216** | 0,9208 |
| 5 | 07 (ens_11) | 4 model chọn tham lam | **0,9218** | 0,9180 |
| 6 | 05 tái lập từ gói weights | — | 0,9187 | 0,9210 |
| 7 | 09 (V4) | 05 + 2 XLM-R (8 model) | 0,9214 | 0,9175 |

**Public 220 mẫu không phân biệt được các bản CV 0,9187–0,9218** (public 0,9175–0,9210, thứ tự gần như ngược CV). Một ô sai ở `gia_tri_che` (8 mẫu dương trên public) đổi điểm public ±0,0045. Nhiễu lấy mẫu private (512): std 0,0074.

### 5.3. F1 theo nhãn (ens_10, OOF nested)
| Nhãn | F1 | Nhãn | F1 |
|---|---|---|---|
| nhan_vien khen / chê | 0,979 / 0,891 | gia_tri khen / chê | 0,959 / 0,860 |
| sach_se khen / chê | 0,993 / 0,918 | an_uong khen / chê | 0,962 / 0,938 |
| vi_tri khen / chê | 0,963 / **0,831** | tien_nghi khen / chê | **0,866 / 0,861** |
| phong khen / chê | 0,949 / 0,932 | | |

## 6. Chẩn đoán lỗi (đo trên OOF, chỉ xác suất + nhãn + thống kê)

- 1.533 ô sai trên 14 nhãn. **40% là ô cả 6 model cùng sai** (611 ô); oracle chọn model đúng nhất = 0,975 nhưng mọi cách trộn không khai thác được.
- **Lỗi phạm vi khía cạnh, không phải khen/chê:** FP ở nhãn yếu 51–86% là "khía cạnh không được nhắc" theo nhãn thật; 68/113 FP `tien_nghi_che` có `phong_che=1` (lẫn tiện nghi ↔ phòng). Người gán gán từ "tiện nghi" vào phong 75% / tien_nghi 54%; thiết bị trong phòng (điều hòa, tivi…) vào tien_nghi 28–41% → quy ước gần như ngẫu nhiên ở lớp review lớn.
- Review gần trùng nhau chỉ cùng nhãn 91–94% → nhiễu nhãn đáng kể.
- **Lỗi dồn vào review dài, nhiều khía cạnh:** review ≥ 60 từ = 17% dữ liệu, 32% ô sai; review ≥ 3 khía cạnh = 54% dữ liệu, 66% ô sai. FP ≈ FN ở mọi nhóm độ dài → không phải lệch ngưỡng.
- Không do cắt chuỗi (0,8% review > 256 token). Teencode: sau khi khử độ dài chỉ gắn với ~5% ô sai.
- Muốn từ 0,9216 lên 0,93 cần bớt ~11% số ô sai (~165 ô); toàn bộ phần tăng từ bản 04 lên 06 chỉ bớt ~5%.

## 7. Đã thử, KHÔNG giúp ensemble (thường: model đơn tăng nhưng ensemble không)

| Nhóm | Thử | Kết quả |
|---|---|---|
| Backbone | ViSoBERT, PhoBERT-large, mDeBERTa, e5-large, bge-m3, CafeBERT, **XLM-R XL + LoRA** | Không hơn XLM-R large; XL ghép ensemble +0,0016 (< mức thêm 1 XLM-R large) |
| Head | mean, LA, câu hỏi v1/v2 | LA tốt nhất; câu hỏi chỉ thêm đa dạng nhỏ |
| Loss / mẹo | ASL, giảm pos_weight chê, LLRD, EMA, FGM, distillation (α 0,3/0,5), TAPT (MLM trên train) | ±0,001 ensemble |
| Dữ liệu | Viết lại (aug, aug12), 456 câu tổng hợp, 333 câu A/B/D, **ghép 2 review khi train (S1)**, **loss phụ gán thẻ token theo đoạn bằng chứng (S2)**, teencode | Viết lại có ích (+0,002–0,005 đơn). Còn lại: đơn tăng tới +0,006 (S1) nhưng thay vào ensemble **giảm** (P ≤ 0,05) |
| Seed / số model | thêm seed, thêm model cùng loại, 7–8 model | Bão hòa ~0,920–0,922 |
| Hậu xử lý | ngưỡng nested, làm mượt bootstrap, cổng nhac, kNN, stacking LR/LightGBM (nhiều biến thể), trọng số theo khía cạnh (Caruana), ngưỡng theo nhóm độ dài, hiệu chỉnh lệch phân bố chê | Không cách nào hơn trộn đều + ngưỡng nested |

Hiện tượng lặp lại: **mọi cải tiến làm model đơn tốt hơn ở đúng những chỗ ensemble đã làm tốt**, nên ensemble không tăng.

## 8. Chi phí
- PhoBERT LA 5 fold: ~25 phút T4. XLM-R large LA e15 5 fold: ~2,5–3 giờ T4 (VRAM 11 GB). XLM-R câu hỏi v2: 7,7 giờ. XL + LoRA: ~6 phút/epoch/fold, VRAM 10 GB.
- Suy luận 6 model + bản full: 6,5 phút RTX 4050.

## 9. Câu hỏi để thảo luận

1. Nhóm khác đạt 0,9263 (có thể là public 220 mẫu; public của mình dao động 0,9175–0,9210 với CV gần như bằng nhau, độ lệch chuẩn public giữa các bản ~0,003, theo nhiễu lấy mẫu ~0,011). Khoảng cách +0,005 có chắc là model tốt hơn thật không, hay trong vùng may rủi? Nếu thật, những khác biệt nào trong quy trình (mục 4) có khả năng nhất tạo ra nó?
2. Nếu train lại từ đầu, bạn sẽ thay đổi gì trong **thiết kế** (head, loss, cách biểu diễn nhãn 21 chiều, cấu trúc nhac → khen/chê, xử lý review nhiều khía cạnh) — những thứ chưa có trong mục 7?
3. Có lựa chọn **siêu tham số** nào có thể đang sai hệ thống (lr 1e-5 cho XLM-R large, batch hiệu dụng 16, max_len 256, pos_weight sqrt, early stopping theo F1 ngưỡng 0,5, trộn 0,5 bản full) mà đáng kiểm tra lại?
4. Cách chọn model/ensemble theo CV nested + bootstrap có vấn đề gì không (ví dụ quá khớp OOF khi chọn trong nhiều biến thể)?
5. Với luật ở mục 2 và ~90 giờ GPU T4/tuần, đến hạn 29/11 (đóng băng 20/11), kế hoạch train lại cụ thể nào có kỳ vọng cao nhất? Cho mức tăng kỳ vọng và cách kiểm chứng rẻ (ưu tiên PhoBERT 5 fold ~25 phút).
