# Plan S0–S3: các bước tăng điểm còn lại (13/11 → 20/11)

Lập 13/11/2026. Trạng thái: **nhóm trưởng duyệt hết (13/11 tối: S1, mở rộng ngoại lệ cho S2, S0)**. Ngoại lệ S2 đã ghi vào `CLAUDE.md` mục 3.8. File này không chứa review nào.
Bối cảnh đầy đủ: `docs/CONTEXT_FABLE.md`; số liệu từng run: `docs/KET_QUA.md`; nhật ký quyết định: `docs/PLAN.md` mục 0.

## 1. Tóm tắt

| | |
|---|---|
| Hiện tại | Bản đại diện `05_ens6_full`: public 0,9210, CV nested 0,9187. CV cao nhất: ens_10 0,9216, ens_11 0,9218 |
| Mục tiêu khả thi | CV ensemble 0,923–0,926 nếu S1 hoặc S2 qua cổng. CV 0,93: dưới 10% |
| Kỳ vọng private so với bản 05 | Trung bình khoảng +0,002; tốt nhất +0,004 đến +0,007; khoảng 50% khả năng không đổi gì |
| Chi phí | 1–2 ngày công, 10–12 giờ GPU T4 |
| Mốc cứng | 20/11 đóng băng mô hình; 29/11 nộp |

Các xác suất và mức kỳ vọng là ước lượng, không phải số đo. Các con số ở mục 2 là số đo.

## 2. Cơ sở: đã đo gì trên OOF (13/11, 0 GPU, chỉ xác suất + nhãn + số từ)

**2.1. Hậu xử lý đã hết chỗ (ens_10 = 0,9216, nested, bootstrap ghép cặp 300 lần)**

| Thử | CV | P(hơn ens_10) |
|---|---|---|
| LR hiệu chỉnh lại từng nhãn | 0,9201 | 0,00 |
| LR từng nhãn + độ dài review | 0,9190 | 0,00 |
| LR trên 3 logit cùng khía cạnh + độ dài | 0,9195 | 0,01 |
| LR trên cả 21 logit ensemble (C 0,1 / 0,01) | 0,9185 / 0,9174 | 0,00 |
| LR trên 21 logit + độ dài + số khía cạnh | 0,9162–0,9166 | 0,00 |
| LR trên 6 model cùng nhãn | 0,9207 | 0,15 |
| LR trên 6 model × 21 nhãn | 0,9184 | 0,00 |
| Ngưỡng riêng theo nhóm độ dài (2 hoặc 3 nhóm) | 0,9198 / 0,9203 | ≤ 0,03 |

Kết luận: không làm thêm gì trên xác suất đã có.

**2.2. Lỗi dồn vào review dài, nhiều khía cạnh (ens_10, 1.533 ô sai)**

| Số từ | Số review | Ô sai | FP | FN | Tỷ lệ sót/ô dương | Tỷ lệ thừa/ô âm |
|---|---|---|---|---|---|---|
| < 15 | 1.152 | 177 | 86 | 91 | 4,4% | 0,6% |
| 15–29 | 1.406 | 355 | 168 | 187 | 5,1% | 1,1% |
| 30–59 | 1.335 | 506 | 257 | 249 | 5,5% | 1,8% |
| 60–99 | 487 | 242 | 110 | 132 | 6,9% | 2,2% |
| ≥ 100 | 308 | 253 | 129 | 124 | 8,9% | 4,4% |

- Review ≥ 60 từ: 17% dữ liệu, 32% ô sai.
- Review nhắc ≥ 3 khía cạnh: 54% dữ liệu, 66% ô sai. Ô sai/review: 0,20 (1 khía cạnh) · 0,28 (2) · 0,30 (3) · 0,42 (4) · 0,58 (5) · 0,64 (6) · 1,43 (7).
- FP và FN cân nhau ở mọi nhóm → không phải lệch ngưỡng, mà là khó quy ý về đúng khía cạnh.
- Ô sai theo số model đơn cùng sai (trên 6): 1 → 6 · 2 → 55 · 3 → 198 · 4 → 296 · 5 → 367 · 6 → 611.

**2.3. So bản 05 với ens_10/ens_11 trên mẫu giả lập giống test (bốc 3.000 lần)**

| Phân bố | Cỡ mẫu | ens_10 − 05 | sd | P(ens_10 > 05) | P(ens_11 > ens_10) |
|---|---|---|---|---|---|
| Như train | 512 | +0,0029 | 0,0039 | 0,78 | 0,51 |
| Raking theo 14 tỷ lệ public | 512 | +0,0025 | 0,0044 | 0,72 | 0,53 |
| Chê ×0,67, khen ×1,15 | 512 | +0,0033 | 0,0048 | 0,75 | 0,49 |
| Raking theo 14 tỷ lệ public | 220 | +0,0026 | 0,0072 | 0,64 | 0,50 |

Kết luận: lớp ens_10 hơn bản 05 khoảng +0,003 trên private với xác suất 0,72–0,78; trên 220 mẫu public chỉ 0,64–0,67, nên việc bản 06/07 thua public không bác được CV.

**2.4. Biến thể cho S0 (gốc = bản 05, 6 model, 0,9187)**

| Biến thể | Thành phần | CV | P(hơn 05) |
|---|---|---|---|
| ens_10 (đã nộp = bản 06) | 05, thay XLM-R aug → synthABD_w, PhoBERT câu hỏi → aq2w | 0,9216 | 0,99 |
| **V4** | 05 + `xlmr_large_la_e15_aug_synthABD_w` + `xlmr_large_la_e15_aug12_v2` (8 model) | 0,9214 | 0,98 |
| **V1** | ens_10 + `xlmr_large_la_e15_aug12_v2` (7 model) | 0,9210 | 0,93 |
| V2 | ens_10 ∪ ens_11 (8 model) | 0,9208 | 0,95 |
| V3 | ens_10 + PhoBERT câu hỏi | 0,9190 | 0,65 (loại) |

## 3. Thứ tự và lịch

| Ngày | Việc | GPU |
|---|---|---|
| 13–14/11 | S1: viết code, thử PhoBERT 5 fold, chấm cổng | 0,5 giờ (acc4) |
| 14–15/11 | S2a: Claude đánh dấu đoạn bằng chứng trên train (nếu được duyệt) | 0 |
| 15–16/11 | S2b: code loss phụ, thử PhoBERT 5 fold, chấm cổng | 0,5–1 giờ (acc4) |
| 17–19/11 | S3: hướng nào qua thì train XLM-R large có weights + full, ghép, kiểm tái lập, nộp | 4–8 giờ (quota mới) |
| 19/11 | S0: chỉ khi S1 và S2 đều thua | 0 |
| 20/11 | Đóng băng dù đang ở đâu | — |

Quy tắc chung: mỗi lần chỉ đổi một thứ; so sánh bằng nested CV + bootstrap ghép cặp (`scripts/ens_eval.py`); train lại cùng config lệch ±0,002 nên chênh nhỏ hơn mức đó coi như bằng.

## 4. S1 — Ghép review khi train (không dùng LLM)

**Ý tưởng.** Khi lấy một mẫu train, với xác suất `p` nối thêm một review khác cùng phần train của fold; nhãn mới = OR từng nhãn của hai review.

**Cơ chế.** Train chỉ có 795 review ≥ 60 từ nhưng nhóm này chứa 32% ô sai. Ghép tạo thêm review dài nhiều khía cạnh mà nhãn vẫn đúng quy ước người gán (không ai viết luật mới như bộ C). Model phải tìm đúng ý của từng khía cạnh trong ngữ cảnh lẫn nhiều khía cạnh.

**Việc cần làm.**
1. `src/train.py`: thêm tham số config `concat_p` (mặc định 0, kết quả cũ không đổi) và `concat_max_words` (chỉ ghép khi mỗi review ≤ ngưỡng, đề xuất 60).
2. Ghép ở mức token id sau khi mã hóa: bỏ token kết thúc của review 1 và token mở đầu của review 2, chèn token phân cách câu, cắt ở `max_len`.
3. Chỉ ghép review gốc với review gốc trong phần train của fold (không ghép với câu viết lại của review đang ở phần validation; câu tổng hợp không ghép).
4. Bốc cặp bằng bộ sinh số ngẫu nhiên riêng theo `seed` + số epoch để tái lập.
5. Không áp dụng lúc suy luận.
6. Config `configs/phobert_la_e10_aug_cat.yaml` = `phobert_la_e10_aug.yaml` + `concat_p: 0.3`. Lưu weights + chạy bản `_full` luôn (PhoBERT rẻ).

**Kiểm chứng.** PhoBERT 5 fold trên acc4 (~30 phút). Chấm:

```bash
python scripts/ens_eval.py base=phobert_la_e10_aug,xlmr_large_mean_e10,xlmr_large_la_e10,xlmr_large_la_e15_aug_synthABD_w,xlmr_large_la_e15_s7,xlmr_large_aq2_e5_aug_w \
  "cat:-phobert_la_e10_aug,+phobert_la_e10_aug_cat"
```

Xem thêm: ô sai ở review ≥ 60 từ và ≥ 3 khía cạnh có giảm không (chạy lại phép đo mục 2.2 trên OOF mới).

**Cổng.** Model đơn nested ≥ 0,9043 (hơn 0,9003 ít nhất 0,004) **và** thay PhoBERT LA trong ens_10 cho P ≥ 0,9. Nếu chỉ đạt một trong hai: thử thêm đúng một mức `concat_p: 0.15`, rồi dừng.

**Rủi ro.** Review ghép không tự nhiên (hai giọng viết; khen và chê cùng khía cạnh từ hai người → `khen=che=1`, vẫn hợp quy ước). Đây là kiểu điều chuẩn; các mẹo điều chuẩn trước (FGM, A/B/D) tăng model đơn nhưng không truyền sang ensemble. Khả năng qua cổng ước khoảng 20%.

**Tái lập.** Không thêm file dữ liệu. Chỉ ảnh hưởng lúc train; suy luận không đổi.

## 5. S2 — Đoạn bằng chứng theo khía cạnh + loss phụ gán thẻ token

**Điều kiện trước.** Ngoại lệ ngày 10/11 chỉ cho Claude **viết lại** review train. Đánh dấu đoạn bằng chứng là cách dùng mới (vẫn đưa text train cho Claude), cần nhóm trưởng mở rộng ngoại lệ và ghi vào `CLAUDE.md` mục 3 trước khi làm. Không áp dụng cho test dưới bất kỳ hình thức nào.

**Ý tưởng.** Với mỗi review train và mỗi nhãn khen/chê đang bằng 1, Claude chép nguyên văn cụm từ trong review là lý do của nhãn đó. **Nhãn giữ nguyên của người gán**: Claude chỉ trả lời "ở đâu", không trả lời "có hay không". Khi train, thêm loss phụ dạy model gán thẻ cho từng token.

**Cơ chế.** Đây là thông tin mới duy nhất còn thêm được: từ nào là lý do của nhãn nào. Head hiện tại chỉ học từ nhãn mức review nên cùng một cụm (vd thiết bị trong phòng) kéo cả `phong` lẫn `tien_nghi`: 68/113 FP `tien_nghi_che` có `phong_che=1`, và 66% ô sai nằm ở review ≥ 3 khía cạnh. Các hướng đã thua đều là điều chuẩn hoặc tăng cỡ model, không thêm thông tin.

**S2a — Tạo dữ liệu.**
1. Bỏ 11 id có thông tin nhận dạng (danh sách trong `CLAUDE.md` mục 3.8).
2. Đầu ra `data/du_lieu_them_bang_chung.csv` (không commit, nộp kèm zip): `id, khia_canh, loai (khen|che), trich` — `trich` là chuỗi con nguyên văn của `text`.
3. Prompt lưu `docs/prompt_bang_chung.md`, ghi công cụ và ngày.
4. Kiểm bằng code: `trich` phải là chuỗi con đúng từng ký tự (không thì bỏ dòng); thống kê % ô dương có ít nhất 1 đoạn theo từng nhãn; ô dương không tìm được bằng chứng thì để trống, **không lật nhãn**.
5. Chạy thử 200 review trước, xem thống kê phủ, rồi mới chạy hết ~4.677 review.

**S2b — Code.**
1. `src/models/transformer.py`: thêm đầu ra mức token 14 chiều (7 khía cạnh × khen/chê), sigmoid.
2. `src/train.py`: `aux_span_weight` (đề xuất 0,3; mặc định 0). Loss phụ = BCE mức token, chỉ tính trên review gốc có đoạn bằng chứng; câu viết lại và câu tổng hợp bị che khỏi loss phụ.
3. Ánh xạ vị trí ký tự → token. PhoBERT dùng text đã tách từ (`segment: true`) nên phải ánh xạ qua bước tách từ; viết kiểm thử riêng cho bước này.
4. Chỉ dùng đoạn bằng chứng của các dòng thuộc phần train của fold. Suy luận bỏ qua đầu ra token → dự đoán test không đổi cách tính.
5. Config `configs/phobert_la_e10_aug_span.yaml`.
6. Chỉ khi bước này qua cổng mới thử thêm head cạnh tranh phạm vi (mỗi token softmax trên 7 khía cạnh + "không thuộc", nhãn review = max mềm qua token).

**Kiểm chứng và cổng.** Như S1 (thay `_cat` bằng `_span`). Xem thêm: số FP `tien_nghi_*` có `phong_*=1` và FP "khía cạnh không được nhắc" ở 5 nhãn yếu. Thử thêm tối đa một mức `aux_span_weight: 0.1` hoặc `1.0`.

**Rủi ro.** Đoạn bằng chứng lệch quy ước người gán ở ca ranh giới (giảm nhẹ nhờ nhãn không đổi). Công đánh dấu ~4.677 review. Khả năng qua cổng ước 25–30%.

**Tái lập.** Thêm 1 file dữ liệu + prompt vào bộ nộp. Weights cùng cỡ (đầu ra token chỉ thêm vài nghìn tham số; có thể bỏ khi đóng gói nhưng đơn giản nhất là giữ).

## 6. S3 — Đưa hướng thắng vào ensemble

Chỉ làm khi S1 hoặc S2 qua cổng. Nếu cả hai qua: thử thêm 1 run PhoBERT gộp cả hai trước.

1. Config XLM-R large LA e15 + dữ liệu như `synthABD_w` + kỹ thuật thắng; 5 fold có weights (~3 giờ T4) + bản `_full` (số epoch = trung vị best epoch, ~0,7 giờ).
2. Ghép: **thay** `xlmr_large_la_e10` (hoặc `_s7`) trong ens_10 bằng run mới, thay PhoBERT LA bằng bản PhoBERT thắng → vẫn 6 model, bộ nộp không to thêm.
3. Chấm bằng `ens_eval.py` với gốc ens_10.
4. **Cổng nộp:** CV ≥ 0,9235 và P ≥ 0,9 so với ens_10.
5. Tải weights fp16 → `scripts/verify.py` từng run → 0 ô lệch → `scripts/make_submission.py` → `--kiem-tra` → `submissions/09_.../` (submission.csv, thresholds.json, ensemble.json, NOTE.md).
6. User nộp. Public > 0,9210 → thành bản đại diện → đóng gói lại bằng `pack_weights.py` + `reproduce.py` (giống hệt từng byte). Public ≤ 0,9210 → bản 05 vẫn đại diện.

Nếu còn quota sau bước 4 và CV còn sát cổng: train thêm đúng 1 XLM-R nữa với kỹ thuật thắng (thay model còn lại), rồi dừng.

## 7. S0 — Đổi bản đại diện (chỉ khi S1 và S2 đều thua)

**Mục đích.** Lớp ens_10 hơn bản 05 khoảng +0,003 trên private (P 0,72–0,78, mục 2.3) nhưng bản 06 thua public đúng 0,0002. Nộp biến thể đã chốt trước theo CV để có cơ hội vượt 0,9210.

**Ứng viên, chốt từ bây giờ, không đổi sau khi thấy public:**
1. **V4** = 05 + `xlmr_large_la_e15_aug_synthABD_w` + `xlmr_large_la_e15_aug12_v2` (CV 0,9214, P 0,98). Là tập cha của bản 05 nên gói tái lập = pack05 + 2 model (~+7 GB), không có model câu hỏi nên suy luận nhanh.
2. **V1** = ens_10 + `xlmr_large_la_e15_aug12_v2` (CV 0,9210, P 0,93).

**Quy trình mỗi ứng viên.** `verify.py` 0 ô lệch cho run chưa kiểm → `make_submission.py` (trộn với bản `_full`, `w_full` 0,5) → `--kiem-tra` → lưu `submissions/<NN>/` → user nộp → ghi `public_summary.csv`, `public_scores.csv`, chạy `scripts/ket_qua.py`.

**Dừng.** Tối đa 2 lần nộp. Bản đầu vượt 0,9210 thì dừng luôn.

**Kỳ vọng.** Khả năng đổi được ước khoảng 40% (hai bản cùng lớp đã thua public, biến thể mới dự đoán gần giống). Nếu đổi được: private +0,002 đến +0,003. Tính gộp khoảng +0,001. Không có rủi ro giảm điểm: bản public thấp hơn không thay bản đại diện.

## 8. Ngân sách GPU

| Việc | Giờ T4 | Tài khoản |
|---|---|---|
| S1 PhoBERT 5 fold + full (+ 1 mức phụ) | 0,5–1,5 | acc4 (còn ~10 giờ tuần này) |
| S2 PhoBERT 5 fold + full (+ 1 mức phụ) | 0,5–1,5 | acc4 |
| S3 XLM-R large 5 fold + full, 1–2 model | 4–8 | quota mới ~17/11 |
| S0 | 0 | — |

Laptop (RAM 6 GB): chỉ `ens_eval.py`, `verify.py`, đóng gói; không chạy 2 việc nặng cùng lúc.

## 9. Điều kiện dừng toàn bộ

- S1 và S2 đều không qua cổng → không train thêm gì; làm S0 rồi chuyển hẳn sang tái lập.
- S3 không đạt 0,9235 / P 0,9 → không nộp bản đó; làm S0.
- 20/11: đóng băng, bản đại diện = lần nộp public cao nhất tại thời điểm đó.

## 10. Không làm (đã có bằng chứng)

Stacking mọi kiểu, ngưỡng theo độ dài, cổng nhac, kNN, trọng số theo khía cạnh · thêm seed, thêm backbone, XLM-R XL · ASL, LLRD, EMA, FGM, distillation, TAPT · bộ câu tổng hợp C, mở rộng A/B/D · hiệu chỉnh ngưỡng theo lệch phân bố chê · pseudo-label, LLM dự đoán test, sửa nhãn train.

## 11. Cần nhóm trưởng quyết

1. Duyệt S1 (không đụng quy tắc nào).
2. Có mở rộng ngoại lệ 10/11 cho việc Claude đánh dấu đoạn bằng chứng trên train (S2) không.
3. Có chấp nhận S0 (tối đa 2 lần nộp thêm) không; quyết định 12/11 là "dừng nộp thử".

## 12. Ghi chép sau mỗi bước

- Mỗi run: 1 dòng `experiments.csv`, chạy `python scripts/ket_qua.py`.
- Mỗi kết quả cổng: cập nhật `docs/PLAN.md` mục 0 và bảng "Trạng thái" dưới đây.

| Bước | Trạng thái | Kết quả |
|---|---|---|
| S1 | p=0,3: đơn nested 0,9060 (gốc 0,8995), thay trong ens_10 0,9195 (P 0,01). p=0,15: đơn 0,9065, thay 0,9202 (P 0,05), thêm làm model thứ 7 0,9199 (P 0,02). **DỪNG S1** (14/11 ~10h50): model đơn tăng +0,007 nhưng ensemble giảm | Trượt cổng ensemble ở cả 2 mức |
| S2a | **Xong 14/11 ~10h15.** `data/du_lieu_them_bang_chung.csv`: 4.551 review, 16.044 cụm, phủ 99,9% ô dương (13.452/13.468), 2 cụm bỏ, 110 cụm khớp lại qua NFC; cụm trung vị 6 từ. Ánh xạ token PhoBERT 15.988/16.044 (99,7%). Đã đưa lên dataset private acc4 | — |
| S2b | w=0,3 (acc4 train11, log xác nhận loss phụ chạy trên 3.741 dòng/fold): đơn nested **0,9010** vs 0,8995 (P 0,84, dưới mốc 0,9043); thay trong ens_10 **0,9201** (P 0,04); thêm làm model thứ 7 0,9200 (P 0,04). Nhãn đích không đổi: tien_nghi_che 0,832 = 0,832, tien_nghi_khen +0,003, vi_tri_che −0,008. **DỪNG S2** (trượt cả 2 điều kiện nên không thử mức w khác) | Trượt |
| S3 | Không làm (S1, S2 đều trượt) | — |
| S0 | V4 `submissions/09_v4_ens8/` (nested 0,9214, verify 0 ô lệch) **nộp lần #7 (11:12 14/11): public 0,9175** < 0,9210 → bản 05 giữ đại diện. **S0 kết thúc; dừng nộp.** | Không đổi được bản đại diện |
