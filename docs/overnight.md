# Chạy qua đêm 10/11/2026

Claude tự giám sát bằng /loop. Mỗi lần thức dậy: đọc file này, làm việc đầu tiên chưa xong trong hàng đợi, ghi nhật ký ở cuối file.

## Quyền hạn

Nhóm trưởng giao toàn quyền quyết định kỹ thuật (10/11/2026, 00:15): được tự chọn thí nghiệm, viết code mới, train lại, bỏ hướng kém, miễn bám quy tắc của đề và giới hạn dưới đây. Mục tiêu: CV và CV mô phỏng ít chê càng cao càng tốt, bản cuối phải tái lập được.

## Giới hạn (bắt buộc)

- Không nộp bài (nhóm trưởng tự nộp bằng gmail và mã 6 số), không commit, không push, không đổi chế độ private của dataset hay notebook Kaggle.
- Quy tắc đề: không dùng test để train hay chọn ngưỡng, trọng số, epoch; không pseudo-label; không dữ liệu ngoài; không LLM sinh nhãn test; không gửi text train cho LLM. Dữ liệu LLM sinh (nếu có) chỉ từ mô tả nhãn, lưu vào `du_lieu_them.csv`.
- Không đọc hay in text của `test_blind.csv`; không đọc text train (chưa tới bước phân tích lỗi).
- Không mở trang Kaggle bằng trình duyệt; chỉ dùng `.venv/bin/kaggle`.
- Ngân sách GPU Kaggle đêm nay: tối đa 8 giờ (cộng thời gian các lần chạy), để còn quota cho phần còn lại của tuần. Hết thì chỉ đánh giá, không đẩy thêm.
- Mỗi thí nghiệm chỉ đổi một thứ; giữ theo quy tắc trong `docs/PLAN.md` mục 5.
- Lỗi lặp lại 2 lần ở cùng một bước: bỏ qua bước đó, ghi lại, làm bước tiếp theo.
- Chỉ train trên laptop khi không có lựa chọn khác; suy luận kiểm tra trên laptop thì được.

## Quy trình khi một lần chạy Kaggle xong

1. Tải output vào `dist/kaggle_out_<notebook>/`, chuyển `runs/<tên>/` vào `runs/`, nối dòng mới của `experiments.csv`.
2. Chỉ lọc các dòng tiến độ của log (fold, CV, lỗi); không in phần khác.
3. `scripts/verify.py --run <tên> --device cuda`: ghi số ô lệch giữa Kaggle và laptop.
4. `scripts/compare.py` với run tốt nhất hiện có; `scripts/ensemble.py --runs <mọi run Transformer tốt> tfidf_svm`.
5. Cập nhật bảng kết quả bên dưới.

## Hàng đợi

1. [x] `train2`: PhoBERT-v2 + XLM-R base (10 epoch): 0,887 và 0,881.
2. [~] `train`: ViSoBERT 10 epoch kẹt trong hàng đợi hơn 2 giờ. **Bỏ ưu tiên**: ViSoBERT kém PhoBERT 0,12, và trộn vào làm giảm ensemble. Để nó tự chạy nếu được cấp GPU, không đẩy lại.
3. [~] Đang chạy trên `train2` (2 GPU song song): PhoBERT + label-wise attention (`phobert_la_e10`) và XLM-R large (`xlmr_large_mean_e10`, batch 8 × accum 2, lr 1e-5).
4. [ ] Sửa lỗi nạp `5CD-AI/Vietnamese-Sentiment-visobert`, chạy nếu sửa được.
5. [x] (01:15, `submissions/01_ens_phobert_xlmr/`, nested CV 0,894.) Nếu ensemble tốt nhất ≥ 0,80 và verify có 0 ô lệch: chạy `scripts/ensemble.py --save ens_01` rồi `scripts/make_submission.py --run ens_01 --name 01_ens`. **Không nộp**, chờ nhóm trưởng.
6. [ ] Nếu còn ngân sách, theo thứ tự (mỗi lần đổi một thứ, trên backbone tốt nhất): ASL thay BCE; `pos_weight` thấp hơn cho nhãn chê; LLRD 0,9; EMA.
7. [ ] Backbone tốt nhất với seed khác (để tăng đa dạng cho ensemble).
8. [ ] Sau mỗi kết quả mới: chạy lại ensemble trên mọi run tốt; nếu tốt hơn `ens_01` rõ rệt và tái lập được thì tạo bản `submissions/` mới (vẫn không nộp).

Được thêm hoặc đổi thứ tự các mục trên nếu kết quả cho thấy hướng khác tốt hơn; ghi lý do vào nhật ký.

## Bảng kết quả

| Run | CV (0,5) | Nested | Ghi chú |
|---|---|---|---|
| tfidf_svm | 0,757 | 0,760 | |
| visobert_mean (5 epoch) | 0,766 | 0,768 | test_probs fp16 cũ, không dùng để nộp |
| ensemble visobert + svm | | 0,792 | |
| **phobert_mean_e10** | **0,887** (CI 0,881–0,893) | 0,888 | Kaggle T4 20,5 phút; verify 0 ô lệch |
| xlmr_base_mean_e10 | 0,881 (CI 0,875–0,887) | 0,883 | 33 phút; verify 0 ô lệch |
| ens_01 = phobert + xlmr_base | | 0,894 | Thêm SVM hay ViSoBERT đều làm giảm |
| **phobert_la_e10** (label attention) | **0,901** (CI 0,895–0,906) | 0,898 | Hơn phobert_mean: P = 1,00, +0,006 đến +0,015 |
| **xlmr_large_mean_e10** | **0,905** (CI 0,899–0,910) | 0,904 | 91 phút, VRAM 11 GB; hơn base: P = 1,00 |
| phobert_la + xlmr_large (ens_02) | | 0,910 | `submissions/02_...` |
| phobert_la_asl / llrd / ema / chepw07 | 0,893 / 0,899 / 0,895 / 0,898 | 0,899 / 0,898 / 0,893 / 0,896 | Không hơn phobert_la; không lưu weights |
| xlmr_large_la_e10 | 0,906 (CI 0,901–0,912) | 0,906 | 92 phút |
| **ens_03 = phobert_la + xlmr_large_mean + xlmr_large_la** | | **0,914** | Tốt nhất hiện tại; chờ weights để verify |

## Nhật ký

- 00:15 Bắt đầu. `train2` đang chạy, `train` (e10) đang chờ.
- 00:18 Nhóm trưởng giao toàn quyền quyết định kỹ thuật; nâng ngân sách GPU lên 8 giờ, thêm mục 6–8.
- 04:50 `train3` xong (khoảng 95 phút). Kết quả (nested, so với `phobert_la_e10` 0,898): ASL 0,899 (P = 0,53), LLRD 0,898 (P = 0,33), EMA 0,893 (P = 0,00), che pos_weight 0,7: 0,896 (P = 0,11) → **không giữ kỹ thuật nào**. `xlmr_large_la_e10` 0,906 (nested 0,906; hơn bản mean P = 0,72, chưa chắc). Ensemble `ens_03` = phobert_la + xlmr_large_mean + xlmr_large_la: nested **0,914**, hơn `ens_02` P = 1,00 (+0,001 đến +0,007). Tổ hợp có model không lưu weights (llrd) đạt 0,915 nhưng không tái lập được, và chênh nằm trong nhiễu chọn tập con → không dùng. Xóa weights phobert_mean và xlmr_base (chỉ phục vụ bản 01 đã bị thay). Đang tải weights xlmr_large_la (lần đầu lỗi, đang thử lại). Best epoch thường là 10 → đẩy `train4` (private, 404): GPU 0 `xlmr_large_la_e15`; GPU 1 `phobert_la_e15` rồi `phobert_la_e10_s7` (seed khác). GPU đã dùng khoảng 4,4 giờ; train4 dự kiến khoảng 2,3 giờ.
- 03:30 Tải xong weights; verify laptop GPU 0 ô lệch cho `phobert_la_e10` và `xlmr_large_mean_e10`. Tạo `ens_02` và `submissions/02_ens_phobertla_xlmrlarge/` (nested 0,910, hợp lệ, **chưa nộp**); đánh dấu 01 là đã bị thay. Ổ đĩa còn 7,4 GB: nếu cần chỗ cho weights mới, xóa weights của `xlmr_base_mean_e10` và `phobert_mean_e10` (chỉ dùng cho bản 01 chưa nộp).
- 03:05 `train2` xong (khoảng 95 phút, 2 GPU). Label attention giúp rõ (PhoBERT 0,887 → 0,901); XLM-R large 0,905. Ensemble 2 model này nested 0,910 (thêm model base không tăng). Đang tải weights (khoảng 14 GB) về nền để verify và tạo bản nộp 02. Để tránh vượt giới hạn 20 GB output của Kaggle, các thí nghiệm thăm dò tắt lưu weights (`save_weights: false`); cái nào thắng sẽ train lại kèm weights. Đẩy notebook mới `train3` (private, đã kiểm tra 404): GPU 0 `xlmr_large_la_e10`; GPU 1 lần lượt `phobert_la_asl`, `phobert_la_llrd`, `phobert_la_ema`, `phobert_la_chepw07`. GPU đã dùng khoảng 2,8 giờ.
- 02:40 Tác vụ chờ `train` (ViSoBERT 10 epoch) hết hạn 3 giờ mà notebook vẫn QUEUED. Không theo dõi nó nữa (đã bỏ ưu tiên). `train2` vẫn chạy.
- 02:23 `train2` vẫn chạy (khoảng 1 giờ, XLM-R large chậm). Phân rã lỗi của `ens_01` (nested): chê 1.092 lỗi = báo nhầm ở khía cạnh không nhắc 36%, sai cực khi có nhắc 21%, bỏ sót 43%; khen 1.015 lỗi, tỷ lệ tương tự. Lỗi nhầm khía cạnh tăng tỷ trọng so với ViSoBERT, nên label attention đáng kỳ vọng.
- 01:52 `train2` (label attention + XLM-R large) đang chạy, `train` vẫn kẹt. Tạo sẵn config một thay đổi trên PhoBERT: `phobert_asl_e10`, `phobert_chepw07_e10`, `phobert_llrd_e10`, `phobert_ema_e10`, `phobert_mean_e10_s7` (seed khác, cho ensemble).
- 01:20 `train2` xong (55 phút GPU). PhoBERT 0,887, XLM-R base 0,881 (P(PhoBERT hơn) = 0,98). Cùng pipeline mà ViSoBERT chỉ 0,77, nên khoảng tăng đến từ backbone, không phải rò rỉ. Verify laptop GPU: 0 ô lệch cả hai. Tạo `ens_01` và `submissions/01_ens_phobert_xlmr/` (nested 0,894, `--kiem-tra` hợp lệ, **chưa nộp**). Tỷ lệ review dự đoán có chê trên test 0,449 so với train 0,55. Xóa weights ViSoBERT (1,9 GB) để có chỗ cho XLM-R large. Sửa `run_train.py` dùng cả 2 GPU T4. Đẩy `phobert_la_e10` + `xlmr_large_mean_e10` lên `train2`. GPU đã dùng khoảng 1,1 giờ.
- 00:45 Trong lúc chờ: thêm vào code các tùy chọn `loss: asl`, `che_pos_weight_scale`, `llrd`, `ema` (mặc định tắt) và cache token hóa; chạy thử trên mẫu nhỏ cùng head label_attention: thông. Đã cập nhật dataset code. `train2` vẫn chạy, `train` vẫn chờ.
- 07:44 **Nộp lần 1** bản `02_ens_phobertla_xlmrlarge`: **public 0,9102** (nested CV 0,910). CV khớp điểm thật; không cần hiệu chỉnh tỷ lệ chê. Hạn nộp theo bộ đếm: khoảng 23:59 ngày 29/11.
- 08:05 Phân tích lỗi xong (`docs/phan_tich_loi.md`): 38% lỗi là ca cả 3 model cùng tự tin sai, nhiều ca do nhãn không nhất quán. Đẩy `train5` (private, 404): GPU 0 `phobert_large_la_e10` (backbone mới, lưu weights); GPU 1 `xlmr_large_la_e15_s7` (seed khác, không lưu weights, để đo giá trị trộn seed). Đang tải weights `xlmr_large_la_e15` từ `train4` về `/mnt/dual`. GPU tuần này khoảng 6,2 giờ + train5.
- 09:20 `train5` xong. PhoBERT-large + label attention: CV 0,885 (nested 0,884), **kém PhoBERT-base 0,898** (P = 0,00); không tải weights. `xlmr_large_la_e15_s7` lỗi do `check_runs_dir` dùng chung tên file thử khi 2 tiến trình chạy song song; đã sửa (tên file theo pid, đã thử 4 tiến trình song song). Weights `xlmr_large_la_e15` đã tải đủ về `/mnt/dual`. Ensemble tốt nhất các tổ hợp 0,9133–0,9157, ens_03 0,9138: **CV đã chững quanh 0,915**, chênh giữa các tổ hợp nằm trong nhiễu → không tạo bản nộp mới. GPU tuần này khoảng 7,4 giờ.
- 09:30 Thêm dạng câu hỏi theo khía cạnh (`query: true`, câu hỏi lấy từ phạm vi khía cạnh trong đề). Chạy thử 300 review: 0,667 sau 2 epoch (dạng thường 0,000). Đẩy `train6` (private): GPU 0 `phobert_aq_e5`; GPU 1 `xlmr_large_la_e15_s7` (chạy lại, có lưu weights). Stacking LR trên OOF (nested): 0,9078–0,9135, không hơn trung bình đều 5 model (0,9138) → không dùng.
- 11:45 `train6` xong. `phobert_aq_e5` (dạng câu hỏi): CV 0,894 (nested 0,893), kém PhoBERT LA (P = 0,015) nhưng khác loại (tương quan 0,92–0,94); best epoch 5/5 → chưa học đủ. `xlmr_large_la_e15_s7`: 0,908. **ens_04** = trung bình đều 6 model (phobert_la, xlmr_large_mean, xlmr_large_la e10/e15/e15_s7, phobert_aq): nested **0,9173**, hơn ens_02 (đã nộp) +0,0075 [CI +0,004; +0,011], P = 1,00; hơn ens_03 P = 0,999. Chưa tới ngưỡng nộp lại 0,01. Đang tải weights train6. Đẩy `train7`: `phobert_aq_e8`, `xlmr_large_mean_e15`.
- 13:55 Verify xong 3 model còn lại của ens_04 (0 ô lệch); tạo `submissions/04_ens6/` (hợp lệ). `train7` xong: `phobert_aq_e8` 0,895 (hơn e5 P = 0,78), `xlmr_large_mean_e15` 0,907 (hơn e10 P = 0,74). Thêm vào ensemble không tăng: ens_05 (8 model) 0,9168 so với ens_04 0,9173 → **ensemble bão hòa quanh 0,917**. Không tải weights train7.
- 13:58 **Nộp lần 2** bản `04_ens6` (ens_04): **public 0,9199** (nested CV 0,9173). Tăng +0,0097 so với lần 1, khớp mức tăng CV; trở thành bản đại diện.
- 15:10 Dữ liệu thêm: 1.636 câu viết lại (8 agent Sonnet) → kiểm tra 2 lớp → giữ **1.593** (loại 6 lỗi hình thức gồm train_4666 còn sót tên, 37 câu đảo chiều nhãn). Nhóm trưởng duyệt 30 câu mẫu: ok. Nhận xét: viết lại khá dè dặt (ít đổi cấu trúc). Đưa `du_lieu_them.csv` lên dataset data private; đẩy `train8`: GPU 0 `phobert_la_e10_aug` rồi `phobert_aq_e5_aug`; GPU 1 `xlmr_large_la_e15_aug`.
- 18:55 `train8` xong (dữ liệu thêm 1.593 câu viết lại). So với bản không có (nested): phobert_la 0,9003 vs 0,8983 (P = 0,85); phobert_aq 0,8976 vs 0,8933 (P = 0,99); xlmr_large_la_e15 0,9116 vs 0,9100 (P = 0,78; CV 0,912, model đơn tốt nhất). Cả 3 cùng tăng nhẹ. Ensemble: ens_06 (thay 3 model bằng bản _aug) nested 0,9187 vs ens_04 0,9173 (P = 0,86, chưa chắc); ens_07 (gộp 9 model) 0,9173. Chưa đủ để nộp lại. GPU tuần này khoảng 14 giờ.
- 19:11 Viết lại lần 2 ("mạnh tay", prompt_v2): 1.636 câu → lớp 1 loại 32 (gồm 9 dòng nhận dạng), lớp 2 loại 129 câu đảo chiều (nhiều nhất tien_nghi_khen 41) → giữ **1.475** (`du_lieu_them_v2.csv`). Gộp lần 1 (1.587) + lần 2 = 3.062 câu (`du_lieu_them_v12.csv`). Danh sách dòng còn sót nhận dạng (11): train_2572, 4125, 4666, 1128, 2191, 0459 (tên người); 1701, 1727, 1842, 1933, 1952 (tên cơ sở lưu trú) — cần báo thầy. Đẩy `train9`: GPU 0 `mdeberta_la_e10_aug`; GPU 1 `phobert_la_e10_aug12`.
- 20:30 `train9`: phobert_la_e10_aug12 (cả hai lần viết lại) nested 0,9033, hơn bản không dữ liệu thêm +0,005 (P = 0,995), hơn bản lần 1 (P = 0,95). mdeberta_la_e10_aug: 0,889, tương quan 0,93–0,94 với các model khác. Ensemble mọi kết hợp 0,917–0,919 → **bão hòa quanh 0,918**. Chọn ens_06 làm cấu hình cuối; thêm chế độ train toàn bộ dữ liệu (`full: true`, số epoch = trung vị epoch tốt nhất của 5 fold) và `blend_with_full` (trộn test 50/50 bản 5 fold và bản toàn bộ, ngưỡng từ OOF 5 fold). Đẩy `train10`: bản toàn bộ dữ liệu cho cả 6 model của ens_06.
- 00:30 (11/11) `train10` xong: 6 model bản toàn bộ dữ liệu hội tụ bình thường; dự đoán test tương quan 0,97–0,99 với bản 5 fold, tỷ lệ dương gần như bằng nhau. Tạo `ens_09` (ens_06, test trộn 50/50 bản 5 fold và bản toàn bộ) và `submissions/05_ens6_full/` (hợp lệ; khác bản 04 ở 64 ô). Tải weights, sửa lỗi cú pháp `src/predict.py`, cho `verify.py` dùng ngưỡng của bản 5 fold khi verify run `_full`. Verify 9 run mới: 0 ô lệch; dựng lại toàn bản nộp từ suy luận laptop: 0 ô lệch. Chờ nhóm trưởng quyết định nộp lần 3.
- (11/11) **Nộp lần 3** bản `05_ens6_full` (ens_09): **public 0,9210** (bản 04: 0,9199; +0,0011, khớp mức tăng CV +0,0014). Trở thành bản đại diện. Thay đổi theo khía cạnh nằm trong nhiễu của 220 mẫu.

## Đợt 1 đẩy kết quả (11/11, plan mục 0 trong PLAN.md)

- Code mới trong `src/train.py`: `fgm` (nhiễu đối kháng trên embedding), `distill` (đích = (1-α)·nhãn + α·xác suất thầy), `teacher_pairs` (10 model thầy theo cặp fold, số epoch cố định, sinh `soft.npy` không rò rỉ: kiểm tra mỗi fold k trống đúng các dòng của k), `fixed_epochs`. Chạy thử 300 review: thông.
- Tài khoản 2 `kgvanan`: đã tạo dataset data + code (private, 404 khi không đăng nhập). Notebook `train12` trên acc 2 lỗi: **không có Internet** (tài khoản mới chưa xác minh số điện thoại) → không cài được thư viện. Cần nhóm trưởng xác minh SĐT cho `kgvanan`.
- Đẩy trên acc 1, chạy song song 2 notebook:
  - `train11`: GPU 0 `e5_large_la_e15_aug` (lưu weights); GPU 1 `xlmr_large_la_e15_aug12` (không lưu weights).
  - `train12`: GPU 0 `phobert_teacher_pairs` → `phobert_la_e10_aug12_kd05` → `kd03`; GPU 1 `phobert_la_e10_aug12_fgm`.
  - Mốc so sánh: PhoBERT → `phobert_la_e10_aug12` (nested 0,9033); XLM-R → `xlmr_large_la_e15_aug` (0,9116); ensemble → ens_06/ens_09 (0,9187).
- acc 2 chưa xác minh SĐT nên chưa có Internet. `bge_m3_la_e15_aug` chuyển sang acc 1 (`train13`), tự đẩy khi `train12` xong (script nền, log `/mnt/dual/vi-hotel-absa/push13.log`). Bỏ `xlmr_large_mean_e15_aug12` để không vượt quota acc 1 (còn khoảng 9 giờ trước đợt này).

### Kết quả train12 (xong ~02:55 11/11, acc1)
| Run | Nested CV | so với phobert_la_e10_aug12 (0,9033) | P(hơn) |
|---|---|---|---|
| phobert_la_e10_aug12_fgm (FGM eps 1,0) | 0,9052 | +0,0019 | 0,85 (ngưỡng 0,5: 0,935) |
| phobert_la_e10_aug12_kd03 (soft label α 0,3) | 0,9027 | −0,0006 | 0,37 |
| phobert_la_e10_aug12_kd05 (soft label α 0,5) | 0,9013 | −0,0020 | 0,14 |

Ensemble (nested, so với ens_06 0,9187): +fgm 0,9190 (P 0,63) · fgm thay phobert_la_e10_aug 0,9177 · +kd03 0,9177 · +fgm+kd03 0,9179.
Kết luận: **distillation loại**. FGM có ích nhẹ cho model đơn nhưng không đủ để giữ theo quy tắc P ≥ 0,9, và ensemble không tăng. train13 (bge-m3) đã tự đẩy lúc 02:57; train11 (e5-large, xlmr aug12) còn chạy.

### Kết quả train11 (xong 04:08 11/11, acc1)
- xlmr_large_la_e15_aug12: nested 0,9113 (bản aug 0,9116, P 0,45): dữ liệu viết lại v12 không hơn v1 với XLM-R.
- e5_large_la_e15_aug: nested 0,9042, kém XLM-R aug 0,0074 (P 0,001); thêm vào ensemble làm giảm (0,9162).
- Ensemble nested so với ens_06 0,9187: **+xlmr_aug12 0,9202 (P 0,94)** · +e5+xaug12 0,9203 · +e5+xaug12+fgm 0,9199.
  Cái lợi đến từ việc có thêm một bản XLM-R large (thêm đa dạng seed/dữ liệu), không phải từ v12. xlmr_large_la_e15_aug12 chạy với save_weights: false nên muốn dùng phải train lại có lưu weights (5 fold + full).

### Kết quả train13 (xong 05:51 11/11, acc1)
- bge_m3_la_e15_aug: nested 0,9009, kém XLM-R aug 0,011 (P 0,000).
- Ensemble nested (so với ens_06 0,9187): +bge 0,9188 · +xaug12 0,9202 · **+bge+xaug12 0,9212 (P 0,99)** · +bge+xaug12+fgm 0,9195.
  Lưu ý: đã thử nhiều tập con nên con số tốt nhất hơi lạc quan. Vẫn dưới mốc nộp 0,9225. Cả bge và xaug12 đều chưa có weights.

### Tổng kết đợt 1
Distillation, e5, FGM: loại hoặc không giúp ensemble. Hướng còn hiệu quả: **thêm bản XLM-R large đa dạng** (seed/dữ liệu khác) và bge-m3 làm thành viên đa dạng.
Đợt 2 đề xuất (cần quota mới hoặc acc2 xác minh SĐT): train lại có lưu weights xlmr_large_la_e15_aug12 (+ full) và bge_m3_la_e15_aug (+ full), thêm 1–2 seed XLM-R large aug. Mục tiêu ens ≥ 0,9225 thì mới nộp lần 4.

### Dữ liệu tổng hợp + đợt 2 (sáng 11/11)
- Sinh 517 review tổng hợp bằng 4 agent Claude Sonnet, chỉ từ mô tả nhãn + quy ước (prompt: `docs/prompt_tong_hop.md`), không agent nào đọc dữ liệu thật. Trọng tâm: A vi_tri_che, B gia_tri_che, C tien_nghi, D quy ước ngầm.
- `scripts/build_synth.py`: không lỗi hình thức/trùng; độ giống lớn nhất với train trung vị 0,29, p95 0,43 (không chép review thật); model nhóm đồng ý 93–100% theo nhãn; loại 61 câu bị phản đối mạnh → **456 dòng** `data/du_lieu_them_tonghop.csv` (source_id "tong_hop", fold -1: luôn ở phần train).
- `src/train.py`: `extra` nhận danh sách file; khóa cache token thêm tên file.
- Laptop dừng theo yêu cầu user, chuyển hết sang Kaggle (quota acc1 còn 5h13 lúc 07:51).
- train14 (acc1, đẩy ~07:58): GPU0 xlmr_large_la_e15_aug12 có lưu weights; GPU1 xlmr_large_la_e15_aug12_full (9 epoch) → bge_m3_la_e15_aug_full (12 epoch). Để dùng ens +bge+xaug12 (nested 0,9212).
- train15 (acc1, đẩy ~08:15): GPU0 phobert_la_e10_aug12_synth; GPU1 phobert_la_e10_aug12_synth_s7 → phobert_la_e10_aug12_s7. So synth với không synth trên 2 seed.
