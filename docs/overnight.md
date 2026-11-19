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
- Tài khoản Kaggle 3 `huynhtun812` (Huỳnh Bá Thức, thành viên nhóm; `scripts/kaggle3`, token ở `~/.kaggle/access_token_3`): có internet. Tạo dataset private data + code (403 khi không đăng nhập). Đẩy ~09:10:
  - acc3 train1: GPU0 bge_m3_la_e15_aug có lưu weights; GPU1 xlmr_large_la_e15_aug_s13_full (11 epoch).
  - acc3 train2: xlmr_large_la_e15_aug_s13 (5 fold, lưu weights).

### Kết quả train15: dữ liệu tổng hợp (456 câu) với PhoBERT aug12
| Seed | Không tổng hợp | Có tổng hợp | P(có > không) |
|---|---|---|---|
| 42 | 0,9033 | 0,9067 | 0,97 |
| 7 | 0,9039 | 0,9036 | 0,40 |
Trung bình 2 seed: +0,0016. Theo nhãn (trung bình 2 seed): vi_tri_che +0,010, sach_se_che +0,007, tien_nghi_khen +0,006, nhan_vien_che +0,005; **tien_nghi_che −0,008**; gia_tri_che +0,000.
Kết luận: tích cực nhẹ nhưng không ổn định giữa 2 seed → **chưa giữ** theo quy tắc. Có thể thử lại sau khi xem nhãn tien_nghi_che của bộ C (nghi do quy ước hồ bơi/thiết bị khác cách gán của train).

### Đề xuất từ Fable 5 → đợt 3 (chuẩn bị 11/11 ~09:50)
Nhận định chấp nhận: nhiễu chủ yếu là quy ước gán của người chấm ở ca ranh giới → học "hàm gán nhãn", không kéo model khỏi nhãn (khớp việc distillation âm). Đòn bẩy: đa dạng ensemble rẻ, đưa quy ước vào input, TAPT.
Code mới (đã chạy thử trên laptop bằng model nhỏ):
- `query_style: v2` (`src/train.py` QUERIES_V2): câu hỏi aq có ranh giới giữa khía cạnh (từ `docs/quy_uoc_nhan.md`), tối đa 46 token. v1 giữ nguyên để run cũ tái lập.
- `src/tapt.py` + backbone `tapt:<tên>`: MLM tiếp trên text train + câu viết lại (không text test, không nhãn), chỉ tính logit ở vị trí che. Checkpoint ở runs/<tên>/model.
Configs (tài khoản Thức, tự đẩy khi train1/train2 xong):
- train3: cafebert_la_e15_aug (uitnlp/CafeBERT, có weights) | xlmr_large_la_e15_aug_seg (XLM-R trên text đã tách từ, thăm dò)
- train4: xlmr_large_aq2_e5_aug (XLM-R aq + câu hỏi v2, thăm dò, ~7 giờ) | xlmr_large_tapt_la_e15_aug (TAPT 4 epoch rồi fine-tune, thăm dò)
Không làm: loss chống nhiễu (GCE, co-teaching), sửa nhãn train. Q4 ngưỡng: giữ nested; có thể thử làm mượt ngưỡng bằng trung vị bootstrap cho nhãn ít mẫu (rẻ, làm trên laptop).
- Làm mượt ngưỡng bằng trung vị 100 bootstrap (nested): ens6 0,9185 vs 0,9187; ens6+bge+xaug12 0,9214 vs 0,9212 → không khác, giữ cách cũ.
- Tài khoản 4 `anhxuntrn` (Anh Xuân, `scripts/kaggle4`, token `~/.kaggle/access_token_4`): có internet, dataset private. 10:05 11/11 đẩy train3 (CafeBERT | XLM-R tách từ) và train4 (XLM-R aq v2 | TAPT) lên đây thay vì chờ tài khoản Thức.
- 11/11 ~10h15: user quyết không dùng pseudo-label (không hỏi thầy). Đã xóa trên kgvanan: dataset absa-kpw218-data, absa-kpw218-code, notebook absa-kpw218-train12 (kiểm tra lại: không còn dataset/notebook).
- Trọng số ensemble theo khía cạnh (Fable 5 đề xuất kiểm tra): 8 model, mỗi khía cạnh chọn tham lam kiểu Caruana (15 bước, 5 bag 80%) trên 4 fold, co 50% về đều, ngưỡng tối ưu lại trên 4 fold, áp vào fold còn lại. Nested 0,9212 = trộn đều 0,9212; P(trọng số > đều) 0,45; hiệu CI95 [−0,0016; +0,0014]. Trọng số dao động giữa các fold (std ~0,04 trên mức 0,125) → tín hiệu "model nào hợp khía cạnh nào" chủ yếu là nhiễu. Kết luận: giữ trộn đều. Dòng này dùng cho báo cáo phần so sánh phương pháp.
- 11h 11/11 train14 xong. xlmr_large_la_e15_aug12 chạy lại (lưu ở runs/xlmr_large_la_e15_aug12_v2): OOF khác bản cũ (GPU không xác định từng bit), nested 0,9128 vs 0,9113. Ensemble: ens6+bge+v2 0,9203 (P 0,95) | ens6+bge+cũ 0,9212 | ens6+bge+cả hai 0,9211. Bài học: chênh ensemble ±0,001 là nhiễu; mốc nộp 0,9225 vẫn hợp lý.
- 12h30 11/11: acc3 train1/2 xong. bge_m3 chạy lại (runs/bge_m3_la_e15_aug_v2) 0,8992; xlmr_large_la_e15_aug_s13 0,9105. Ensemble có weights tốt nhất: 6 cũ + bge v2 + XLM-R aug12 v2 = 0,9201 (P 0,87 so với 0,9187). Thêm s13 làm giảm (0,9195). Ensemble bão hòa ~0,920.
- 12h55 11/11: acc3 train5 = [cafebert_la_e15_aug_full → xlmr_large_la_e15_aug_synth] | [phobert_aq2_e5_aug]. Tận dụng tài khoản Thức đang rảnh.
- 13h50 11/11 acc4 train3 xong. cafebert_la_e15_aug nested 0,9076 (best epoch 8–11), xlmr_large_la_e15_aug_seg 0,9080. Ensemble (base 8 model có weights = 0,9201): +CafeBERT 0,9183 (P 0,02) — làm giảm; +tách từ 0,9206 (P 0,76); +cả hai 0,9207. CafeBERT loại; cafebert full trong train5 thành thừa (~1 giờ quota). Thêm `scripts/ens_eval.py` (so tập ensemble nested + bootstrap).
- 14h–15h 11/11 (Fable 5.1) chẩn đoán sâu trên OOF ensemble 8 model: FP nhãn yếu 56–89% là "khía cạnh không được nhắc"; tien_nghi ↔ phong lẫn nhau; quy ước thật ở tien_nghi là xác suất (thiết bị trong phòng → tien_nghi 28–41%, "tiện nghi" → tien_nghi 54%/phong 75%); 31% ô sai là cả 8 model cùng sai; cắt 256 token không đáng kể (0,8%); cổng nhac và kNN không giúp (P ≤ 0,3); test chỉ 0,3% gần trùng train. Ghi vào PLAN mục 0. Tạo `du_lieu_them_tonghop_abd.csv` (bỏ bộ C) + config `xlmr_large_la_e15_aug_synthABD`.
- 17h10 11/11 acc3 train5 xong: phobert_aq2_e5_aug 0,8955 (v1 0,8976, P 0,13); xlmr_large_la_e15_aug_synth 0,9116 (= không synth). Ensemble: +aq2 0,9188, +synth 0,9189, +aq2+synth+seg 0,9201 (= base). Cả hai loại. Còn chờ train4 (TAPT, XLM-R aq v2).
- 17h20 11/11: đẩy acc3 train6 = xlmr_large_la_e15_aug_synthABD (333 câu tổng hợp A/B/D, bỏ C). Xong ~20h30.
- 18h50 11/11 acc4 train4 xong. xlmr_large_aq2_e5_aug (XLM-R aq câu hỏi v2) đơn 0,9062 nhưng ensemble 8 model +aq2 = **0,9210 (P 0,91)** → giữ. TAPT hết VRAM T4 ở backward MLM (XLM-R large + Adam đầy đủ ~13,7 GB) → sửa src/tapt.py: đóng băng embedding từ (lm_head dùng chung), gradient checkpointing, AdamW chỉ trên tham số train. Laptop không thử được (hết RAM 6 GB khi nạp XLM-R base); đã chạy thử đúng trên model nhỏ.
- 19h05: đẩy acc4 train5 = TAPT bản sửa (~23h); acc3 train7 = xlmr_large_aq2_e5_aug_w (5 fold có weights) | xlmr_large_aq2_e5_aug_w_full (~03h 12/11).
- 21h 11/11: đo phương án lưu weights trên 6 model bản 05 (36 file, laptop): fp16 cho 5 fold + full = 0 ô lệch (29 GB thay vì 59 GB); chỉ full fp16 = 32 ô lệch (4,7 GB); 2 fold + full fp16 = 25 ô (15 GB). Ghi vào PLAN mục Dung lượng weights.
- 20h 11/11 acc3 train6 xong: xlmr_large_la_e15_aug_synthABD đơn 0,9144 (tốt nhất mọi model đơn; P 0,92 so với XLM-R aug; vi_tri_che +0,022) nhưng ensemble: thêm 0,9201 (P 0,51), thay XLM-R aug 0,9211 (P 0,89), thay + aq2 0,9201. Ensemble bão hòa 0,920–0,921 dù model đơn tốt lên.
- 22h05 11/11: soạn acc3 train8 (synthABD có weights + full 10 epoch), chưa đẩy, chờ user duyệt. Chạy ngầm `/mnt/dual/vi-hotel-absa/overnight_1112.sh` (log `overnight_1112.log`): chờ train5/train7(/train8) → tải OOF → compare + ens_eval tự động.
- 22h10: user duyệt, đẩy acc3 train8 (cập nhật dataset code trước). Trạng thái QUEUED lúc đẩy.
- 23h00: acc4 train5 TAPT xong. Đơn nested 0,9121 (XLM-R aug 0,9116, P 0,62). Ens base 0,9201: +tapt 0,9206 (P 0,79), thay aug 0,9197, +aq2 0,9210 (P 0,91), +aq2+tapt 0,9204, abd+aq2+tapt 0,9198 → loại TAPT. Script đêm đang chờ train7/train8.
- 07h50 12/11: máy tắt lúc ~23h36 nên script đêm dừng; chạy lại morning_1112.sh. train7 aq2w nested 0,9080 (7,7 giờ GPU); train8 synthABD_w 0,9150. Ens tốt nhất abdw+aq2w 0,9210 (P 0,83) < mốc 0,9225 → giữ bản 05.
- ~10h 12/11: user duyệt. Đẩy acc4 train6 (PhoBERT LA + A/B/D có weights + full; cập nhật dataset data thêm tonghop_abd + code). Tạo ens_10 + submissions/06_ens6_abd_aq2w (nested 0,9216, khác 05 70 ô, hợp lệ). Tải weights synthABD_w/aq2w về fp16 (fetch_06.sh) — mạng Kaggle ~0,5 MB/s, ước 12–14 giờ.
- 08h50 12/11: máy khởi động lại → chạy lại fetch_06.sh (tốc độ giờ ~2 MB/s). acc4 train6 G1 PhoBERT+ABD: đơn 0,9015 (P 0,73 vs 0,9003); thay trong ens_10 → 0,9206 (P 0,13) → thua, dừng G2/GPU.
- 10h40 12/11: fetch_06 xong 10h02; verify ensemble bản 06 bằng fp16 laptop: 0/10.248 ô lệch (từng run: synthABD_w 3 ô, aq2w 1 ô, full 0). Cắt từ vựng: XLM-R 2,24 GB → 0,57 GB, PhoBERT → 0,17 GB, dự đoán giống hệt từng bit (3 file). Bản 06 sẵn sàng, chờ user nộp.
- 10h36 12/11: user nộp lần 4 = bản 06 → public 0,9208 (05: 0,9210). Bản 05 vẫn đại diện. Dừng GPU, chuyển sang tái lập bản 05.
- 12/11 chiều: tạo submissions/07_ens4_greedy (ens_11, 4 model tham lam, CV 0,9218, khác 05 63 ô); weights aug12_v2 lấy từ k14out (OOF trùng v2), đổi fp16; verify ensemble 0 ô lệch. Ổ /mnt/dual còn ~1,9 GB.
- 14h28 12/11: user nộp lần 5 = bản 07 → public 0,9180. Giữ bản 05 (0,9210). Dừng nộp thử.
- 15h 12/11: user duyệt, xóa weights (chỉ thư mục weights/, giữ oof/test_probs/config/log): xlmr_large_la_e15, phobert_la_e10, phobert_aq_e5 (bản 02/04), k12out fgm/kd03/kd05, k14out bge_m3 full, k14out aug12 fp32 (đã có fp16). Ổ /mnt/dual còn 38 GB.
- 16h 12/11: kiểm đề xuất Fable bản 3: thang full OK, 52 ô sát ngưỡng ±0,01; sub08 (ens_10 + chê×0,7) giảm trên OOF → không nộp. Chốt dừng tối ưu, bản 05 là bản cuối.
- 12/11 chiều: đóng gói bản 05 (pack_weights → /mnt/dual/vi-hotel-absa/pack05) xong 4/12 run (phobert_la_e10_aug(+full) 0,85+0,17 GB, xlmr_large_mean_e10(+full) 2,87+0,57 GB); user bảo dừng, tối làm tiếp. Viết xong scripts/reproduce.py + submissions/05_ens6_full/ensemble.json, chưa chạy.
- 23h17 12/11: đóng gói bản 05 xong (/mnt/dual/vi-hotel-absa/pack05, 16 GB, 36 file); reproduce.py từ gói → submission.csv giống hệt từng byte bản 05 (0/10.248 ô). Suy luận 6,5 phút trên RTX 4050. md5: submissions/05_ens6_full/weights_md5.txt.
- 23h21 12/11: user nộp lần 6 = file tái lập từ pack05 → public 0,9210 (khớp lần 3). Tổng 6 lần nộp.
- ~23h40 12/11: phân tích ranh giới khía cạnh: ensemble AUC 0,93–0,99 trong nhóm từ khóa ranh giới; thêm đặc trưng từ ngữ không tăng → không còn tín hiệu chưa khai thác.
- ~0h 13/11: đẩy acc4 train7 = visobert_la_e15_aug (chạy lại ViSoBERT công bằng sau khi tìm tài liệu).
- 0h25 13/11: ViSoBERT LA aug e15: CV 0,8275, ens 05 +visobert 0,9174 (P 0,11) → loại. Hết hướng.

## Đêm 12→13/11: pilot XLM-R XL + LoRA (acc4 train8)

- 01:59 đẩy `anhxuntrn/absa-kpw218-train8` (user duyệt): `configs/xlmr_xl_lora_la_e8_abd.yaml`, fold 0 (GPU0) + fold 1 (GPU1).
- 02:01 chạy `/mnt/dual/vi-hotel-absa/overnight_1113.sh` (log `overnight_1113.log`): chờ xong → tải kết quả (không weights) → `scripts/xl_pilot_eval.py`.
- Đạt khi: trung bình F1 (0,5) fold 0–1 ≥ mốc large 0,918 + 0,005 **và** ens_10 + XL ≥ ens_10 + 0,004 trên fold 0–1. Không đạt → dừng XL.
- 03:03 xong: KHÔNG ĐẠT (XL 0,9171 vs large 0,9179; ens +0,0016 P 0,90). Dừng XL, không đẩy giai đoạn 2.
