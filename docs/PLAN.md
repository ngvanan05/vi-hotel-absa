# Plan chiến thuật ABSA Hackathon

Nhóm KPW2.18, nhóm trưởng làm một mình. Cập nhật: 2026-11-11.
Hạn nộp: khoảng 23:59 ngày 29/11 (bộ đếm trên trang chấm lúc 07:44 ngày 10/11 còn 19 ngày 16:15).

## 0. Plan hiện hành: đẩy kết quả (11/11–20/11)

Mục này thay các mục 3, 3d và 4 khi có chỗ khác nhau.

### Hiện trạng

- Bản đại diện: `submissions/05_ens6_full/` (ens_09). **Public 0,9210**, nested CV 0,9187, tái lập 0 ô lệch.
- CV khớp public cả 3 lần nộp (lệch dưới 0,003), nên dự đoán private khoảng 0,915–0,92.
- Ensemble bão hòa quanh 0,918 khi thêm model hoặc seed cùng loại. Dữ liệu viết lại giúp model đơn (+0,005) nhưng ensemble chỉ +0,0014.
- Nút thắt: (1) nhiễu nhãn (38% lỗi là ca mọi model cùng tự tin sai; review gần trùng chỉ cùng nhãn 91–94%); (2) các model trong ensemble quá giống nhau.

### Mục tiêu và dự đoán thật

| Mức CV | Xác suất ước lượng |
|---|---|
| 0,921–0,927 (kỳ vọng) | khoảng 60% |
| ≥ 0,93 | khoảng 10–15% |
| ≥ 0,94 | dưới 5% |

Không hứa 0,94: mỗi hướng còn lại chỉ thêm +0,002–0,01 và các mức tăng chồng lấn nhau.

### Hạ tầng: 2 tài khoản chạy song song

- Mỗi tài khoản chạy 1 notebook với 2 GPU T4, mỗi GPU một hàng đợi config (`kaggle/run_train.py`). Hai tài khoản chạy cùng lúc = **4 GPU**, thời gian chờ mỗi đợt giảm khoảng một nửa.
- Quota tính riêng từng tài khoản (khoảng 30 giờ/tuần). Tài khoản 1 tuần này còn khoảng 9 giờ; tài khoản 2 còn trọn 30 giờ.
- Chia việc: tài khoản 1 chạy model XLM-R large (nặng); tài khoản 2 chạy PhoBERT (nhẹ, nhiều thí nghiệm nhỏ).
- Laptop: viết code đợt sau, kiểm tra tái lập, viết notebook và báo cáo trong lúc chờ GPU.

### Lộ trình

| Đợt | Thời gian | Tài khoản 1 (andrew1805) | Tài khoản 2 (kgvanan) | Laptop / Claude |
|---|---|---|---|---|
| 1 | 11–12/11 (khoảng 4 giờ) | GPU 0: `multilingual-e5-large` LA + aug; GPU 1: `bge-m3` LA + aug (backbone mới để ensemble đa dạng hơn) | GPU 0: PhoBERT LA + aug12 + **FGM**; GPU 1: **distillation** PhoBERT (nested: mỗi fold ngoài, model thầy học 4 fold trong để sinh nhãn mềm, rồi model trò học nhãn trộn) | Code FGM + distillation; viết 300–500 câu tổng hợp cho quy ước ngầm (chỉ từ mô tả quy ước, không dùng review thật); bắt đầu notebook nộp |
| 2 | 13–15/11 | Train lại các model XLM-R large của ens_06 với kỹ thuật thắng ở đợt 1 + aug12 | PhoBERT với kỹ thuật thắng; thử dữ liệu tổng hợp (có/không, ghép cặp) | Ensemble trên OOF, chọn cấu hình |
| 3 | 16–18/11 | Bản train toàn bộ dữ liệu cho các model trong ensemble cuối | (như tài khoản 1, chia đôi danh sách) | Tải weights, verify 0 ô lệch, tạo bản nộp |
| — | 20/11 | **Đóng băng**: không thử kỹ thuật mới | | |
| — | 20–28/11 | | | Báo cáo, `HUONG_DAN.md`, `cau_hinh_may.md`, zip |

### Quy tắc giữ/bỏ và nộp

- Quyết bằng đủ 5 fold + bootstrap ghép cặp, giữ khi P ≥ 0,9. Fold 0 chỉ để kiểm tra chạy được (sai số một fold khoảng ±0,01, lớn hơn mức tăng cần đo).
- **Nộp lần 4** chỉ khi nested CV ≥ 0,9225 (hơn ens_09 ít nhất +0,0035) và tái lập 0 ô lệch. Đã dùng 3 lượt; bằng điểm thì nhóm nộp ít hơn xếp trên.
- Distillation: CV đo bằng thầy PhoBERT nested (không rò rỉ). Bản cuối có thể dùng OOF của ensemble làm thầy; ghi rõ trong báo cáo.

### Tái lập

- Seed cố định, lưu weights `.safetensors`, `thresholds.json`, `du_lieu_them.csv`, file nhãn mềm (nếu dùng distillation).
- Kiểm tra: suy luận lại trên laptop bằng float32, so với Kaggle: phải 0 ô lệch (bản 05 đã đạt).
- Thời gian khi thầy chạy `TRAIN=False`: chỉ suy luận 732 review, khoảng 10–15 phút trên GPU (9 run mất khoảng 6 phút trên RTX 4050), 1–2 giờ nếu chỉ có CPU. Train lại từ đầu (`TRAIN=True`) khoảng 30–40 giờ GPU, không bit-exact trên phần cứng khác (CV lệch khoảng ±0,002); weights mới là bằng chứng tái lập.

### Đã loại

| Hướng | Lý do |
|---|---|
| Qwen/Llama + LoRA | Đề dòng 110 nêu tên Qwen, Llama và cấm đưa text test vào LLM: rủi ro 0 điểm cả nhóm |
| XLM-R XL (3,5 tỷ tham số) | Suy luận float32 cần khoảng 14 GB VRAM: laptop không verify được, máy thầy có thể không chạy nổi |
| Pseudo-label test, dữ liệu ngoài | Chưa được thầy cho phép |
| Viết lại toàn bộ 4.688 review | Ensemble gần như không tăng (+0,001–0,002), tốn nhiều token; để cuối nếu còn thời gian |
| ASL, LLRD, EMA, pos_weight chê, PhoBERT-large, mDeBERTa, stacking, thêm seed | Đã thử, không tăng |

## 1. Mục tiêu và nguyên tắc

| Ưu tiên | Mục tiêu | Vì sao |
|---|---|---|
| 1 | Private ≥ 0,80 | Dưới mức này phần Kết quả được 0/4 điểm |
| 2 | Vào top 20% các nhóm đạt mốc | Được đủ 4 điểm |
| 3 | Vượt 0,90 | Ước lượng chủ quan khoảng 5–10%, sẽ cập nhật theo số thật |
| Luôn giữ | 6 điểm báo cáo và tái lập | Không tái lập được thì phần Kết quả cũng thành 0 |

Nguyên tắc:

1. Mỗi lần chỉ đổi một thứ, so trên cùng `data/folds.csv`.
2. Chọn bằng CV, không chọn bằng 220 mẫu public.
3. Sau ngày 20/11 không thử kỹ thuật mới.
4. Mọi bản nộp phải tái lập được trước khi nộp.

## 2. Hiện trạng (10/11)

**Nộp lần 1 (07:44 10/11): public 0,9102**, bản `submissions/02_ens_phobertla_xlmrlarge/` (nested CV 0,910). CV khớp điểm thật, nên tiếp tục chọn model bằng CV; không cần hiệu chỉnh tỷ lệ lời chê (P chê 0,916, R chê 0,908 trên public). Đã vượt mốc 0,80; phần còn lại là thứ hạng.

| Model | CV (ngưỡng 0,5) | Nested | Weights trên máy |
|---|---|---|---|
| PhoBERT-v2 mean, 10 epoch | 0,887 | 0,888 | Đã xóa |
| XLM-R base mean | 0,881 | 0,883 | Đã xóa |
| **PhoBERT-v2 + label attention** | 0,901 | 0,898 | Có |
| XLM-R large mean | 0,905 | 0,904 | Có |
| XLM-R large + label attention | 0,906 | 0,906 | Có |
| XLM-R large + label attention, 15 epoch | **0,909** | 0,910 | Chỉ trên Kaggle (`train4`) |
| PhoBERT LA + ASL / LLRD / EMA / pos_weight chê 0,7 | 0,893–0,899 | 0,893–0,899 | Không giữ |
| PhoBERT LA 15 epoch / seed 7 | 0,900 / 0,900 | | Không hơn |
| **ens_02** = PhoBERT LA + XLM-R large mean | | 0,910 | **Đã nộp: public 0,9102** |
| ens_03 = ens_02 + XLM-R large LA | | 0,914 | Đang kiểm tra tái lập |

Nhận xét:
- Backbone là đòn bẩy lớn nhất (ViSoBERT 0,77 → PhoBERT 0,89); label attention +0,014; model large +0,02; ensemble +0,005–0,01.
- Các mẹo train (ASL, LLRD, EMA, pos_weight) không giúp gì.
- Lỗi còn lại của ensemble (nested): nhãn chê 36% báo nhầm ở khía cạnh không nhắc, 21% sai cực, 43% bỏ sót.
- Nhãn yếu nhất cả CV lẫn public: `vi_tri_che`, `tien_nghi_khen`, `tien_nghi_che`, `gia_tri_che` (khoảng 0,80–0,85).
- GPU Kaggle đã dùng khoảng 6,2 giờ (tuần này). Ổ đĩa laptop còn khoảng 5 GB: weights 3 model đang giữ khoảng 25 GB.

## 3. Giai đoạn 2 (10/11–20/11): đẩy từ 0,91 lên cao hơn

Chỉ nộp lại khi nested CV hơn bản đã nộp từ khoảng 0,01 trở lên và tái lập được.

| Ưu tiên | Việc | Kỳ vọng | Ghi chú |
|---|---|---|---|
| 1 | Phân tích lỗi trên OOF của ensemble, tập trung tiện nghi và vị trí chê | Hướng cho các bước sau | Claude đọc ví dụ sai trên OOF (đã được phép); dùng luôn cho báo cáo |
| 2 | Thêm backbone mạnh và khác: PhoBERT-large (nếu có trên HF), XLM-R large 15 epoch | +0,003–0,01 ensemble | Mỗi model large khoảng 11 GB weights: cần giải quyết dung lượng |
| 3 | Dạng câu hỏi theo khía cạnh trên PhoBERT | Có thể giảm lỗi nhầm khía cạnh | Tốn compute gấp khoảng 7 lần |
| 4 | LLM sinh câu cho tiện nghi và vị trí chê, prompt chỉ từ mô tả nhãn | Chưa chắc | Lưu `du_lieu_them.csv`, khai báo prompt |
| 5 | Trọng số ensemble theo nhãn hoặc stacking (nested CV) | +0,002–0,005 | Rẻ, chạy trên CPU |
| 6 | Bắt đầu đóng gói sớm: notebook, `HUONG_DAN.md`, `cau_hinh_may.md` | 6/10 điểm | Làm song song, không chờ tới 25/11 |

**Vấn đề dung lượng:** lưu weights ở fp16 làm lệch xác suất so với Kaggle, nên nếu dùng thì phải coi bản suy luận lại từ weights fp16 là chuẩn và chạy lại verify. Phương án khác: dọn cache Hugging Face, hoặc chỉ giữ weights của các model nằm trong bản nộp.

## 3d. Lộ trình làm giàu dữ liệu và chốt bản cuối (cập nhật 10/11 chiều)

**Hiện trạng:** nộp lần 2 (13:57 10/11) bản `submissions/04_ens6/` (ens_04, 6 model): **public 0,9199**, nested CV 0,9173; đây là bản đại diện. Ensemble đã bão hòa quanh 0,917 khi chỉ thêm model hoặc seed, nên hướng tiếp theo là làm giàu dữ liệu train.

### Giai đoạn 1: làm giàu dữ liệu (10–13/11)

| # | Việc | Ai | GPU | Trạng thái |
|---|---|---|---|---|
| 1.1 | Code đọc `du_lieu_them.csv`: câu thêm chỉ vào train của fold, mang fold của câu gốc | Claude | Không | **Xong** (kiểm tra 5 fold: 0 câu rò rỉ) |
| 1.2 | C: viết lại 1.636 review có nhãn yếu (8 agent Sonnet, prompt `data/aug/prompt.md`) | Claude | Không | **Xong 1.636/1.636**; đang kiểm tra 2 lớp |
| 1.3 | A: viết khoảng 300 review mới cho các quy ước ngầm (khách sạn nhỏ, ồn ngoài đường, chỗ đậu xe…) | Claude | Không | Chưa làm |
| 1.4 | Duyệt khoảng 30 câu mẫu (chất lượng, nhãn) | Nhóm trưởng | Không | Chờ 1.2 |
| 1.5 | Train PhoBERT label attention có và không có dữ liệu thêm, so sánh ghép cặp | Claude | Khoảng 1 giờ | Chờ 1.4 |

Kiểm tra 2 lớp (`scripts/build_extra.py`): (1) hình thức: đủ dòng, không trùng câu gốc, giữ `[TEN]`/`[SO]`…, độ dài 0,5–2 lần, giữ có dấu/không dấu; (2) ý nghĩa: PhoBERT LA và XLM-R large dự đoán câu gốc và câu viết lại, loại câu có nhãn khen/chê đảo chiều rõ. Nhãn câu viết lại chép từ câu gốc bằng code. Bỏ `train_2572`, `train_4125`, `train_4666` (còn sót thông tin nhận dạng; `train_4666` do agent phát hiện, cần báo thầy).

**Mốc:** nếu CV tăng thật (P ≥ 0,9), sang giai đoạn 2 với dữ liệu mới. Nếu không, bỏ dữ liệu thêm nhưng vẫn ghi vào báo cáo là đã thử.

### Giai đoạn 2: train lại ensemble (13–17/11)

| # | Việc | GPU |
|---|---|---|
| 2.1 | Nếu 1.5 tốt: mở rộng C ra toàn bộ 4.688 review | Không |
| 2.2 | Train lại 6 model của ens_04 trên dữ liệu tốt nhất | Khoảng 8–10 giờ |
| 2.3 | Thêm model khác loại: mDeBERTa-v3 hoặc ViDeBERTa | Khoảng 2–3 giờ |
| 2.4 | B: biến đổi bằng code (ghép review, bỏ dấu, teencode) nếu còn thời gian | Khoảng 2 giờ |
| 2.5 | Ensemble mới, kiểm tra tái lập; nộp lần 3 nếu hơn ens_04 rõ | Không |

Khối lượng GPU lớn: dùng thêm tài khoản Kaggle của thành viên khác (không tạo tài khoản mới cho cùng một người).

### Giai đoạn 3: tinh chỉnh cuối (17–20/11)

| # | Việc | GPU |
|---|---|---|
| 3.1 | Train các model được chọn trên toàn bộ train, trộn với bản 5 fold; kiểm qua public | Khoảng 4–6 giờ |
| 3.2 | **Đóng băng ngày 20/11:** chọn bản cuối theo CV; bản có public cao nhất phải tái lập được | Không |

### Giai đoạn 4: báo cáo và nộp thầy (20–28/11)

- Notebook và tài liệu: `submission.ipynb` (`TRAIN=False`), bảng so sánh mô hình, chỉ số tin cậy (thêm phép đo nhãn của các cặp review gần trùng), chi phí, phân tích lỗi, `HUONG_DAN.md`, `cau_hinh_may.md`.
- Dữ liệu thêm: nộp `du_lieu_them.csv` kèm công cụ và prompt, cùng báo cáo hiệu quả của nó.
- Kiểm tra cuối: chạy lại trên thư mục sạch, đối chiếu với `submission.csv`.
- Weights: đưa lên Drive cá nhân, chia sẻ link cho thầy.
- Đóng gói: nộp `KPW2.18.zip` sau khi trang chấm đóng.

### Dọn dẹp cuối cùng

Xóa các dataset trên Kaggle (theo cam kết) và đổi Kaggle token.

### Giới hạn vẫn giữ

- Không đưa text test vào LLM.
- Không pseudo-label nếu thầy chưa cho phép.
- Không sửa nhãn train hàng loạt.
- Chỉ nộp bản đã kiểm tra tái lập.

## 3b. Hiện trạng cũ (9/11, giữ để tham khảo)

| Mô hình | CV | CI95 | F1 khen | F1 chê | Thời gian |
|---|---|---|---|---|---|
| TF-IDF + SVM | 0,757 | 0,749–0,764 | 0,827 | 0,686 | 19 giây, CPU |
| TF-IDF + LR | 0,754 | 0,747–0,761 | 0,826 | 0,682 | 43 giây, CPU |
| ViSoBERT mean, 5 epoch | 0,766 | 0,759–0,774 | 0,852 | 0,680 | 10 phút, Kaggle T4 |

- ViSoBERT hơn SVM: P(hơn) = 0,995, hiệu CI95 [+0,002; +0,018]. Ngưỡng nested chỉ nâng lên 0,768. CV mô phỏng tỷ lệ chê bằng 70%/50% train: 0,764 / 0,757.
- Cả 5 fold đều tốt nhất ở epoch cuối (F1 vẫn đang tăng): cần thử nhiều epoch hơn.
- **Trộn thô ViSoBERT + SVM: nested CV 0,792** (+0,025 so với từng model). Đa dạng model là đòn bẩy lớn nhất hiện có, nên ensemble được đưa lên từ bước 2.
- Lỗi nhãn chê của ViSoBERT: bỏ sót chê 43%, sai cực khi khía cạnh có nhắc 30%, báo chê ở khía cạnh không nhắc 28%.
- Để đạt 0,90 cần thêm khoảng 1,9 điểm F1 cộng dồn; nút thắt là 7 nhãn chê (trung bình 0,68, cần khoảng 0,89).
- Tái lập: suy luận bằng AMP làm đổi nhãn (fp16 Kaggle so với bf16 laptop: 5 ô). Đã chuyển suy luận test sang float32: GPU và CPU trên laptop lệch 0 ô. Cần xác nhận lại giữa Kaggle và laptop ở lần chạy sau. Bản nộp phải dùng `test_probs` float32.

- Nhãn yếu (SVM): `gia_tri_che` 0,58, `vi_tri_che` 0,59, `tien_nghi_khen` 0,61, `tien_nghi_che` 0,64.
- Tốc độ đo trên Kaggle T4: 24 giây/epoch, 10 phút cho 5 fold × 5 epoch, VRAM đỉnh 2,9 GB. Suy luận lại trên laptop bằng float32: 31 giây GPU, 181 giây CPU.
- Dung lượng: 390 MB/fold với ViSoBERT, nên 15 model khoảng 6 GB.

## 3c. Hạ tầng

- **Train:** toàn bộ trên Kaggle, notebook `andrew1805/absa-kpw218-train`, dataset `absa-kpw218-data` và `absa-kpw218-code`, đều private.
- **Thao tác:** dùng Kaggle CLI (`.venv/bin/kaggle`). Claude không mở trang Kaggle bằng trình duyệt, vì trang dataset hiện bản xem trước dữ liệu test.
- **Tài khoản Kaggle thứ 2 (thêm 2026-11-11):** `kgvanan`, nhóm trưởng xác nhận hợp lệ. Token nằm ở `~/.kaggle/access_token_2` (chmod 600, ngoài repo, không ghi vào file nào khác); gọi bằng `scripts/kaggle2 <lệnh kaggle>`. Tài khoản 1 (`andrew1805`) vẫn dùng `.venv/bin/kaggle`. Dùng khi quota `andrew1805` gần hết, hoặc để chạy song song 2 notebook (mỗi tài khoản có quota và số phiên GPU riêng). Muốn chạy trên acc 2 thì phải tạo lại dataset `absa-kpw218-data` và `absa-kpw218-code` (private) ở `kgvanan` bằng `scripts/kaggle_prepare.sh kgvanan`; cùng quy tắc dữ liệu như acc 1 (private, không chia sẻ, xóa khi xong). Token này từng lộ trong chat: thu hồi và đổi token khi xong.
- **Laptop:** viết code, kiểm tra suy luận lại, tạo `submission.csv`.
- **Quota:** khoảng 30 giờ GPU/tuần theo trí nhớ, cần xem số thật. Hết quota thì rút gọn thí nghiệm.
- **GitHub:** repo đã chuyển private. Không push khi chưa được yêu cầu.

## 4. Lộ trình chi tiết

Điểm dự kiến là ước lượng chưa đo. Mức tăng của các bước chồng lấn nhau, và điểm private có thể thấp hơn CV.

### Bước 1. Mô hình nền (10–11/11), CV dự kiến 0,79–0,82

- [x] Baseline TF-IDF
- [x] Code train, suy luận, kiểm tra, tạo file nộp
- [x] Setup Kaggle
- [x] Train `visobert_mean` 5 fold, tải `runs/` về: CV 0,766
- [x] `scripts/verify.py` trên GPU và CPU của laptop: 0 ô lệch giữa hai bên với float32
- [ ] Xác nhận 0 ô lệch giữa Kaggle và laptop ở lần chạy sau
- [x] Viết `scripts/compare.py` (bootstrap ghép cặp giữa hai run)
- [ ] Thử 8–10 epoch, vì F1 vẫn tăng ở epoch cuối
- [ ] Sửa lỗi nạp `5CD-AI/Vietnamese-Sentiment-visobert`
- [ ] Cập nhật lại lịch theo thời gian thật

| Kết quả CV (model đơn hoặc ensemble nhỏ) | Quyết định |
|---|---|
| ≥ 0,80 | Nộp lần 1, sang bước 2 |
| 0,76–0,80 | Chưa nộp, sang bước 2, nộp khi model đơn hoặc ensemble đạt 0,80 |
| < 0,76 (không hơn baseline) | Dừng lại tìm lỗi code trước khi thử tiếp |

### Bước 2. Chọn backbone (11–13/11), CV dự kiến 0,80–0,83

| Run | Backbone | Ghi chú |
|---|---|---|
| `visobert_mean` | `uitnlp/visobert` | Mốc so sánh |
| `5cd_visobert_mean` | `5CD-AI/Vietnamese-Sentiment-visobert` | Đã học sẵn cảm xúc; cần sửa lỗi nạp |
| `phobert_mean` | `vinai/phobert-base-v2` | Cần tách từ bằng underthesea |
| `xlmr_base_mean` | `xlm-roberta-base` | Đa ngôn ngữ, hợp với review trộn tiếng Anh |
| `xlmr_large_mean` | `xlm-roberta-large` | Nặng; kiểm tra thời gian và dung lượng weights |

**Cách chọn:** giữ 3 model có CV tốt và ít tương quan với nhau nhất, xem bằng tương quan của xác suất OOF. Model yếu hơn một chút nhưng khác biệt có thể có ích hơn model mạnh nhưng giống hệt, nên phải thử trộn trước khi loại.

**Ensemble sớm (mới):** sau mỗi backbone, đo ngay nested CV khi trộn với các model đã có (kể cả SVM). Viết `src/ensemble.py` ở bước này thay vì chờ bước 6. Lần nộp 1 có thể là ensemble nhỏ nếu nó đạt 0,80 trước model đơn.

Ghi chú: XLM-R base hết VRAM trên laptop 6 GB khi train, chỉ train trên Kaggle; PhoBERT dùng `underthesea==9.5.0` để tách từ, cấu hình `segment: true`.

**Kết thúc bước:** chốt 1 backbone chính cho bước 3–5 và 3 backbone cho bước 6.

**Mốc kiểm tra 0,90 (khoảng 15/11, sau bước 3):** nếu model đơn tốt nhất chưa tới khoảng 0,80 và ensemble chưa tới 0,83, coi 0,90 là không còn khả thi; chuyển sang tối ưu thứ hạng và độ chắc chắn.

### Bước 3. Kiến trúc (13–15/11), CV dự kiến 0,82–0,85

Chỉ thử trên backbone chính.

| Thứ tự | Thí nghiệm | Nhắm tới |
|---|---|---|
| 1 | Label-wise attention | Giảm nhầm khía cạnh trong review dài |
| 2 | `nhac` hỗ trợ khen/chê (đa nhiệm) | Giảm đoán khen/chê khi khía cạnh không được nhắc |
| 3 | Dạng câu hỏi theo khía cạnh (tùy chọn) | Phân biệt khía cạnh rõ hơn; tốn compute gấp khoảng 7 lần |

Trước khi thử, phân rã lỗi của `visobert_mean`: lỗi do không nhận ra khía cạnh hay do sai khen/chê. Nếu lỗi khía cạnh chiếm phần lớn thì ưu tiên mục 1 và 3; nếu lỗi cực cảm xúc chiếm phần lớn thì ưu tiên mục 2.

### Bước 4. Loss và chống quá khớp (15–18/11), CV dự kiến 0,83–0,86

Thử theo thứ tự, giữ cái đạt tiêu chí rồi thử cái tiếp theo:

1. ASL thay BCE, xem riêng 4 nhãn yếu
2. `pos_weight` thấp hơn cho nhãn chê (đánh giá cả bằng CV mô phỏng ít chê)
3. LLRD 0,9
4. EMA trọng số
5. R-Drop
6. FGM (train lâu gấp khoảng 2 lần)

### Bước 5. Dữ liệu (18–20/11), CV dự kiến 0,84–0,87

| Thứ tự | Thí nghiệm | Điều kiện |
|---|---|---|
| 1 | Tăng cường cục bộ: ghép 2 review và gộp nhãn, đảo thứ tự câu | Chỉ trên phần train của fold |
| 2 | Giảm trọng số mẫu nghi nhiễu dựa trên OOF | Không sửa nhãn; validation giữ nguyên |
| 3 | LLM sinh câu cho `gia_tri_che`, `vi_tri_che`, rồi `tien_nghi_*` | Prompt không chứa review thật; câu chỉ nói về đúng khía cạnh đã định; số lượng vừa phải; bạn duyệt |

Dữ liệu thêm phải nằm trong `du_lieu_them.csv`, kèm công cụ và prompt trong notebook. Không giữ cũng phải báo cáo là đã thử không hiệu quả.

**Ngày 20/11: đóng băng cấu hình.**

### Bước 6. Train lại và ensemble (20–25/11), CV dự kiến 0,86–0,89

1. Train lại 3 backbone × 5 fold với cấu hình cuối (15 model).
2. Thêm TF-IDF SVM, lưu cả vectorizer và SVM.
3. Hiệu chỉnh xác suất theo từng nhãn trên OOF.
4. Trộn: thử trung bình đều trước, rồi trọng số theo nhãn. Chỉ giữ trọng số phức tạp nếu nested CV cao hơn rõ.
5. Stacking chỉ thử nếu còn thời gian, dùng nested CV.
6. Tối ưu ngưỡng 14 nhãn theo nested CV.
7. Seed thứ hai chỉ thêm khi còn thời gian và CV tăng.
8. Nếu tổng weights quá lớn hoặc suy luận CPU quá lâu: giảm số model trước, chưng cất sau.

### Bước 7. Đóng gói (25–27/11)

- [ ] `submission.ipynb` đã chạy, còn output, có cờ `TRAIN=False`, không in text test
- [ ] Bảng so sánh mô hình: CV, CI, P/R khen và chê, thời gian
- [ ] Đủ chỉ số: F1, P, R, Accuracy, kappa, MCC, balanced accuracy, bootstrap CI
- [ ] Bảng chi phí: thời gian train và suy luận, phần cứng (Kaggle và laptop)
- [ ] Khía cạnh khó nhất, ít nhất 5 ví dụ sai kèm nhận xét (Claude viết, bạn duyệt; ghi rõ có dùng Claude)
- [ ] Hiệu quả của dữ liệu thêm, nếu có
- [ ] `requirements.txt`, `HUONG_DAN.md`, `cau_hinh_may.md`
- [ ] Chạy lại trên thư mục sạch, so sánh CPU và GPU, kết quả khớp `submission.csv`

### Dự phòng (27–29/11)

Chỉ sửa lỗi. Sau khi trang chấm đóng, nộp `KPW2.18.zip`: code, notebook, weights hoặc link tải, `submission.csv` có điểm public cao nhất, `du_lieu_them.csv` nếu có. **Không kèm `train.csv`, `test_blind.csv`.** Xóa 2 dataset trên Kaggle sau khi xong.

## 5. Quy tắc giữ hay bỏ thay đổi

| Mức thay đổi | Xử lý |
|---|---|
| Fold 0 giảm rõ (từ 0,01 trở lên) | Loại, không chạy đủ 5 fold |
| Fold 0 tăng hoặc gần như bằng | Chạy đủ 5 fold, vì một fold không đủ phân biệt mức tăng nhỏ |
| CV 5 fold tăng và P(mới > cũ) ≥ 0,9 | **Giữ** |
| CV tăng nhưng P < 0,9 | Không giữ cho mô hình chính; có thể dùng để tăng đa dạng ở ensemble |
| Tăng CV thường nhưng giảm CV mô phỏng ít chê | Xem kỹ, nghiêng về không giữ |

Nên xem thêm 4 nhãn yếu, nhưng quyết định theo ABSA-F1 chung.

## 6. Chiến thuật nộp bài

Lần có public cao nhất là bản đại diện, nên **chỉ nộp bản mình chấp nhận làm bản cuối**. Dự kiến tối đa 5–6 lần:

| Lần | Thời điểm | Bản nộp | Mục đích |
|---|---|---|---|
| 1 | Cuối bước 1 hoặc 2, khi CV ≥ 0,80 | Mô hình đơn hoặc ensemble nhỏ tốt nhất | Đo độ lệch CV và public, xem P/R từng nhãn |
| 2 | Cuối bước 3 | Nếu CV tăng từ 0,01 | Kiểm tra CV vẫn theo sát |
| 3 | Cuối bước 5 | Nếu CV tăng từ 0,01 | Bản an toàn trước ensemble |
| 4 | Giữa bước 6 | Ensemble đầu tiên | Xem ensemble có giúp thật không |
| 5 | Cuối bước 6 | Ensemble cuối | Bản chính |
| Dự trữ | | Sửa lỗi nếu có | Không dùng để dò điểm |

**Đọc kết quả lần nộp đầu**, với sai số public khoảng ±0,04 (ước tính):

| CV trừ public | Ý nghĩa | Việc làm |
|---|---|---|
| Dưới 0,04 | CV đáng tin | Tiếp tục theo CV |
| Từ 0,04 trở lên | Có thể do lệch tỷ lệ chê hoặc CV lạc quan | Xem P/R nhãn chê: P thấp hơn R nhiều thì thử k = 0,7 (tối đa 2 mức); mô phỏng cho thấy k = 0,5 dễ làm giảm điểm |
| Public cao hơn CV nhiều | Nhiều khả năng do may mắn | Không tăng kỳ vọng; vẫn chọn theo CV |

**Trước mỗi lần nộp, phải đủ:**

- [ ] `verify.py` có `changed_cells = 0`
- [ ] `--kiem-tra` báo hợp lệ
- [ ] Đã lưu `submissions/<NN>/` (`submission.csv`, `thresholds.json`, `NOTE.md`) và weights tương ứng
- [ ] CV cao hơn lần nộp trước

Sau mỗi lần nộp: ghi điểm public vào `NOTE.md`.

## 7. Phương án dự phòng

| Tình huống | Cách xử lý |
|---|---|
| Hết 15/11 mà CV mô hình đơn chưa đạt 0,80 | Bỏ bước 4 và 5 phần tốn thời gian, làm ensemble sớm từ 18/11 |
| Hết 18/11 mà CV chững lại | Làm bước đo trần nhãn (bên dưới) rồi quyết định có đuổi 0,90 không |
| Bị chậm lịch | Bỏ theo thứ tự: dạng câu hỏi → stacking → seed thứ hai → LLM sinh câu → FGM |
| Hết quota Kaggle | Rút gọn thí nghiệm, chạy model base trên laptop vào lúc không dùng máy |
| Kaggle có sự cố | Chờ và chạy lại; lịch có thời gian dự phòng từ 27/11 |
| Suy luận lại không khớp | Không nộp; ghim lại phiên bản thư viện, kiểm tra lại CPU và GPU |
| Tới 25/11 chưa có ensemble tốt | Dùng bản đơn tốt nhất đã nộp, chuyển sang đóng gói |

**Đo trần nhãn (tùy chọn, 2–4 giờ):** tự gán lại 100–200 review train không nhìn nhãn, rồi chấm ABSA-F1 so với nhãn gốc. Khoảng 0,88 thì tối ưu thứ hạng; từ 0,95 thì tiếp tục nhắm trên 0,90; ở giữa thì xem cùng CV. Xem `docs/quy_uoc_nhan.md`.

## 8. Chia việc

| Claude | Bạn |
|---|---|
| Viết code, chạy Kaggle qua CLI, tải kết quả | **Nộp bài lên trang chấm** |
| So sánh thí nghiệm, đề xuất giữ hay bỏ | Quyết định khi plan cần đổi |
| Tạo `submission.csv`, kiểm tra tái lập | Duyệt câu LLM sinh ra và nhận xét lỗi |
| Soạn báo cáo, `HUONG_DAN.md`, `cau_hinh_may.md` | Đo trần nhãn nếu cần; nộp zip |

**Việc của bạn ngay bây giờ:**

- [ ] Gửi thầy phần báo thông tin nhận dạng còn sót (`train_2572`, `train_4125` và các dòng có dạng địa chỉ web)
- [ ] Đổi Kaggle token khi xong lần chạy đầu (token cũ đã nằm trong lịch sử trò chuyện)
- [ ] Kiểm tra hạn nộp và quota Kaggle
- [ ] Lưu mail thầy cho phép dùng Kaggle

## 9. Không được làm (có thể 0 điểm cả nhóm)

- Đưa text `test_blind.csv` vào LLM hay prompt, kể cả trợ lý AI trên Kaggle; in text test ra output.
- Dùng LLM sinh nhãn test; gán tay hoặc chỉnh tay `submission.csv`.
- Tìm lại review gốc trên Internet; dùng điểm sao; sao chép bài nhóm khác.
- Đưa dữ liệu lên GitHub, hoặc notebook có output chứa review. Dataset và notebook Kaggle chỉ để private, không chia sẻ ngoài nhóm.
- Gửi text `train.csv` cho LLM khi thầy chưa cho phép rõ, trừ ví dụ sai trên OOF cho phân tích lỗi mà bạn đã cho phép.
- Dùng dữ liệu ngoài, pseudo-label, dò tỷ lệ nhãn từ test khi chưa hỏi thầy.
- Dùng LLM (Qwen, Llama…) làm mô hình dự đoán test, kể cả bản tự fine-tune: đề dòng 110 cấm đưa text test vào LLM.
- Chọn ngưỡng, trọng số hay epoch dựa trên test.

Tham khảo: `CLAUDE.md` mục 3, `docs/quy_uoc_nhan.md`, `DeBai_ABSA_Hackathon_2026.md`.
