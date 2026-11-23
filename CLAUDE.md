# CLAUDE.md — vi-hotel-absa

Context cho Claude Code. Đọc toàn bộ file này trước khi làm bất cứ việc gì trong repo.

## 1. Dự án là gì

NLP Challenge môn ELC3009 Khai phá dữ liệu Web (ĐH Kinh tế Đà Nẵng, GV Nguyễn Thành Thủy), nhóm **KPW2.18**, 3 người (Trần Thị Anh Xuân, Nguyễn Văn An là nhóm trưởng, Huỳnh Bá Thức).
Bài toán: **Aspect-Based Sentiment Analysis (ABSA)** trên review khách sạn tiếng Việt.

- Input: 1 chuỗi `text` tiếng Việt. Tên riêng, số điện thoại, email, URL đã thay bằng `[TEN]`, `[SO]`, `[EMAIL]`, `[URL]`.
- Output: **21 nhãn nhị phân 0/1** = 7 khía cạnh × {`nhac`, `khen`, `che`}.
- 7 khía cạnh (tiền tố cột, đúng thứ tự):
  `nhan_vien`, `sach_se`, `vi_tri`, `phong`, `gia_tri`, `an_uong`, `tien_nghi`
- Thứ tự cột chuẩn: `id`, rồi với mỗi khía cạnh theo thứ tự trên: `<kc>_nhac`, `<kc>_khen`, `<kc>_che`.
- Quy ước nhãn:
  - `_nhac=1`: review có nói tới khía cạnh (kể cả chỉ mô tả).
  - `_khen=1`: có ít nhất 1 lời khen.
  - `_che=1`: có ít nhất 1 lời chê, **kể cả chê nhẹ, "bình thường", "tạm được", lời góp ý cải thiện**.
  - Vừa khen vừa chê thì `khen=che=1`. Khen hoặc chê bằng 1 thì `nhac` bắt buộc bằng 1.
  - Khen chê chung cho cả khách sạn không thuộc khía cạnh nào.
- Phạm vi từng khía cạnh:
  - `nhan_vien`: thái độ, tốc độ phục vụ, nhận/trả phòng, xử lý sự cố, hóa đơn; "dịch vụ" chung chung; bảo vệ, lễ tân, bell, housekeeping.
  - `sach_se`: độ sạch phòng, phòng tắm, ga gối, hồ bơi; mùi hôi, ẩm mốc, côn trùng.
  - `vi_tri`: khoảng cách tới biển/trung tâm/điểm tham quan, đi lại, khu vực xung quanh, tiếng ồn từ bên ngoài.
  - `phong`: kích thước, nội thất, giường, phòng tắm, thiết bị trong phòng, view từ phòng, cách âm, giấc ngủ.
  - `gia_tri`: đáng tiền hay không, phụ thu, tính tiền sai.
  - `an_uong`: bữa sáng, nhà hàng, bar của khách sạn, đồ uống, thực đơn.
  - `tien_nghi`: hồ bơi chung, spa, gym, khuôn viên, tour, đưa đón, WiFi, bãi đỗ xe, thang máy, sảnh.
- Đề nhắc tới bảng các trường hợp ranh giới trong `DeBai_ABSA.docx`, nhưng file nhóm có không chứa bảng này và nhóm quyết định không hỏi thầy. Dùng quy ước nhóm tự lập đã duyệt: `docs/quy_uoc_nhan.md` (chỉ để gán lại nhãn và phân tích lỗi, không sửa hàng loạt nhãn train).

## 2. Metric và thang điểm

- **ABSA-F1 (điểm xếp hạng) = trung bình cộng F1 của 14 nhãn** (7 khía cạnh × {khen, che}). Mỗi nhãn nặng như nhau (macro). `nhac` và trung tính KHÔNG tính vào điểm chính.
- Bộ chấm: `data/score_absa.py` (chỉ dùng numpy + pandas). Script này đã tính sẵn F1, P, R, Accuracy, kappa, MCC, balanced accuracy, bootstrap CI, cùng bootstrap ghép cặp `--so-sanh` để so 2 bài nộp.
  - Kiểm tra định dạng: `python data/score_absa.py --kiem-tra submission.csv data/test_blind.csv`
  - Chấm OOF: `python data/score_absa.py data/train.csv oof_pred.csv --train data/train.csv --boot 1000 --json out.json`
- Test 732 mẫu = 220 public (điểm hiện ngay sau khi nộp) + 512 private (công bố sau hạn). Xếp hạng cuối theo private.
- Mốc trong đề: đoán toàn 0 đạt 0,000 trên private. Con số TF-IDF + LR 0,683 trên private không có trong đề hiện tại, chưa rõ nguồn.
- Thang điểm 10 (theo đề, cập nhật 2026-11-09):
  - Kết quả private (4,0): **< 0,80: 0 điểm**. Từ 0,80 trở lên xếp hạng trong số nhóm đạt: top 20%: 4,0 · 20–40%: 3,5 · 40–60%: 3,0 · 60–80%: 2,5 · còn lại: 2,0
  - Pipeline và tái lập (2,0) · So sánh ≥2 hướng trên cùng validation (1,5) · Chỉ số tin cậy (1,0) · Chi phí và phân tích lỗi (1,5)
  - Notebook không chạy được, hoặc kết quả không khớp `submission.csv` → phần Kết quả bị 0 điểm.

## 3. QUY TẮC BẮT BUỘC (vi phạm thì cả nhóm 0 điểm)

1. **KHÔNG đọc, in, hiển thị hay đưa nội dung text của `data/test_blind.csv` vào LLM hoặc prompt.** Khi cần thông tin về test, chỉ viết code tính **thống kê tổng hợp** (số dòng, độ dài, tỷ lệ) rồi in ra con số. Không `print`/`head` cột `text` của test. Không mở file test bằng tool Read.
2. Không dùng LLM/API để sinh nhãn cho test. `submission.csv` phải do mô hình nhóm tự train/fine-tune dự đoán.
3. Được dùng LLM để làm sạch hoặc làm giàu **dữ liệu train** và để viết code. Mọi dữ liệu do LLM tạo phải lưu thành `du_lieu_them.csv`, kèm công cụ và prompt trong notebook.
4. Không gán nhãn thủ công test, không tìm review gốc trên Internet, không dùng điểm sao.
5. **Không commit dữ liệu** (`train.csv`, `test_blind.csv`) lên Git và không đưa lên Internet. Ngoại lệ: `data/folds.csv` (chỉ có `id, fold`) được commit. **Ngoại lệ do nhóm trưởng duyệt (23/11/2026):** được đẩy dữ liệu và output (trừ weights) lên repo GitHub **private** `ngvanan05/vi-hotel-absa`, chỉ thành viên nhóm truy cập (ngvanan05, huynhtun812). Không đổi repo sang public, không mời người ngoài nhóm; xóa dữ liệu khỏi repo (cả lịch sử) hoặc xóa repo sau khi xong môn.
6. Pipeline phải chạy lại được từ `train.csv` đến `submission.csv`. Mọi seed phải cố định.
7. **Cam kết nhóm đã ký với thầy (mail 8/11/2026):** chỉ dùng dữ liệu cho bài này; không chia sẻ, đăng tải hay chuyển dữ liệu cho người ngoài nhóm, kể cả lên mạng hoặc kho mã công khai; không tìm cách xác định lại người viết, nhân viên hay cơ sở lưu trú, nếu thấy thông tin nhận dạng sót thì báo ngay cho thầy và không phát tán.
8. **Hệ quả của cam kết, áp dụng cho tới khi thầy trả lời rõ:** Claude không in hay đọc text của `test_blind.csv` trong mọi trường hợp. Với `train.csv`, Claude chỉ làm việc qua code, thống kê và id; ngoại lệ duy nhất do user cho phép (2026-11-09): đọc các ví dụ dự đoán sai trên OOF để viết phân tích lỗi, chỉ đọc số lượng cần thiết, bỏ qua các dòng có thông tin nhận dạng đã biết (`train_2572`, `train_4125`, `train_4666`, `train_1128`, `train_2191`, `train_1701`, `train_1727`, `train_1842`, `train_1933`, `train_1952`, `train_0459`), và ghi rõ trong báo cáo là có dùng Claude cho phần này. Không gửi text train cho LLM để làm sạch; nếu sinh dữ liệu mới bằng LLM thì prompt chỉ dùng mô tả nhãn và quy ước. **Ngoại lệ do nhóm trưởng quyết định (10/11/2026):** được đưa review train cho Claude **viết lại (paraphrase)** để làm giàu dữ liệu huấn luyện, theo điều khoản "được dùng bất kỳ công cụ nào (kể cả LLM) để… làm giàu dữ liệu huấn luyện" của đề. Bỏ `train_2572`, `train_4125`, `train_4666`, `train_1128`, `train_2191`, `train_1701`, `train_1727`, `train_1842`, `train_1933`, `train_1952`, `train_0459`. Kết quả lưu `data/du_lieu_them.csv` (không commit vì là dữ liệu dẫn xuất từ train), nộp kèm zip cho thầy cùng công cụ và prompt. Câu viết lại mang fold của câu gốc và chỉ được dùng khi câu gốc nằm ở phần train của fold. Không áp dụng cho test. **Mở rộng do nhóm trưởng duyệt (13/11/2026, plan S2 trong `docs/PLAN_S0_S3.md`):** được đưa review train cho Claude **đánh dấu đoạn bằng chứng** (chép nguyên văn cụm từ là lý do của từng nhãn khen/chê đang bằng 1; Claude không quyết định nhãn, nhãn giữ nguyên của người gán). Cùng danh sách 11 id bị bỏ. Kết quả lưu `data/du_lieu_them_bang_chung.csv` (không commit, nộp kèm zip cùng prompt `docs/prompt_bang_chung.md`). Chỉ dùng đoạn bằng chứng của dòng thuộc phần train của fold. Không áp dụng cho test. **Ngoại lệ do nhóm trưởng duyệt (15/11/2026, plan R1 trong `docs/PLAN_R1_R5.md`):** được đưa cho Claude đọc các review train bị lọc là nghi sai nhãn (`data/nhan_nghi_ngo.csv`, lọc bằng OOF ensemble, không quá vài trăm review) để **đề xuất** nhãn sửa theo `docs/quy_uoc_nhan.md`; user duyệt từng ô, quyết định cuối là của user (`data/nhan_sua.csv`). Cùng danh sách 11 id bị bỏ. Nhãn sửa chỉ áp vào loss lúc train (`relabel: true`), `train.csv` gốc không đổi, mọi phép chấm vẫn trên nhãn gốc. Khai báo trong báo cáo (căn cứ đề: "làm sạch dữ liệu train" + mục 9 hạng B.10). Theo user báo, thầy đã cho phép dùng Kaggle (2026-11-09): dữ liệu chỉ được đặt trong dataset và notebook **private** của tài khoản thành viên nhóm, không chia sẻ ngoài nhóm, không dùng trợ lý AI của Kaggle trên dữ liệu này, không in text ra output, xóa dataset sau khi xong. Phép này không áp dụng cho Colab, Drive hay dịch vụ khác, và không mở rộng cho việc gửi text train cho LLM. Notebook có output chứa text review không được commit lên Git.

## 4. Dữ liệu (đã đo)

- `train.csv`: 4.688 dòng, 23 cột (`id`, `text`, 21 nhãn). Không trùng, không null. Phân bố nhãn khác test (lời chê được lấy dư).
- `test_blind.csv`: 732 dòng (`id`, `text`). `submission_demo.csv`: 732 dòng đúng định dạng.
- Độ dài review (từ): trung vị 27, p95 114, dài nhất 836 (train); test trung vị 28, p95 101. Chỉ khoảng 1% review dài hơn 200 từ. Dùng `max_len` 256 + dynamic padding.
- Review không dấu: train 2,9%, test 0,1%. Không cần bước khôi phục dấu.
- `[TEN]` có trong khoảng 17% review. Tỷ lệ từ của test không có trong vocab train: 1,2%.
- Teencode nhiều: "ks/ksan", "k/ko/kg", "nv/nvien", "đc/dc", "vs", "gđ", "ság", "5*"… Có trộn tiếng Anh: "view", "vibe", "nice", "take care", "bell", "hk".
- Số mẫu dương (train): nhan_vien khen 2469 / chê 598 · sach_se 1506/443 · vi_tri 1536/**264** · phong 1556/1270 · gia_tri 656/**258** · an_uong 867/651 · tien_nghi 790/648.
- Số review vừa khen vừa chê cùng khía cạnh: phong 328, tien_nghi 114, an_uong 106, nhan_vien 95, vi_tri 66, sach_se 44, gia_tri 5. Vì vậy dùng **sigmoid độc lập**, không dùng softmax theo khía cạnh.

## 5. Kết quả đã có

- Baseline TF-IDF (word 1–2 + char_wb 2–5, sublinear), 5-fold theo `data/folds.csv`, chuẩn hóa NFC + lowercase + gộp ký tự lặp, ngưỡng 0,5 (đo lại 2026-11-09, chi tiết ở `experiments.csv`):
  - LogisticRegression(C=4, balanced): **CV 0,754**, CI95 [0,747; 0,761], 43 giây trên CPU. Khớp gần với 0,755 ghi trước đây.
  - LinearSVC(C=0,5, balanced): **CV 0,757**, CI95 [0,749; 0,764], 19 giây.
  - ComplementNB: CV 0,293. Yếu thật (AUC trung bình 0,74, so với 0,95 của LR), không chỉ do ngưỡng; không dùng làm hướng so sánh chính.
  - Nhãn yếu (SVM): `gia_tri_che` 0,58 · `vi_tri_che` 0,59 · `tien_nghi_khen` 0,61 · `tien_nghi_che` 0,64.
  - TF-IDF: `token_pattern` phải để mặc định; giữ dính dấu câu vào từ làm CV giảm khoảng 0,01.
- Train lấy dư lời chê nên CV có thể lạc quan hơn điểm thật. Lần nộp đầu tiên dùng để đo khoảng lệch CV ↔ public.
- Nghe nói khóa trước có nhóm đạt 0,94 (chưa xác minh cùng metric hay không). Mục tiêu: chắc chắn ≥ 0,80 private (dưới mức này mất 4 điểm), rồi đẩy càng cao càng tốt để vào top 20%; user nhắm ≥ 0,95, tính khả thi sẽ đo bằng bước gán lại nhãn.

## 6. Môi trường

- Máy chính: laptop Lenovo IdeaPad Gaming 3, **RTX 4050 Laptop 6GB VRAM**, Ubuntu, driver 595, CUDA 12.8.
- Python **3.12** qua `uv` (không dùng 3.14 của hệ thống):
  ```bash
  uv venv -p 3.12 .venv && source .venv/bin/activate
  uv pip install torch --index-url https://download.pytorch.org/whl/cu128
  uv pip install transformers accelerate scikit-learn pandas numpy pyyaml iterative-stratification underthesea safetensors ipykernel
  ```
- RAM chỉ 6,4 GiB, swap 5,2 GiB, thường đã đầy khi mở Chrome và VS Code. Đóng bớt ứng dụng trước khi train Transformer. `uv` nằm ở `~/.local/bin`, có thể chưa có trong PATH.
- Kaggle: được thầy cho phép theo user báo (2026-11-09), chỉ ở chế độ private, xem quy tắc 8. Ghi cấu hình Kaggle và phiên bản thư viện vào `cau_hinh_may.md`; weights tải về, suy luận lại để đối chiếu `submission.csv`.
- Lưu trữ (10/11/2026): `runs/` là symlink sang `/mnt/dual/vi-hotel-absa/runs` (ổ NTFS, ntfs-3g); cache Hugging Face ở `/mnt/dual/hf_cache`. Windows đã tắt Fast Startup, máy dual boot. Các script tự kiểm tra `runs/` (`check_runs_dir`) và báo rõ nếu ổ chưa gắn hoặc chỉ đọc. `runs` đã được ignore trong Git.
- 6GB VRAM: model base, batch 8–16 + dynamic padding, bf16/fp16. Model large KHÔNG vừa.

## 7. Cấu trúc repo

```
vi-hotel-absa/
├── CLAUDE.md, README.md, HUONG_DAN.md, cau_hinh_may.md, requirements.txt, .gitignore
├── submission.ipynb          # notebook nộp: chỉ gọi src/, có cờ TRAIN, còn output
├── configs/*.yaml            # mỗi thí nghiệm 1 file
├── src/
│   ├── constants.py          # ASPECTS, COLS (21), MAIN_LABELS (14), SEED=42, đường dẫn
│   ├── data.py               # load_train/test, make_folds, load_folds
│   ├── preprocess.py         # normalize(), teencode, word_segment (PhoBERT)
│   ├── models/tfidf.py       # TF-IDF + LR/SVM/NB
│   ├── models/transformer.py # encoder + head ("cls" | "mean" | "label_attention")
│   ├── train.py              # train 5-fold → runs/<name>/oof.npy + weights
│   ├── predict.py            # load weights → test_probs.npy
│   ├── threshold.py          # tối ưu ngưỡng 14 nhãn trên OOF + luật nhac
│   ├── ensemble.py           # trộn xác suất, tìm trọng số trên OOF
│   └── evaluate.py           # ghi OOF ra CSV 22 cột → gọi score_absa.py
├── scripts/                  # make_folds.py, train.py --config, make_submission.py
├── notebooks/                # EDA, thử nghiệm, phân tích lỗi (không nộp)
├── assets/teencode.json
├── data/                     # gitignore, trừ folds.csv
├── runs/<run_name>/          # config.yaml, oof.npy (4688×21), test_probs.npy, metrics.json, weights/ (gitignore)
├── submissions/<NN_name>/    # submission.csv, thresholds.json, NOTE.md (commit, CV, public)
└── experiments.csv           # log mọi thí nghiệm
```

## 8. Quy ước code

- Logic đặt trong `src/`. Notebook chỉ import và gọi hàm.
- Mọi xác suất lưu theo đúng thứ tự `COLS` (21 cột), shape `(n, 21)`, `float32`.
- Seed: `random`, `numpy`, `torch`, `torch.cuda`, `transformers.set_seed(SEED)`; `cudnn.deterministic=True`.
- Fold: `MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, stratify theo 14 nhãn chính. Tạo một lần, lưu `data/folds.csv`. **Mọi mô hình dùng chung file này.**
- Không rò rỉ dữ liệu: fit vectorizer/scaler chỉ trên phần train của từng fold. Chọn ngưỡng, epoch và trọng số ensemble **chỉ dựa trên OOF**, không nhìn test.
- Hậu xử lý luôn áp dụng: `nhac = max(nhac, khen, che)`. Giá trị ghi ra CSV là int 0/1.
- Ghi file submission: đúng 22 cột theo thứ tự train.csv (bỏ `text`), UTF-8, 732 dòng. Chạy `--kiem-tra` trước khi nộp.
- Mỗi run in ra và lưu: thời gian mỗi epoch, tổng thời gian train, VRAM đỉnh, thời gian suy luận (dùng cho phần Chi phí).
- Mỗi run thêm 1 dòng vào `experiments.csv`: `run_name, config, cv_absa_f1, ci_low, ci_high, f1_khen, f1_che, weak_labels, train_time, note`.
- Tiền xử lý: NFC, lowercase, gộp ký tự lặp từ 3 lần trở lên, teencode. **KHÔNG bỏ stopword, KHÔNG xóa dấu câu hay emoji** (với Transformer). Giữ nguyên `[TEN]` (thêm vào tokenizer làm special token).

## 9. Plan kỹ thuật (thứ tự ưu tiên)

Nguyên tắc: một thay đổi chỉ được giữ khi **CV tăng** và bootstrap ghép cặp P(mới > cũ) ≥ 0,9. Thử trên fold 0 trước, tốt mới chạy đủ 5 fold. Mỗi lần chỉ đổi một thứ.

**Hạng S (bắt buộc)**
1. Backbone: so sánh `5CD-AI/Vietnamese-Sentiment-visobert` vs `uitnlp/visobert` vs `vinai/phobert-base-v2` (PhoBERT cần tách từ bằng underthesea).
2. Head: [CLS]/mean pooling vs **label-wise attention** (mỗi khía cạnh 1 vector truy vấn attention lên token). Đầu ra 21 logit, sigmoid, `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))`.
3. Ngưỡng riêng cho 14 nhãn trên OOF gộp (quét 0,05–0,95 bước 0,01; làm mượt bằng trung vị các ngưỡng gần tối ưu).
4. Ensemble: nhiều backbone × 2–3 seed, trộn xác suất (có thể chọn trọng số theo khía cạnh), rồi tối ưu lại ngưỡng.

Siêu tham số khởi đầu: max_len 256, dynamic padding + `group_by_length`, batch 16 (giảm nếu thiếu VRAM), lr encoder 2e-5 / head 1e-3, warmup 10%, linear decay, 4–5 epoch, early stopping theo ABSA-F1 fold, bf16, weight decay 0,01.

**Hạng A (cộng thêm)**
5. Asymmetric Loss (ASL) so với BCE + pos_weight, xem F1 của 4 nhãn yếu.
6. Mẹo train: LLRD 0,9, multi-sample dropout, EMA trọng số, FGM/AWP.
7. Domain-adaptive MLM trên text train (+ review khách sạn không nhãn). **Không dùng text test.**
8. Dạng câu hỏi phụ: input `"<tên khía cạnh> </s> review"` → 3 đầu ra (tốn compute gấp 7 lần).
9. Stacking: mô hình meta (LR/LightGBM) theo từng nhãn trên xác suất OOF của mọi mô hình (dùng nested CV).

**Hạng B (tùy chọn)**
10. Làm sạch nhãn train dựa trên chỗ OOF ensemble "cãi" mạnh (phải khai báo).
11. LLM sinh dữ liệu cho 4 nhãn yếu, có lọc, chỉ giữ nếu CV trên dữ liệu gốc tăng.
12. Pseudo-label test: hỏi thầy trước, chưa làm.

**Lệch phân bố lời chê:** chỉ hiệu chỉnh nếu điểm public thấp hơn CV hơn 0,04: p' = k·p / (k·p + 1 − p) cho các nhãn `_che`, k ∈ {0,7; 0,5}, rồi tối ưu lại ngưỡng. Thử tối đa 2 mức.

## 10. Quy tắc nộp lên trang chấm

- Tổng cộng 5–7 lần. Nộp khi CV tăng rõ rệt. Khi bằng điểm, nhóm nộp ít lần hơn được xếp trên.
- Bảng xếp hạng lấy lần nộp có **điểm public cao nhất**, và file đó phải nằm trong zip nộp thầy. **Mọi lần nộp đều phải tái lập được**: lưu `submissions/<NN>/` gồm submission.csv, thresholds.json, NOTE.md (commit hash, tên run, CV, điểm public) và giữ weights tương ứng.
- Lần có điểm public cao nhất sẽ là bản đại diện, không tự chọn bản khác được. Vì vậy chỉ nộp bản có CV tốt mà nhóm chấp nhận làm bản cuối, không nộp thử bản CV thấp. Đề chưa nói rõ điểm private có lấy từ đúng lần đó không.

## 11. Sản phẩm nộp thầy (zip `KPW2.18.zip`)

- `submission.ipynb`: đã chạy, còn output, hiển thị chỉ số. Cờ `TRAIN=False` thì load weights → suy luận → ghi submission.csv.
- Các file `.py` (`src/`, `scripts/`), `configs/`, `assets/`, `data/folds.csv`.
- `requirements.txt` (dòng đầu `# Python 3.12`), `HUONG_DAN.md` (cài đặt, chỗ đặt dữ liệu, thứ tự lệnh, thời gian dự kiến cho 2 chế độ, cách diff đối chiếu).
- Weights `.safetensors` + `thresholds.json` (file lớn để link Drive) + `cau_hinh_may.md` (CPU, RAM, GPU/VRAM, OS, Python/CUDA/thư viện, thời gian train).
- `submission.csv` = đúng file có điểm public cao nhất. `du_lieu_them.csv` nếu có.
- KHÔNG kèm train.csv và test_blind.csv gốc.
- Báo cáo trong notebook phải có: bảng so sánh mô hình (CV + CI + P/R khen/chê + thời gian); đủ chỉ số tin cậy (F1, P, R, Acc, kappa, MCC, balanced acc, bootstrap CI); bảng chi phí; F1 theo khía cạnh + khía cạnh khó nhất; **≥ 5 ví dụ sai trên OOF** kèm nhận xét (nhóm lỗi: "ổn/tạm/bình thường", góp ý, nhầm khía cạnh, "nhưng"/phủ định, teencode).

## 12. Việc tiếp theo

**Plan hiện hành: `docs/PLAN.md`; user làm một mình, các thành viên khác không tham gia việc kỹ thuật. Khi khác với mục 9, ưu tiên `docs/PLAN.md`.**

Đã xong (2026-11-09): `.gitignore`, `data/`, `data/folds.csv`, baseline TF-IDF LR/SVM/NB, `src/evaluate.py`. Bản gốc `Data_ABSA_forStudent/` để chỉ đọc và được giữ nguyên, đã ignore.

1. `src/models/transformer.py` + `src/train.py` cho ViSoBERT (thí nghiệm 1–2 ở mục 9), thử fold 0 trước. Mục tiêu CV ≥ 0,80.
2. `src/threshold.py` + `scripts/make_submission.py`, thêm CV mô phỏng tỷ lệ lời chê của test → nộp lần 1 khi CV ≥ 0,80.
3. Gán lại khoảng 200 review train theo `docs/quy_uoc_nhan.md` để đo trần nhãn.
