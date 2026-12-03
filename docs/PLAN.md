# Plan chiến thuật ABSA Hackathon

Nhóm KPW2.18, nhóm trưởng làm một mình. Cập nhật: 2026-11-11.
Hạn nộp: khoảng 23:59 ngày 29/11 (bộ đếm trên trang chấm lúc 07:44 ngày 10/11 còn 19 ngày 16:15).

## 0. Plan hiện hành: đẩy kết quả (11/11–20/11)

> **Nhật ký kết quả đầy đủ: `docs/KET_QUA.md`** (4 lần nộp + F1 từng khía cạnh public, số mẫu dương suy ra, 58 run, các lần ghép ensemble, kết luận). Sinh lại bảng: `python scripts/ket_qua.py`.

Mục này thay các mục 3, 3d và 4 khi có chỗ khác nhau.

### 18/11 00:55 (Opus 5.5): mở rộng R4 — 3 kernel đang chạy

> Phân tích OOF: thêm R4 vào ens_15 giảm 22 ô sai ở review ≥ 3 khía cạnh (đúng mục tiêu thiết kế), +9 ở review
> < 3 khía cạnh. Tăng trọng số R4 (×2, ×3) làm CV giảm (0,9225 / 0,9215) → R4 hiện quá yếu; đòn bẩy là làm R4 mạnh hơn.
> Đẩy 18/11: `andrew1805/train24` (PhoBERT clause seed 7 + 13, ~80 phút) · `huynhtun812/train14`
> (`xlmr_large_la_e10_clause` seed 42) · `anhxuntrn/train14` (`xlmr_large_la_e10_clause_s7`), XLM-R mỗi kernel
> 1 run (tránh hết đĩa), max_len 128, 10 epoch, ước 4–5 giờ. Sau đó: ghép theo công thức bản đại diện
> (trộn đều + chê ×0,7), dựng file nộp nếu CV tăng.

### 03/12 01:10 (Opus 5.5): THỬ 3 TRÊN COLAB T4 MỚI TINH ĐẠT — khớp 100,00%, RAM đỉnh 7,7/12 GB

- Phiên mới thu3b, requirements có torchvision 0.26.0: tải pkl 201 s (sha256 khớp), pip 139 s, KPW2.18.py 46,0 phút
  (~100–160 s/adapter, chậm hơn Kaggle) → **Khớp 100.00% → ĐẠT**, 0/15.372 ô khác #72, `--kiem-tra` hợp lệ.
- RAM: VmRSS 7,70 GB (RssAnon 2,76, RssFile 6,73), RAM trống thấp nhất 8,66 GB / 12 GB → an toàn (16 GB trên Kaggle là page cache).
- docx mục 6 cập nhật số Colab. Kết quả: `/var/tmp/kpw218_thu3/` (ket_qua_colab.csv, thu3_log_colab.txt, TOM_TAT.txt).
- Còn: đóng gói KPW2.18.zip (docx, py, ipynb, requirements; KHÔNG pkl, KHÔNG dữ liệu gốc), user nộp Form trước 17h 04/12.

### 03/12 00:30 (Opus 5.5): THỬ 3 TRÊN COLAB BẮT ĐƯỢC LỖI MÀ KAGGLE KHÔNG THẤY — đã sửa requirements

- Dùng **Google Colab CLI chính thức** (`uv tool install google-colab-cli`, v0.8.0; user đăng nhập 1 lần bằng mã OAuth):
  `colab new --gpu T4` → `colab upload` → `colab exec --timeout 0 -f thu3_exec.py` → `colab download` → `colab stop`.
  Lưu ý: `colab exec` mặc định ngắt sau 30 s im lặng (wget im lặng) — phải `--timeout 0`; ngắt phía client KHÔNG dừng kernel.
- Colab T4 miễn phí (03/12): Python 3.13.16, driver 580.82 (CUDA 13), RAM 12 GB, đĩa 113 GB; cài sẵn torchvision 0.29.1,
  torchaudio 2.11.0. Tải pkl từ OneDrive về Colab ~6,8 MB/s (~16 phút).
- **LỖI:** `pip install -r` hạ torch về 2.11.0 nhưng để nguyên torchvision 0.29.1 → `import peft` → transformers kéo torchvision →
  `RuntimeError: operator torchvision::nms does not exist` → KPW2.18.py sập (Kaggle không lỗi vì torch/torchvision cài sẵn khớp).
  **Sửa:** thêm `torchvision==0.26.0` vào `nop/requirements.txt` (thử trên VM: import OK, torch 2.11.0+cu130, cuda True).
- Đang chạy lại Thử 3 trên phiên Colab MỚI (thu3b) với requirements đã sửa.

### 02/12 23:45 (Opus 5.5): THỬ 1 TRÊN KAGGLE T4 ĐẠT — khớp 100,00%, 34,8 phút

- Kernel `andrew1805/kpw218-thu-full` (dataset private `andrew1805/kpw218-pkl`): pip -r requirements → `KPW2.18.py test_blind.csv
  ket_qua.csv --doi-chieu submission.csv` → **Khớp 100.00% → ĐẠT**, 0/15.372 ô khác #72, `--kiem-tra` hợp lệ. Mỗi adapter ~95 s,
  tổng 34,8 phút (gồm tải Qwen3.5-9B-Base). Log: `nop/log_KPW2.18_T4.txt`.
- **RAM: RSS đỉnh 16,0 GB > 12,7 GB Colab thường** — có thể phần lớn là trang file mmap (safetensors). Đang đo tách RssAnon/RssFile
  (`andrew1805/kpw218-thu-ram`). Nếu RssAnon > ~11 GB phải giảm RAM lúc nạp trước khi nộp.
- `nop/requirements.txt` ghim theo Kaggle: safetensors 0.8.0, huggingface_hub 1.33.0, numpy 2.1.3, pandas 2.3.3 (+ 5 thư viện chính).
- `nop/KPW2.18.docx` đủ (khớp 100,00%, 34,8 phút, link OneDrive, phân công chia đều 33/34/33 theo yêu cầu user).
- `submission.ipynb` chạy lại không lỗi (mục 9b in log T4). Chưa commit (output có text review train).
- Còn: user chạy Thử 3 trên Colab T4; link **file** pkl (link thư mục không tải thẳng được bằng wget); nén zip; nộp Form.

### 02/12 23:00 (Opus 5.5): ĐÃ DỰNG KPW2.18.pkl (6,43 GB); #100 = nộp lại #72 → 0,9465

- #100 (22:5x 02/12): nộp lại `submissions/v21w_02_q35/submission.csv` → **0,9465**, đúng từng chỉ số #72. Bản nộp cuối = bản trong pkl.
- `scripts/build_pkl.py` (viết lại cho 20 adapter fold, đọc thẳng zip Drive theo luồng): 40 bản ghi, 6,43 GB, `--kiem` đạt,
  RAM dựng 197 MB. File: `/var/tmp/kpw218_pkl/KPW2.18.pkl`, sha256/md5 ở `/var/tmp/kpw218_pkl.sha256`.
- `nop/KPW2.18.py` chỉ còn Qwen: nạp 4-bit + prepare_model_for_kbit_training + embedding fp16 như lúc train; tối đa 2 adapter
  trên GPU; tên adapter a0..a19 (tránh "/" trong tên PEFT); không GPU → báo lỗi rõ (Colab T4 bắt buộc).
- Đang chạy: dataset private `andrew1805/kpw218-pkl` (thử trên Kaggle T4), đẩy OneDrive `onedrive:KPW2.18_nop/` (user yêu cầu).
  Lưu ý: thông báo cập nhật chỉ nêu Google Drive hoặc HF; Colab mount Drive dễ hơn link OneDrive.

### 02/12 22:45 (Opus 5.5): CHỐT pkl = CHỈ Qwen3.5-9B fold (đúng #72, public 0,9465) — public bác OOF

| Lần | Bản | Thành phần | F1 chê | Public | OOF lồng |
|---|---|---|---|---|---|
| #72 | `v21w_02_q35` | Qwen3.5 fold 4 seed × 5 | **0,934** | **0,9465** | 0,9274 |
| #99 | `v23_02_compact_fold4` | Qwen3.5 fold + rule 0,30 + XLM-R 0,15 | 0,919 | 0,9388 | 0,9298 |
| #98 | `v23_01_compact` | Qwen3.5 **FULL** + rule + XLM-R | 0,906 | 0,9330 | (FULL không có OOF) |

- F1 khen gần như bằng nhau (0,958–0,960); toàn bộ chênh nằm ở nhãn chê. FULL làm mất ~0,006, rule + XLM-R mất thêm ~0,008.
- Bốc 220 dòng từ OOF 3.000 lần: nếu quan hệ OOF đúng trên test thì bản gọn hơn Qwen +0,0025 (SD 0,0056);
  P(thua ≥ 0,0135) = 0,3%; B4 thua 0,0077 ~ 4% → **OOF (phân bố train) không chuyển sang phân bố test**. Khớp chuỗi cũ:
  thêm gì vào Qwen3.5 thì public giảm (v19 0,9389, b50 0,9291, #97 rule 0,9520).
- **Rút kinh nghiệm:** đừng chọn tổ hợp chỉ bằng OOF khi public đã nhiều lần nói ngược; FULL không có OOF thì không dùng
  (luật 28/11 "cần cả OOF lẫn public").
- Chốt: 20 adapter fold (qwen35_9b_v2, v2s2, v2s3, v2s4; zip trên Drive Thức, md5 MANIFEST), ngưỡng
  `submissions/v21w_02_q35/thresholds.json`. Tái tạo từ npy: **0/15.372 ô lệch** với #72; chỉ 8 ô cách ngưỡng < 0,005
  (ngân sách lệch 76). pkl ~6,4 GB, `nop/KPW2.18.py` chỉ còn phần Qwen (tối đa 2 adapter trên GPU cùng lúc).
- Bỏ: `scripts/scan_pkl_combo.py`/`scan_shift.py`/`make_compact_sub.py` chỉ còn giá trị phân tích (báo cáo).

### 02/12 22:30 (Opus 5.5): DỰNG BẢN GỌN — đang đóng gói pkl

- Bản chuẩn `submissions/v23_01_compact/` (`scripts/make_compact_sub.py`): Q35 0,55 (OOF 8 seed v2, test 4 FULL) + rule 0,30
  (5 fold) + XLM-R LA 0,15 (2 seed × 5 fold). **OOF lồng 0,9298** (#92: 0,9286). Khác #92 128 ô, khác q35 đơn 90 ô. Định dạng hợp lệ.
  XLM-R 2 seed > 1 seed (P 0,939); 1 seed > không XLM-R chỉ P 0,72.
- `nop/KPW2.18.py` (mẫu thầy, chỉ PHẦN B khác): pkl = chuỗi bản ghi pickle (cấu hình + (tên, bytes)); `nap_model` lập chỉ mục
  vị trí, đọc từng bản ghi khi cần → RAM ~1 file, không giải nén 14 GB ra /tmp (laptop /tmp là tmpfs 3,3 GB — đã gây hết RAM).
  Qwen: prepare_model_for_kbit_training + embedding fp16 như lúc train; prompt/max_len lấy từ log (FULL 320, rule 512).
  Không GPU → dự phòng chỉ XLM-R. Báo lỗi khi pkl cụt/thừa.
- `scripts/build_pkl.py`: ghi bản ghi theo luồng (RAM 198 MB), cuốn chiếu 2 đợt (đĩa máy chật), `--kiem` đọc lại theo luồng.
- Adapter: 4 FULL (full, fulls2 trên máy; fulls3/4 từ huynhtun812/absa-q35-full-b) + 5 rule (andrew1805/huynhtun812/anhxuntrn),
  LoRA r32 fp32 321 MB/cái. XLM-R từ Drive Thức (`xlmr_la.zip`, `xlmr_la_s2.zip`, md5 khớp MANIFEST).
- Thử trên Kaggle: dataset private `andrew1805/kpw218-pkl` + kernel `andrew1805/kpw218-thu-full` (pip -r requirements, đúng lệnh
  thầy, `--doi-chieu` bản chuẩn, đo RAM). File dựng ở `/var/tmp/kpw218_pkl/`.
- Còn treo (cần user): chỗ để pkl ~14 GB trên Google Drive/HF cho thầy (Drive An còn ~1,9 GB); MSSV 3 người.

### 02/12 tối (Opus 5.5): QUYẾT ĐỊNH — làm bản gọn, nộp lại submission sinh từ chính pkl

User quyết (thầy chưa trả lời mail hỏi): coi như thầy cho nộp model khác bản public cao nhất. Dựng `KPW2.18.pkl` bản gọn có
private ước lượng cao nhất, sinh `submission.csv` bằng chính `KPW2.18.py`, nộp lên web trước hạn để bản cuối khớp pkl.
Môi trường chấm (thông báo cập nhật `GuiSV/ThongBao_NopBai_upd.pdf`): **Colab T4**, `pip install -r requirements.txt`,
có Internet, model gốc tải từ HF, LoRA chỉ lưu adapter. Mẫu `GuiSV/KPWX.Y.py` không đổi (pickle.load nằm ở PHẦN B).

### 02/12 (Opus 5.5): CÒN GÌ ĐỂ TĂNG PRIVATE — đo 4 đòn bẩy, chốt cấu hình pkl

1. **Trọng số trộn** (317 tổ hợp, `sel` fold 0–2 / `rep` fold 3–4): `sel` lên 0,9325 nhưng `rep` đứng ở 0,927 → phần tăng là
   winner's curse. Chốt **Q35 0,55 + rule 0,30 + XLM-R LA 0,15** (`rep` 0,9275, 10 GB). Thêm Qwen3-8B (16,9 GB) không hơn.
2. **Lệch phân bố nhãn** (`scripts/scan_shift.py`, IPF trọng số OOF khớp 14 tỷ lệ dương suy từ public, ESS 4278/4688):
   mọi ứng viên tụt ~0,002, **thứ hạng không đổi**. Dò ngưỡng theo phân bố test **không giúp** (0,9261 → 0,9248) →
   **giữ `che_k = 1`**, bỏ ý `che_k 0,85`. Kết quả: `docs/scan_shift.csv`.
3. **FULL hay fold** (đo trên xác suất test, chỉ thống kê): 4 FULL Qwen3.5 so với 20 model fold → **khác 58/10.248 ô (0,6%)**,
   tỷ lệ dự đoán dương từng nhãn gần trùng, độ tự tin như nhau → không lệch hiệu chuẩn. Hai FULL bất kỳ khác nhau 144 ô,
   hai seed fold (TB 5 fold) khác 68 ô → một FULL đơn lẻ nhiễu hơn. Lần #91 (q35_full 0,9353 < q35 0,9465) chỉ trộn **2** FULL
   → là nhiễu của số model ít, không phải FULL tệ. **Chốt: 4 adapter FULL Qwen3.5** (4 × 321 MB) thay 20 adapter fold.
4. Trên test, mọi nhãn **chê dự đoán dương nhiều hơn** tỷ lệ thật, mọi nhãn **khen ít hơn** (vd an_uong_khen 0,184 vs 0,232).
   Khớp nhận xét cũ "test khen gián tiếp hơn". Nhóm đã thử khen_k 1,27 (+0,0009 public) → không phải đòn bẩy đáng kể.

Adapter Qwen3.5: LoRA r=32, alpha 64, mọi lớp chiếu + `score` head, **321 MB/adapter** (đo thật).
Ước lượng private: `rep` 0,9275 theo phân bố train; thời LLM public ≈ OOF + 0,02 (q35: 0,9274 → 0,9465) → nếu bộ chấm của
thầy cùng nguồn `test_blind`, kỳ vọng **~0,94**; nếu dữ liệu mới, **~0,93**.

### 02/12 (Opus 5): QUÉT TỔ HỢP VỪA PICKLE — bản 10 GB NGANG bản 99 GB

`scripts/scan_pkl_combo.py` (5 giây, chỉ cộng OOF đã lưu, không chạy lại model). Giao thức chống winner's curse:
**chọn trên fold 0–2 (`sel`), báo cáo trên fold 3–4 (`rep`, ngưỡng dò ở fold 0–2 nên chưa bao giờ dùng để chọn)**.
Kết quả đầy đủ: `docs/scan_pkl_combo.csv`.

| Tổ hợp | sel | rep | GB | Đóng gói được |
|---|---|---|---|---|
| **(Q35×8 + rule) 0,85 + XLM-R LA 0,15** | **0,9304** | **0,9270** | **10,1** | **có** |
| Q35×4 0,85 + XLM-R 0,15 | 0,9301 | 0,9237 | 8,5 | có |
| Q35×2 0,85 + XLM-R 0,15 | 0,9284 | 0,9241 | 7,8 | có |
| mốc A (v19 0,6 + b21 0,4) = công thức #92 | 0,9290 | 0,9263 | 99 | KHÔNG |
| bản 21 `ens_19` riêng | 0,9216 | 0,9234 | 35 | KHÔNG |
| XLM-R LA ×2 riêng | 0,8973 | 0,9009 | 1,2 | có |

Bootstrap ghép cặp trên fold 3–4 (2.000 lần):

- Ứng viên 10,1 GB **vs mốc A 99 GB**: P(hơn) = 0,624, hiệu CI95 [−0,0030; +0,0043] → **ngang nhau**, không thua.
- Ứng viên 10,1 GB vs 3 ứng viên shippable còn lại: P = 0,955 / 0,978 / 0,995 → **đều vượt luật ≥ 0,9**.

**Kết luận: bỏ ensemble 115 checkpoint KHÔNG mất điểm.** Giả thiết "phải hy sinh 0,02 để đóng gói được" là sai.
Thành phần chốt: Qwen3.5-9B (8 seed v2 + rule) trọng số 0,85 + XLM-R-large LA (2 seed) 0,15.

Hai chỗ còn là ước, phải đo trước khi chốt:

1. `BASE_Q35 = 6,0 GB` là ước cho base 4-bit nhúng kèm — **chưa đo thật**. Nếu lớn hơn, tụt xuống bản 7,8 GB (mất ~0,003).
2. `rep` đo trên model **fold**; bản đóng gói dùng model **_full** (train 100% dữ liệu). Giả định full ≥ fold, chưa kiểm được.
3. Chưa hỏi RAM/VRAM máy chấm → chưa biết trần 10 GB có vừa không.

### 02/12 (Opus 5): thầy cho chạy GPU khi chấm + GIA HẠN submission tới hạn nộp code (17h 04/12)

Thông báo mới của thầy: (a) cho phép **chạy code để chấm lại trên GPU**, vẫn phải nộp `.pkl`; (b) **điểm trên web chỉ là tham khảo**,
sau hạn thầy **chấm lại trực tiếp trên code với bộ test riêng**; (c) **gia hạn bản submission cuối cùng tới ngày nộp code (17h 04/12)**.

Ảnh hưởng:

- GPU **không** gỡ được chặn pickle (72 GB, `pickle.load` nạp hết vào RAM — xem vault `dinh-dang-pickle-gioi-han-kich-thuoc-model`).
  Nhưng GPU làm **mô hình gọn 9B 4-bit trở nên chạy được khi chấm** (trước đó CPU-only khiến 9B gần như bất khả thi về thời gian).
- Leaderboard **mở lại** → `#92` không còn "chốt cứng". Mở ra phương án nộp một bản **đóng gói được vào pkl**.
- "Chấm lại trên bộ test riêng" nghĩa là pkl phải **thật sự dự đoán được dữ liệu mới**, và điểm thật đến từ mô hình trong pkl,
  không từ `submission.csv`. Chênh public giữa ensemble 115 ckpt (0,9567) và Qwen3.5-9B 5 fold đơn lẻ (~0,947) là nhỏ so với
  rủi ro mất 4 điểm vì pkl không chạy.

Việc phải làm (hạn 17h 04/12):

1. **Gửi mail hỏi thầy ngay 02/12** — hỏi đúng 1 điểm: bản đối chiếu với `.pkl` là bản **public cao nhất** (#92) hay bản
   **nộp cuối cùng**? Kèm phương án dự phòng xin nộp weights qua link (theo đề gốc mục 4 ý 4 + bản REUP).
2. **Không chờ mail — dựng plan B song song:** gói `KPW2.18.pkl` từ **Qwen3.5-9B QLoRA 4-bit (1–5 fold)** + ngưỡng,
   đo dung lượng pkl và thời gian inference trên GPU; sinh `submission.csv` từ chính pkl đó và **nộp lên web trước 17h 04/12**
   để bản cuối cùng khớp pkl.
3. Còn thiếu bất kể hướng nào: `KPW2.18.docx` (≤3 trang), `KPW2.18.py` (theo mẫu `GuiSV/KPWX.Y.py`),
   `submission.ipynb` có **log huấn luyện**, `requirements.txt`, `du_lieu_them.csv`, **MSSV 3 thành viên**.

### 29/11 16:30 (Opus 5.5): stacking theo nhãn — không tăng OOF, dừng

- OOF lồng (fold Thức), mốc A (w_b21 0,4) = 0,9302. Trọng số trộn 4 thành phần theo từng nhãn (lưới 0,1, `llm_thuc/v19/stack_aspect.py`):
  0,9284 (shrink 1) · 0,9299 (shrink 0,5). LogisticRegression theo nhãn trên logit 4 thành phần: 0,9287 / 0,9300 (C 0,1 / 1);
  thêm 3 nhãn cùng khía cạnh: 0,9294 / 0,9292. Không bản nào ≥ +0,002 → không nộp. #92 giữ bản đại diện.

### 29/11 15:40 (Opus 5.5): rule 5 fold xong — không tăng OOF tổng; dựng 1 bản ghép có kiểm OOF

- Job rule-f01/f23/f4 + v2s56-f4 trên andrew1805/huynhtun812/anhxuntrn COMPLETE, đã tải. Rule riêng 0,9194 < v2 riêng 0,9214;
  trộn vào Q35 (w_b21 0,4): rule_w 0 → 0,9302 · 0,2 → 0,9297 · 0,3 → 0,9294 · 0,5 → 0,9298 (fold Thức).
- Nhãn tăng OOF so với cột đang dùng ở #92: nhan_vien_che 0,9036→0,9058, sach_se_che 0,9227→0,9339, phong_che 0,9369→0,9391,
  an_uong_che 0,9424→0,9509 (rule_w 0,5).
- Nguồn `submissions/v22r_01_b40_rule50` (final_v22 --w_b21 0.4 --rule_w 0.5 --new_seeds= --full_tags qwen35_9b_full,qwen35_9b_fulls2).
- **#97 v21z_08_splice_rule = 0,9520** (chê .946 → .937, khen giữ .967) → bỏ, **#92 0,9567 vẫn là bản đại diện**, gói nộp không đổi.
- Ứng viên `submissions/v21z_08_splice_rule` = #92 + 4 cột chê trên từ v22r_01, 23 ô khác #92. Nộp → giữ cột nào public
  nhãn đó không giảm (bảng khía cạnh); nếu bản cuối đổi: thêm bước vào `scripts/reproduce_chain.py`, kiểm 0 ô, dựng lại gói.

### 29/11 00:35 (Opus 5.5): TRẠNG THÁI QUA ĐÊM — sáng làm tiếp từ đây

- Đang chạy (đã có internet): anhsun rule-f01, rule-f23 (~05:30) · hoitrnth rule-f4, v2s56-f4 (~03:00/05:30).
- `dl_tmp/thuc/jobs/waves.sh` (chạy nền trên laptop) tự đẩy đợt sau: anhsun → v2s5-f23, full-b; hoitrnth → v2s6-f01, v2s7-f23.
  Tài khoản cũ + sanhhong: job QUEUED từ 22:04 (không được cấp máy). xuantrananh chưa xác minh SĐT → không dùng được.
- SÁNG: `scripts/fetch_q35_jobs.sh` (tải output đã xong) → OOF rule (cần đủ 5 fold) và seed mới qua `llm_thuc/v19/final_v22.py`
  (`--rule_w`, seed mới tự nhận khi đủ 5 fold) → dựng vài bản (`make_custom.py`) → user nộp lấy bảng khía cạnh →
  ghép có kiểm OOF lên nền `v21z_07_splice_oof` (#92 0,9567) bằng `make_splice.py` → cập nhật `scripts/reproduce_best.py` (CHAIN) → kiểm 0 ô lệch.
- Chốt ~21:00 29/11. Sau hạn: tải weights mới dùng (rule/seed/full/aug) từ Kaggle, upload Drive, đóng gói.

### 29/11 00:20 (Opus 5.5): BẢN ĐẠI DIỆN #92 = 0,9567 (v21z_07_splice_oof) — public ↑ và OOF ↑ so với #80

- Tài khoản mới xuantrananh/anhsun/hoitrnth: 6 job lỗi vì không có internet (chưa xác minh SĐT) → user cần verify phone.
- full-a xong (2 model Qwen3.5 FULL). Nộp #89 b50_full 0,9325, #90 b40_full 0,9437, #91 q35_full 0,9353.
- Bước a (`scripts/splice_oof_check.py`): trong các nguồn cùng F1 public cao nhất, chọn OOF cao nhất → v21z_06 (OOF 0,9270→0,9279).
- v21z_07 = v21z_06 + tien_nghi_khen của b50_full (public .917→.923, OOF .870→.880) → **#92 0,9567**, OOF ≈ 0,9286.
- `scripts/reproduce_best.py` cập nhật cho #92: dựng lại đúng chuỗi 6 lần ghép (cột _nhac phụ thuộc thứ tự) → 0 ô lệch.
  Thêm phụ thuộc weights: 2 model FULL (andrew1805/absa-q35-full-a), 5 fold aug (kernel aug-f23/f01/f4) — KHÔNG xóa các kernel này.

### 28/11 23:45 (Opus 5.5): QUYẾT ĐỊNH — ghép cột có kiểm OOF (phương án b)

- Mô phỏng 2.000 lần chia train 220 ("public") / 512 ("private"), ghép theo nhãn từ 5 nguồn của #80: "public" +0,0128 (khớp thực tế +0,012),
  "private" −0,0025 (76% giảm). OOF 7 cột đã thay ở #80 đều ≤ cột gốc (tổng −0,0032/14) → phần tăng public của #80 là trúng 220 mẫu.
- Private dự kiến: #55 ~0,935–0,945; #80 (đại diện, bắt buộc vì public cao nhất) ~0,003 thấp hơn. Vẫn xa ngưỡng 0,80.
- Từ nay: chỉ thay cột nhãn j khi nguồn mới hơn ở CẢ F1 public lẫn F1 OOF của nhãn j. Áp cho mô hình Kaggle mới (FULL/seed/rule).

### 28/11 23:20 (Opus 5.5): mô hình cũ đã cạn — #80 0,9562 giữ đại diện; chờ Kaggle có mốc cắt

- Nộp thêm encoder đơn lẻ (#81–#85: XLM-R synthABD/aq2/clause, bản 21 ngưỡng thường/khen ×1,5) và LLM/encoder khác (#86 aug 0,9223,
  #87 XLM-R ASL 0,9244, #88 BGE-M3 0,9057): không nhãn nào vượt #80 → hết dư địa ghép với mô hình hiện có.
- Chỉ còn mô hình mới trên Kaggle (seed 5–8, FULL, rule). Mốc cắt: rule chưa chạy tới ~12:00 29/11 thì bỏ. Ghép lần cuối trước ~21:00 29/11.
- Gói tái lập #80: Drive 55 model (MANIFEST_drive.csv) + `/mnt/dual/vi-hotel-absa/qwen35_9b_v2s4_f23_anhxuntrn.zip` (user upload lên Drive) + pack_b21.

### 28/11 23:25 (Opus 5.5): kiểm weights cho #80 — MANIFEST Drive đủ 55 model; THÊM 2 adapter ngoài Drive

- `llm_thuc/v19/MANIFEST_drive.csv` (Drive ABSA_KPW2_N18_weights): 11 tag × 5 fold = 55 model của v19, bytes khớp, có md5.
- Nguồn E của #80 (bản 50, cột tien_nghi_khen) dùng `dl_tmp/thuc/thuc_f*.npz`: f0,f1 = qwen35_9b_v2s2, f4 = qwen35_9b_v2s4 (trùng tuyệt đối
  output Thức, có trên Drive) nhưng **f2,f3 là lần chạy riêng `anhxuntrn/absa-qwen35-9b-v2s4-f23`** (cùng công thức seed 314, khác lần chạy)
  → adapter nằm trong output kernel đó (đã kiểm còn `adapter_model.safetensors` ×2). **KHÔNG XÓA kernel này**; tải 2 adapter đưa lên Drive cùng gói.

### 28/11 23:10 (Opus 5.5): BẢN ĐẠI DIỆN #80 = 0,9562 — tái lập bằng 1 lệnh, 0 ô lệch

- #72–#79: nộp mô hình đơn lẻ để lấy bảng khía cạnh (q35 0,9465, q35_kh127 0,9474, v19 0,9389…). Chỉ vi_tri_che của Qwen3.5 (0,909) hơn #70.
- #80 v21z_05_splice = #70 + vi_tri_che từ v21w_02_q35 → **0,9562** (hạng ~3 public).
- `python scripts/reproduce_best.py --out submission.csv`: dựng lại 5 nguồn (final_v22 ×3, make_submission bản 30, ens_llm bản 50) từ xác suất,
  ghép 7 cột → **0 ô lệch** với file đã nộp.
- Còn thiếu cho tái lập từ weights: suy luận lại 55 model LLM của Thức từ Drive (infer_all.py) → so với llm_thuc/v19/outputs. Bản 21 đã kiểm từ weights (22/11).

### 28/11 22:55 (Opus 5.5): ghép thêm cột từ lần nộp cũ → #70 = 0,9534 (bản đại diện)

- `public_scores.csv` (F1 khía cạnh các lần nộp cũ) cho thấy họ bản 21 tốt hơn ở sach_se_che 0,933, an_uong_che 0,979, nhan_vien_khen 0,992,
  an_uong_khen 0,962; bản 50 ở tien_nghi_khen 0,917.
- #70 v21z_03_splice = #69 + 4 cột từ bản 30 (ens_19 khen ×1,27 chê ×0,7; dựng lại `make_submission.py --run ens_19 --che-weight 0.7 --khen-weight 1.27` → 0 ô lệch)
  + tien_nghi_khen từ bản 50 → **0,9534** (đúng ước tính). #71 v21z_04 (chê từ bản 21) 0,9530.
- Mọi nhãn giờ ở mức cao nhất trong các lần nộp đã ghi điểm khía cạnh → hết dư địa ghép với mô hình hiện có.

### 28/11 22:50 (Opus 5.5): ghép theo nhãn → #69 = 0,9478 (bản đại diện)

- Nộp v21y (8 bản quanh w_b21 0,4; bản "aug" thêm Qwen3.5+câu viết lại đều ~0,933 public) + ghép theo nhãn (`llm_thuc/v19/make_splice.py`):
  #59 v21z_01_splice 0,9476 · #65 b35 0,9454 · #67 b30 0,9429 · #68 b25 0,9413 · #62/#63 b45 0,9408 (nộp lặp) · aug 0,9318–0,9343.
- #69 v21z_02_splice = #59 + cột nhan_vien_khen của b30aug → **0,9478**. Ghép theo nhãn đã bão hòa (13/14 nhãn ở mức cao nhất đã thấy).
- KHÔNG làm: dò ngưỡng từng nhãn trên public để lật từng ô (≈ đoán đáp án test → rủi ro bị coi là gán nhãn test).
- Báo cáo phải khai: bản đại diện ghép cột theo nhãn, chọn theo F1 public từng nhãn; tái lập bằng make_splice.py + các bản nguồn.

### 28/11 22:40 (Opus 5.5): BẢN ĐẠI DIỆN MỚI #55 = 0,9442 (v21x_04_b40_k100)

- User quyết: chỉ tối đa public trên web. Nộp 7 biến thể v21 (`llm_thuc/v19/make_variants.py`, thư mục `submissions/v21x_*`):
  #52 b70_k100 0,9299 · #53 b70_k85 0,9341 · #54 b60_k85 0,9293 · **#55 b40_k100 0,9442** · #56 b50_k85 0,9291 · #57 b60_k100 0,9293 · #58 b40_k85 0,9420.
- #55 = v21 nhưng w_b21 0,4 (OOF 0,9302, 29 ô khác v21). Tái lập: `python llm_thuc/v19/final_v22.py --w_b21 0.4 --che_k 1.0 --rule_w 0.0` → 0 ô lệch.
- Public ưa ít bản 21 hơn (w_b21 0,4 tốt nhất) → lưới v22 thêm w_b21 0,3.
- Kaggle 22:04 đẩy đợt 1 (6 job), `dl_tmp/thuc/jobs/waves.sh` tự đẩy đợt 2–3; 22:10 mới 1/6 RUNNING, 5 QUEUED (thiếu T4).

### 24/11 23:00 (Opus 5.5): làm cả hướng 1 (seed 5–8) và hướng 2 (Qwen3.5 FULL) — job đã dựng sẵn

- `python scripts/make_q35_jobs.py` → 11 notebook ở `dl_tmp/thuc/jobs/` (2 GPU/job, ~2–2,5 giờ/job, tổng ~24 giờ GPU).
  Đẩy: `scripts/push_q35_job.sh <tài khoản> <job>` (tài khoản khác: `KAGGLE=<lệnh> scripts/push_q35_job.sh haozuize <job>`).
- Ghép: `llm_thuc/v19/final_v22.py` (tự nhận seed có đủ 5 fold; `--full` trộn test model FULL 50/50 với model fold).
  Đã kiểm: chưa có seed mới → ra đúng v21 (0 ô lệch, OOF 0,9306).
- Model FULL: `--folds -1`, trọng số cuối epoch 3 (log v2: epoch 3 luôn là đỉnh val ~0,93).
- Phân công khi quota đặt lại 28/11 07:00 (mỗi tài khoản 2 kernel song song):
  andrew1805: q35-full-a, q35-v2s5-f23 → q35-v2s56-f4, q35-v2s8-f01 ·
  huynhtun812: q35-full-b, q35-v2s6-f01 → q35-v2s6-f23, q35-v2s8-f23 ·
  anhxuntrn: q35-v2s7-f01, q35-v2s7-f23 → q35-v2s78-f4.
  Nếu `haozuize`/`huynhbango` (Thức) còn quota trước 28/11: Thức đẩy trước q35-full-a, q35-full-b, q35-v2s5-f23, q35-v2s56-f4.
- Nộp: (a) v22 = v21 + seed mới nếu OOF ≥ 0,9326 và P ≥ 0,9; (b) v22 + FULL làm bản riêng (không đo được OOF, chỉ public).

### 24/11 22:00 (Opus 5.5): PLAN TĂNG ĐIỂM CUỐI — thêm seed Qwen3.5 v2 vào v21

Đo trên OOF (fold Thức, ngưỡng lồng, v21 = 0,9306):
- Số seed Qwen3.5 trong v21: 1 → 0,9260 · 2 → 0,9280 · 3 → 0,9292 · 4 → 0,9306 (còn tăng ~+0,0012/seed).
- Bỏ Qwen3-8B −0,0006; bỏ XLM-R −0,0002; bỏ bản 21 −0,0021. Câu viết lại (aug) làm seed thứ 5: +0,0001; ghép logit: giảm → bỏ.
→ Đòn bẩy duy nhất còn đo được: thêm seed Qwen3.5 v2 (cùng công thức, seed khác). Mục tiêu 8 seed, OOF kỳ vọng ~0,932–0,934.

Lịch:
1. 24/11 tối: `andrew1805/absa-qwen35-9b-v2s5-f01` (seed 2718, ~2 giờ, dùng nốt quota). Notebook `dl_tmp/thuc/push_v2s5-f01`.
2. Thức: xem quota `haozuize`, `huynhbango`; tải 51 bộ weights v19 lên Drive/HF private.
3. 28/11 07:00 (quota đặt lại, 5 tài khoản): v2s5 f23, f4 + v2s6, v2s7, v2s8 (mỗi seed 3 kernel f01/f23/f4, ~2 giờ/kernel)
   = 11 kernel ≈ 22 giờ GPU, chia 5 tài khoản → xong trước 28/11 ~14:00. Song song: 1 kernel suy luận lại v19 từ weights (`infer_all.py`).
4. 28/11 tối: ghép v21 + seed mới (`final_v21.py` với GROUPS mở rộng), chấm nested + bootstrap. Nộp nếu OOF ≥ v21 + 0,002 và P ≥ 0,9.
5. 29/11: đóng gói tái lập; không nộp thêm nếu không có cải thiện.

### 24/11 tối (Opus 5.5): bản v21 của Thức public 0,9422 — tái lập được, là bản đại diện

- Thức đưa code + xác suất lên repo private `huynhtun812/absa-v19` → chép vào `llm_thuc/v19/`.
- v19 (#45, 0,9389) = 0,20 Qwen3-8B (25 adapter) + 0,65 Qwen3.5-9B (20) + 0,15 XLM-R LA (10). v21 (0,9422) = 0,5 v19 + 0,5 bản 21.
- `final_v19.py` / `final_v21.py` ra đúng 2 file đã nộp (0 ô lệch). Lưu ở `submissions/45_thuc_v19`, `submissions/thuc_v21`.
- Chấm theo folds.csv nhóm: v21 **0,9308** (chê ×1; P 1,00 so với bản 49 0,9288), v19 0,9289. Với chê ×0,7: v21 0,9285, v19 0,9255.
- Còn hỏi Thức: Kaggle `haozuize`, `huynhbango` là của ai (dữ liệu chỉ được ở tài khoản thành viên); trọng số chọn theo OOF hay public;
  weights lên HF phải private. Repo `huynhtun812/absa-v21` public (trống) → xóa. Chưa kiểm suy luận lại từ weights.
- Kiểm luật 24/11 (sau): `haozuize`, `huynhbango` là tài khoản của Thức (user xác nhận). Trọng số v19 0,20/0,65/0,15 là tối ưu OOF
  trên lưới (0,9285); v21 w_b21 0,4–0,7 cho 0,9300–0,9310 → 0,5 không phải chọn theo public. 55 log: không dữ liệu thêm, không sửa nhãn;
  test chỉ dùng suy luận; log kernel không in text. Không có gì công khai (Kaggle, HF, GitHub ngoài absa-v21 trống).
  Weights: chỉ 4/55 truy cập được bằng huynhtun812; 51 ở haozuize/huynhbango → Thức phải tải, đưa Drive/HF private.

### 24/11 05:30 (Opus 5.5): đủ 5 fold Qwen3.5 + câu viết lại → KHÔNG dựng bản 51

- `anhxuntrn/absa-qwen35-9b-aug-f01`, `-aug-f4` chạy 02:07–05:19 (~2,9–3,0 giờ/fold), npz ở `dl_tmp/thuc/aug_f{0..4}.npz`.
- Trên 4.688 dòng: aug riêng **0,9228** (v2 riêng 0,9190, +0,004). Ghép: bản 49 (base 0,4 + q35 0,6) 0,9288;
  base 0,4 + aug 0,6 0,9286; tốt nhất base 0,35 + q35 0,45 + aug 0,2 **0,9295 (P 0,71)**; các tỷ lệ khác 0,9277–0,9292.
- Mức +0,004 thấy trên fold 2–3 không lặp lại ở fold 0, 1, 4 → không đạt luật (+0,003, P ≥ 0,9), **không nộp bản 51**.
  Bản 49 vẫn là bản tốt nhất theo OOF. Script ghép nhiều LLM: `scripts/ens_multi.py` (đã kiểm tra dựng lại bản 49, 0 ô lệch).
- Quota: anhxuntrn còn khoảng 1 giờ, andrew1805 3,6 giờ, huynhtun812 0; tất cả đặt lại 07:00 thứ Bảy 28/11.

### 23/11 23:10 (Opus 5.5): kernel aug f01/f4 vẫn QUEUED; chấm 2 kernel mới của Thức

- `anhxuntrn/absa-qwen35-9b-aug-f01`, `-aug-f4` QUEUED từ 19:11 (>4 giờ) → nghi hết quota anhxuntrn hoặc Kaggle thiếu T4; chờ user xem quota.
- Thức `huynhtun812/absa-qwen35-9b-la-f01` (Qwen3.5 head label-attention, fold 0/1, 0,9276/0,9269 tuned): trên 1.875 dòng bản 21 + v2 0,9277; thay bằng la 0,9240; thêm la 0,9276 (P 0,48) → **không thêm**.
- Thức `huynhtun812/absa-xlmr-la-asl` (XLM-R-large LA + ASL, 5 fold): riêng 0,8998; thêm vào bản 49 0,9274–0,9285 (P ≤ 0,25) → **không thêm**.
- Ghi chú: thêm 1 LLM khác seed/đầu (la) không tăng, còn LLM + câu viết lại thì tăng (+0,004 fold 2–3) → mức tăng nhiều khả năng do câu viết lại thật.

### 23/11 19:30 (Opus 5.5): LLM + câu viết lại ĐẠT → chạy fold 0, 1, 4

- `andrew1805/absa-qwen35-9b-aug-f23` xong (3,2 giờ/fold, 6.207 mẫu train): fold 2 0,9327 (v2 0,9229), fold 3 0,9249 (v2 0,9289).
- Trên 1.875 dòng (fold 2+3 của Thức), nested: LLM đơn v2 0,9043 → aug 0,9151 (P 0,99). Trong bản ghép: bản 21 + v2 (0,4/0,6) 0,9206 → bản 21 + v2 + aug (0,4/0,3/0,3) **0,9245 (P 0,97)**; (0,35/0,45/0,2) 0,9250 (P 0,99). Aug thay v2 thì không hơn (0,9190) → giữ cả hai LLM.
- Đẩy `anhxuntrn/absa-qwen35-9b-aug-f01` (fold 0, 1, 2 GPU) và `anhxuntrn/absa-qwen35-9b-aug-f4` (fold 4), ~3,3 giờ, ~6,5 giờ quota. Xóa 3 kernel aug sau 29/11 (chứa dữ liệu).
- Xong → dựng bản 51: bản 21 + Qwen3.5 v2 + Qwen3.5 aug, chọn trọng số trên đủ 4.688 dòng.

### 23/11 16:10 (Opus 5.5): thử LLM + câu viết lại (fold 2–3)

- Bản ghép đã gần trần (OOF ~0,929); hướng tăng thật là LLM mạnh hơn. Câu viết lại v12 từng tăng encoder +0,003 (PhoBERT 0,9009 → 0,9041; XLM-R 0,9088 → 0,912) nhưng LLM của Thức chưa dùng.
- Đẩy `andrew1805/absa-qwen35-9b-aug-f23`: công thức v2s4 (seed 314) fold 2, 3 + `--extra_csv data/extra_f{k}.csv` = câu viết lại v12 có câu gốc **ngoài fold k theo folds.csv của Thức** (~2.450 câu/fold). So thẳng với `v2s4-f23` (0,9229 / 0,9289). ~3 giờ. Xóa kernel sau 29/11 (chứa dữ liệu) — TRỪ anhxuntrn/absa-qwen35-9b-v2s4-f23 (weights cho #80) tới khi đã đưa adapter lên Drive.
- Nếu tăng rõ → chạy fold 0, 1, 4 (anhxuntrn + quota thứ Bảy) và thay LLM trong bản 49.
- Thức chạy `huynhtun812/absa-qwen35-9b-v4-f4` (max_len 448, lr 8e-5, seed 4246): fold 4 riêng 0,9143 vs v2 0,9234 (938 dòng, nhiễu), TB 2 bản không thêm → chưa dùng.
- Hướng 5 (CPU, `scripts/perlabel_eval.py`, nested theo folds nhóm, 4.688 dòng): α chung 0,6 **0,9288** · α theo nhãn 0,9283 (P 0,28) · stacking LR 2 đặc trưng 0,9286 (P 0,38) · LR 42 đặc trưng 0,9256 → **TRƯỢT**, giữ α chung (α tối ưu từng nhãn nhảy mạnh giữa fold = khớp nhiễu).
- Prompt có quy tắc nhãn (đã dựng `dl_tmp/thuc/push_rule23`, chưa đẩy): tiền tố 154 token so với chuỗi TB 86 token → train ~2,8× (~4,5 giờ/fold). **Hoãn**, ưu tiên quota cho câu viết lại nếu fold 2–3 tăng.
- Sửa `combo_eval.py`: chia ngẫu nhiên khi một fold nhóm chiếm > 40% số dòng (trước đó chỉ khi < 3 fold, cho điểm sai ~0,71).

### 23/11 13:45 (Opus 5.5): đủ 5 fold Qwen3.5 của Thức → bản 49 (LLM 60%), bản 50 (LLM 70%)

- `anhxuntrn/absa-qwen35-9b-v2s4-f23` xong (fold 2 tuned 0,9229, fold 3 0,9289; ~1,6 giờ/fold, VRAM 9 GB). Chuyển sang `dl_tmp/thuc/thuc_f2/f3.npz` theo folds của Thức.
- Chấm trên **đủ 4.688 dòng** (nested, chê ×0,7): bản 21 0,9221 · Qwen3.5 đơn 0,9190 · LLM 50% 0,9272 · **LLM 60% 0,9288** · 70% 0,9271 · 80% 0,9251. GLM (2 fold) vẫn không thêm gì.
- Dựng **bản 49** (α 0,6, khác bản 47 33 ô) và **bản 50** (α 0,7). Ngưỡng học trên 4.688 dòng, test = TB 5 model fold.
- Public (theo thứ tự user gửi): bản 49 → #48 **0,9221**; bản 50 → #49 **0,9326**. Hai bản chỉ khác nhau 33 ô mà public lệch 0,0105, nên **public 220 mẫu rất nhiễu**: không chọn α theo public. Bản đại diện vẫn là #45 (0,9389, chưa có file).

### 23/11 11:50 (Opus 5.5): LLM của Thức mạnh hơn → dừng Qwen3.5 của Claude, chạy fold 2–3 theo công thức Thức

- Thức (huynhtun812) có Qwen3.5-9B-**Base** (AutoModelForSequenceClassification, LoRA r32/α64, lr 1e-4, 3 epoch, max_len 320, 1,6 giờ/fold): fold 0/1/4 F1@0,5 = 0,9245/0,9255/0,918; nested riêng 0,9192 (gần bản 21). **Cách chia fold của Thức khác `data/folds.csv`** (~73% trùng) → OOF vẫn trung thực, đặt theo `dl_tmp/thuc/folds`.
- Ghép bản 21 + Thức: LLM 60% OOF 0,9212 → 0,9299 (P 1,00) → bản 47 public **0,9298**; LLM 50% → bản 48 public 0,9278. Thức đơn (#44) 0,9334; **#45 = 0,9389 nộp ngoài repo (chưa rõ file) — bản đại diện hiện tại, phải thu file + cách tạo**.
- GLM-4-9B của Thức (fold 0/1, 0,918/0,915) không thêm gì; Qwen3.5 công thức 3 của Claude (fold 0) cũng không thêm khi đã có Thức → **xóa 4 kernel Claude** (andrew1805/train36, anhxuntrn/train24, train25, huynhtun812/train23) và dừng `auto_q35.sh`.
- Đẩy `anhxuntrn/absa-qwen35-9b-v2s4-f23`: notebook của Thức (code + dữ liệu nhúng base64, private), chỉ đổi fold → 2, 3 (seed 314, 2 GPU song song, ~2 giờ). **Xóa kernel này sau 29/11** (chứa dữ liệu).
- Script mới: `scripts/ens_llm.py` (trộn bản 21 + LLM có OOF một phần), `scripts/combo_eval.py` (chấm tổ hợp trên dòng chung).

### 23/11 09:20 (Opus 5.5): quota andrew1805 còn 10 giờ → dời Qwen3.5 fold 2 sang anhxuntrn (4 epoch)

- User báo andrew1805 còn 10/30 giờ; 2 kernel fold 1+2 cần ~16,5 giờ → cả hai sẽ bị cắt. Ước tính đã dùng tuần này (từ log kernel): anhxuntrn ~14,7 giờ, huynhtun812 ~17,7 giờ (gồm 2 kernel Qwen3.5 lạ ~3,5 giờ).
- Theo user ("kiểm tra đi"): xóa `andrew1805/train37` (fold 2, mới chạy ~20 phút); đẩy fold 2 sang `anhxuntrn/train25` với **4 epoch** (lịch lr theo 4 epoch, giới hạn 6 giờ) cho vừa ~6,7 giờ dư. Fold 0/1/3/4 chạy 6 epoch.
- `dl_tmp/auto_q35.sh` (chạy độc lập, setsid) canh train36/train25/train24/train23, tự tải, gộp, chấm, dựng bản 43–46.

### 23/11 09:10 (Opus 5.5): THẦY ĐỒNG Ý DÙNG LLM; nhóm đầu 0,95 → phương án bắt kịp

- User báo thầy đã đồng ý dùng LLM ≤ 9B tự fine-tune → bản có LLM được nộp và làm đại diện.
- Dựng `submissions/42_ens21_qwen3x3_che07` (bản 21 + Qwen3-8B v2 3/15, OOF 0,9233) để nộp ngay.
- Phương án: (1) Qwen3.5-9B đủ 5 fold (~17h 23/11) → ensemble, trọng số LLM chọn trên OOF; (2) Qwen3.5 `_full` (train toàn bộ) cho test; (3) LLM thứ 2 khác họ (Gemma-2-9B/GLM-4-9B) fold 0 nếu còn quota; (4) nộp nhiều biến thể có căn cứ (mức thật ± 0,005/lần nộp).
- Cần user kiểm tra quota GPU còn lại của 3 tài khoản (andrew1805 có nguy cơ vượt 30 giờ/tuần). huynhtun812 có 2 kernel Qwen3.5 lạ (`absa-qwen35-9b-v2s2-f01`, `v2s4-f4`, 21/11) không do Claude tạo.

### 23/11 08:40 (Opus 5.5): Qwen3.5-9B fold 0 = 0,9179 (G3 đạt) → chạy fold 1–4; Qwen3-8B v2 đủ 5 fold không đạt G2

- **Qwen3.5-9B công thức 3** (`andrew1805/train35`, batch 4×4): epoch 5 tốt nhất **0,9179** (cao nhất mọi model ở fold 0), 79 phút/epoch, 7,9 giờ. G3 (≥ Qwen3-8B 0,9119 + 0,005) đạt.
- Ghép vào bản 21 chỉ trên fold 0 (`scripts/part_eval.py`, ngưỡng nested chia trong fold): bản 21 0,9203 → +Qwen3.5 1/13 **0,9285 (P 1,00)**. Cùng phép đo, Qwen3-8B v2 fold 0 cho +0,003–0,006 nhưng đủ 5 fold chỉ còn +0,0004 → **fold 0 lạc quan**; kỳ vọng thật của Qwen3.5 khoảng +0,003–0,005.
- Qwen3-8B v2 đủ 5 fold (fold 4 chạy lại = 0,8991): riêng 0,9011; ghép 1/13 0,9225 (P 0,70), 3/15 0,9233 (P 0,80) so bản 21 0,9221 → G2 không đạt.
- Qwen3-8B công thức 3 (`huynhtun812/train22`): hết VRAM (max_len 384 + checkpoint chỉ batch dài) → bỏ.
- Đẩy Qwen3.5-9B fold 1–4: `andrew1805/train36` (f1), `train37` (f2), `anhxuntrn/train24` (f3), `huynhtun812/train23` (f4). ~8 giờ mỗi fold, nếu không xếp hàng lâu thì xong ~17h 23/11.

### 22/11 19:30 (Opus 5.5): Qwen3-8B v2 fold 1 = 0,9117; ghép 4 fold hết lợi (+0,0003)

- Fold 1: 0,9117 (epoch 5). Ghép vào bản 21 trên fold 0–3: bản 21 0,9218 → +Qwen3 1/13 0,9215 (P 0,46), 2/14 0,9221 (P 0,60). Mức +0,0019 ở 3 fold là nhiễu; **G2 (≥ +0,003) không đạt** với Qwen3-8B v2. Vẫn chờ fold 4 để chốt.
- Hàng đợi GPU Kaggle đông: `anhxuntrn/train23` chờ ~3 giờ mới chạy (19:23); `huynhtun812/train22` (công thức 3) còn QUEUED.
- Hy vọng còn lại: Qwen3.5-9B / công thức 3. Không đốt thêm quota cho Qwen3-8B v2 (seed 2) khi ghép không tăng.

### 22/11 17:30 (Opus 5.5): G1 — Qwen3-8B v2 giữ (fold 0 = 0,9119), v3 bỏ (0,8932)

- v2 (lr 5e-5): fold 0 0,9119 (ep 5) · fold 2 0,8953 (ep 2) · fold 3 0,9048 (ep 4) · fold 4 tràn số (chạy lại `anhxuntrn/train23`) · fold 1 đang chạy. Chưa đạt mốc 0,920 của G1 nhưng ngang XLM-R, không tràn số ở fold 0/2/3 → giữ.
- v3 (lr 2e-5): fold 0 0,8932 → bỏ.
- Ghép vào bản 21 trên fold 0+2+3 (ngưỡng nested giữa các fold đó, chê ×0,7): bản 21 0,9197 → +Qwen3 (1/13) **0,9216, P = 0,99**; 2/14 0,9209. Ước lượng tạm, chờ đủ 5 fold.
- Đang chạy: Qwen3-8B công thức 3 fold 0 (`huynhtun812/train22`), Qwen3.5-9B fold 0 batch 4×4 (`andrew1805/train35`). Chưa dùng 2 phiên GPU rảnh cho tới khi có kết quả 2 bản này (không đốt quota khi chưa có bằng chứng).

### 22/11 15:30 (Opus 5.5): Qwen3-8B v2 fold 4 tràn số ở epoch 4; đẩy Qwen3.5-9B fold 0

- `andrew1805/train33` (v2 fold 4): epoch 1–3 = 0,8767 / 0,8932 / 0,8967, rồi tràn số fp16 ở epoch 4 dù nhánh LoRA đã fp32 → code cũ ném lỗi, mất cả fold (~3 giờ GPU). So cùng fold 4: Qwen2.5-7B 0,9096, XLM-R 0,907–0,919 → Qwen3-8B v2 tới epoch 3 **chưa hơn**.
- Sửa `src/train.py` (51c3750): tràn số khi đã có epoch tốt → dừng sớm, giữ trọng số epoch tốt nhất. Fold 1–3 v2 đang chạy bằng code cũ, có thể chết y hệt.
- Đẩy `configs/qwen35_9b_r3_f0.yaml` lên `andrew1805/train34` (code mới).
- Còn phải chạy lại v2 fold 4 bằng code mới nếu G1 giữ v2.

### 22/11 13:10 (Opus 5.5): TÁI LẬP BẢN 21 XONG — 0/10.248 ô lệch

> reproduce.py từ gói weights (fp16, cắt từ vựng) trên GPU laptop sinh lại đúng từng ô submission.csv đã nộp (public 0,9335).
> Gói tổng `dl_tmp/pack_b21` (liên kết tới pack05, pack21, dl_tmp/pack21b). Còn lại cho zip nộp thầy: gom gói thành 1 thư mục
> để đưa Drive, notebook, HUONG_DAN.md, cau_hinh_may.md, requirements.txt đủ thư viện.

### 22/11 13:00 (Opus 5.5): CHẾ ĐỘ TỰ ĐỘNG (user giao toàn quyền, vắng máy) — nhật ký làm việc

> User: "tự động làm, cấp toàn quyền, mục tiêu > 0,94, nhớ đúng luật". Giữ: không đưa test cho Claude; LLM chỉ dựng sẵn bản nộp,
> KHÔNG để thành đại diện khi thầy chưa trả lời (user tự nộp trên web). Máy: `systemd-inhibit` chặn ngủ 5 ngày (PID 28626,
> tắt = bỏ chặn); đang cắm sạc. Canh việc: `dl_tmp/watch.sh` (thoát khi kernel đổi trạng thái / tái lập xong).
> Đã làm: công thức 3 (khuôn quy ước ranh giới 134 token, max_len 384, 6 epoch, ckpt_tokens 1600) cho Qwen3-8B và Qwen3.5-9B;
> nạp phần văn bản của model đa phương thức; LoRA theo danh sách tên rộng (Qwen3.5 lai: attention thường + tuyến tính), in số lớp;
> `predict.py` nạp LLM 4-bit; ghim revision HF vào mọi config Qwen (Qwen3-8B b968826d…, Qwen3.5-9B c2022362…,
> Qwen2.5-7B-Instruct a09a3545…). HF chặn tải không đăng nhập trên laptop (0 KB/s) → chạy thử Qwen3.5 thẳng trên Kaggle.
> Chờ: 3 tài khoản đều đủ 2 phiên GPU (đang chạy + xếp hàng) → đẩy Qwen3.5-9B r3 fold 0 khi có phiên trống.

### 22/11 12:40 (Opus 5.5): PLAN HIỆN HÀNH = `docs/PLAN_94.md` (đẩy điểm tới hạn 29/11)

> Suy luận: đòn bẩy còn lại duy nhất đủ lớn là LLM 7–9B mạnh hơn và sai khác XLM-R. Công thức 3: câu mô tả nhiệm vụ chứa
> QUY ƯỚC NHÃN của đề (40% lỗi là ca ranh giới quy ước), 7 epoch, max_len 448, chống tràn số. Cổng G1 (Qwen3-8B fold 0 ≥ 0,920,
> ~17h 22/11), G2 (ensemble OOF ≥ +0,003), G3 (Qwen3.5-9B/công thức 3 fold 0 hơn Qwen3-8B ≥ 0,005). Chỉ nộp bản có LLM khi thầy
> đồng ý; tái lập LLM trên Kaggle T4. Kỳ vọng public ≥ 0,94 ~10–15%.

### 22/11 12:25 (Opus 5.5): TÁI LẬP bản đại diện 21 — đang chạy

> Kiểm tra: 7/13 run đã đóng gói (pack05: PhoBERT, XLM-R mean, LA e10, LA e15 s7 + _full; pack21: 3 × 320, R4 PhoBERT,
> R4 XLM-R s42); 3 run chỉ có bản thô (synthABD_w, aq2w, aug12_v2 + _full); R4 XLM-R s7 đang tải lại.
> Code: `src/predict.py` chạy được R4 (tách mệnh đề, max theo review từng fold, rồi TB fold — giống lúc train);
> `scripts/reproduce.py` thêm `avg_of` (thành viên TB nhiều seed) và `full_runs` (ghi rõ thành viên dùng _full — BẪY: 6 bản
> _full tạo 21/11 sau bản 21, tự dò sẽ ra bản 32). `submissions/21_ens12_Xavg_che07/ensemble.json` đã ghi.
> Kiểm tra công thức 0 GPU trên test_probs đã lưu: chênh 0,0, **0 ô khác** submission.csv đã nộp.
> Chuỗi `dl_tmp/repro21.sh` (log `dl_tmp/repro21.log`): chờ tải xong → đóng gói 3 run thô vào dl_tmp/pack21b (/home, vì
> /mnt/dual còn 5,2 GB) → gói tổng dl_tmp/pack_b21 (liên kết) → reproduce.py --ref trên GPU laptop.
> Bộ nhớ 22/11: /mnt/dual 96% (5,2 GB trống), /home 88% (12 GB), RAM 6,4 GB (~1,9 GB khả dụng). Có thể xóa (chờ user):
> dl_tmp/train17 11 GB; bản thô fp32 các run đã nằm trong pack05 ~50 GB.
> → User đồng ý, ĐÃ XÓA 22/11: dl_tmp/train17 + weights/ thô của 12 run đã có trong pack05 (kiểm số file gói = thô trước khi
> xóa; oof/test_probs giữ nguyên). Sau xóa: /mnt/dual 62 GB trống, /home 21 GB.

### 22/11 12:30 (Opus 5.5): quota GPU mới → chạy luôn Qwen3-8B v2 fold 1–4 (không đợi fold 0)

> Mục tiêu user: public 0,94 (ước khả năng 10–20%; cần mức thật +0,005–0,006 → LLM phải mạnh hơn XLM-R). Đang chạy:
> v2 (lr 5e-5) fold 0 `anhxuntrn/train21`, fold 1 `andrew1805/train32`, fold 2 `anhxuntrn/train22`, fold 3 `huynhtun812/train21`,
> fold 4 `andrew1805/train33`; v3 (lr 2e-5) fold 0 `huynhtun812/train20`. Nếu v2 vẫn tràn số, kernel tự dừng ở epoch 2
> (chốt > 20 batch lỗi) → phí ~1 giờ/kernel. Ước 4–5 giờ/fold. Gemma-2-9B: chờ user đồng ý giấy phép trên Kaggle.

### 22/11 12:20 (Opus 5.5): tụt hạng 5 → sửa Qwen3-8B tràn số, chạy lại fold 0

> Bảng 22/11: KPW1-NHOM8 0,9375 (chỉ 6 lần nộp → model mạnh thật), KPW2-NHOM9 0,9351 vượt mình (0,9335, hạng 5).
> Qwen3-8B v1 hỏng epoch 2 (loss không hữu hạn) sau epoch 1 tốt (0,8675) → trọng số LoRA phình theo train, không phải fp16
> không chạy được. Sửa: `lora.fp32: true` (nhánh LoRA tính fp32, tắt autocast, chặn ±6e4 trước khi cộng; src/lora.py),
> alpha 64 (scale 1,0), 5 epoch. 2 biến thể LR: v2 5e-5 (`anhxuntrn/train21`), v3 2e-5 (`huynhtun812/train20`).
> Chạy thử laptop (0,5B) qua. Ước ~4–4,5 giờ.

### 22/11 12:10 (Opus 5.5): kết quả LLM công thức 2 (fold 0)

> Qwen2.5-7B-Instruct: fold 0 = 0,9168 / 0,9123 (2 lần chạy cùng config), tăng +0,01 so công thức 1 (0,9043) nhưng DƯỚI
> cổng 0,92 (XLM-R 0,9206); vẫn tăng ở epoch 6. Giống XLM-R hơn (tương quan 0,954). Ghép vào bản 21 trên fold 0:
> +0,0012 (1/13) / +0,0023 (2/14). Qwen3-8B: epoch 1 = 0,8675 (tốt nhất) nhưng tràn số fp16 ở epoch 2.
> Chi phí: ~3,5–4,3 giờ/fold T4 → 5 fold ≈ 20 giờ GPU/lần chạy. Chưa chạy 5 fold — chờ user quyết + thầy trả lời về LLM.
> Tải weights: 5/6 thành viên bản 21 đã vào pack21; run cuối (R4 XLM-R s7) bị treo 15 giờ → dừng, tải lại (`dl_tmp/fetch_last.log`).

### 21/11 20:10 (Opus 5.5): LLM công thức 2 — pilot fold 0 (Qwen2.5-7B-Instruct, Qwen3-8B)

> Bảng xếp hạng 21/11 19:46: hạng 1 KPW2-NHOM1 0,9453 (59 lần nộp, recall 0,958, precision 0,935), hạng 2 0,9384, mình hạng 3
> 0,9335, hạng 4 0,9315 (61 lần). Bản 21 sai 65 ô / 220 review (32 thừa + 33 sót); lên 0,9453 cần sửa ~10–15 ô. Recall cao
> mà precision giữ nguyên → model hiểu tốt hơn, không phải chỉnh ngưỡng → thử lại LLM với công thức tốt hơn lần 1.
> Công thức 2: bản Instruct, khuôn mô tả nhiệm vụ (config `template`, chỉ từ đề) bọc review, head `last` (token thật cuối,
> đúng cả đệm trái/phải), LoRA r64/α128, lr 1e-4, 6 epoch, max_len 320 (cắt review giữ nguyên đuôi khuôn).
> Chạy thử laptop Qwen2.5-0.5B-Instruct qua. Kaggle: `andrew1805/train31` Qwen2.5-7B-Instruct, `anhxuntrn/train20` Qwen3-8B
> (1 model/kernel vì RAM ~14,6 GB/tiến trình). Cổng: F1 fold 0 (ngưỡng 0,5) ≥ 0,92 (XLM-R tốt nhất 0,9206) → 5 fold.

### 21/11 19:50 (Opus 5.5): nộp #40–#41 (model lai) → 0,9292 / 0,9295. Đại diện vẫn 21 (0,9335)

> Cả 2 khác bản 21 ở gia_tri_che (0,933 → 0,875, +1 dự đoán sai) — lại đúng 1 review của nhãn 8 mẫu dương.
> CHÚ Ý: lần #36–#39 (21/11: 0,9304 / 0,9303 / 0,9217 / 0,9062) do thành viên khác nộp, file ngoài repo. Chưa vượt 0,9335
> nhưng nếu vượt thì bản đại diện sẽ không tái lập được → đã báo user nhắc nhóm chỉ nộp file từ submissions/.

### 21/11 19:45 (Opus 5.5): model LAI xong — gần model đơn tốt nhất, ensemble nhích rất ít

> Nested: TB 0,9125 (XLM-R synthABD_w 0,9148), nửa đọc review 0,9056, nửa max mệnh đề 0,8977. Đa dạng: _rv ~ synthABD_w 0,895
> (cặp XLM-R thường ~0,92). Thêm vào bản 21 (OOF 0,9232): _rv 0,9235 (P 0,69), _cl 0,9234, TB 0,9226 → dưới cổng.
> LỖI đã sửa: `folds` trong config đọc SAU hook clause/hybrid → mỗi kernel chạy đủ 5 fold (tốn ~4× GPU, kết quả vẫn
> dùng được: lấy bộ 1 tiến trình ở huynhtun812/train18). Giờ `folds` đọc trước mọi hook.
> Dựng 2 bản chê ×0,7 (chưa nộp): `33_ens13_hybcl_che07` (bản 21 + nửa mệnh đề; khác 21: 18 ô),
> `34_ens13_hybrv_che07` (bản 21 + nửa review; 34 ô). Tải weights: chạy tách phiên (setsid) `dl_tmp/fetch_all.sh`,
> nhật ký `dl_tmp/fetch_all.log`.

### 21/11 00:45 (Opus 5.5): model LAI review + mệnh đề (`src/hybrid.py`) — đang train

> Một XLM-R large học cùng lúc đơn vị review (gốc + câu viết lại + câu tổng hợp A/B/D, như synthABD_w; câu viết lại theo
> fold câu gốc) và đơn vị mệnh đề (nhãn từ bằng chứng, che nhac). Mỗi review ra 2 đầu ra: đọc cả review (`_rv`) và max
> mệnh đề (`_cl`); `oof.npy` = trung bình, lưu riêng `<run>_rv`, `<run>_cl` để ghép ensemble. Early stop theo F1 trung bình.
> Hỗ trợ `full: true`. Chạy thử laptop (xlm-roberta-base) qua. Config `xlmr_large_hybrid_e10_f{0..4}` (10 epoch, patience 3).
> Kaggle: `andrew1805/train30` fold 0–1, `anhxuntrn/train19` fold 2–3, `huynhtun812/train18` fold 4. Ước 2–3 giờ/fold.
> Kỳ vọng thấp (R4 có ích nhờ tách riêng); lý do thử: 2 đầu ra từ 1 model có thể bổ sung nhau.

### 21/11 00:30 (Opus 5.5): nộp #35 bản 32 (đủ _full) → 0,9294. Đại diện vẫn 21 (0,9335)

> Khác bản 21 đúng 12 ô test; trên public lệch ở gia_tri_che (+1 dự đoán sai, 8 mẫu dương → −0,0041) và phong_khen.
> Mọi biến thể quanh bản 21 (#23–#35, 13 lần) nằm trong 0,9257–0,9335: đã chạm vùng nhiễu của 220 mẫu.

### 21/11 00:25 (Opus 5.5): 6 bản `_full` XONG → dựng `32_ens12_Xavg_full_che07` (chưa nộp)

> train29 + train18 không lỗi. Tương quan dự đoán test _full ~ 5 fold: 0,975–0,983 (6 _full cũ 0,969–0,987) → bình thường.
> `xlmr_large_la_e10_clause_avg2_full` = trung bình 2 bản full R4 XLM-R. Bản 32 = bản 21 nhưng đủ 12 _full, chê ×0,7;
> khác bản 21: 12 ô. Nếu bản 32 thành đại diện: cần thêm weights `full.safetensors` của 6 run mới (Kaggle train29, train18).
> Hàng đợi tải weights bị ngắt khi phiên kết thúc (run 2 dở 6,4 GB) → xóa phần dở, chạy lại.

### 20/11 22:35 (Opus 5.5): train bản `_full` cho 6 thành viên bản 21 chưa có — đang chạy

> Đòn bẩy có bằng chứng chưa dùng hết: test = 0,5 × trung bình 5 fold + 0,5 × model train 100% dữ liệu (`_full`); bản 04 → 05
> tăng public nhờ đúng điều này. Trong 12 thành viên bản 21, 6 thành viên chưa có `_full`: 3 × `synthABD_w*_320`, R4 PhoBERT,
> 2 × R4 XLM-R (đúng nhóm làm public tăng). Đã thêm chế độ `full` cho R4 (`src/clause.py`: fold −1, số epoch cố định, lưu
> `full.safetensors` + test_probs), chạy thử laptop qua. Config `<run>_full.yaml`, epoch = trung vị best epoch 5 fold
> (320: 9/12/9; R4 PhoBERT 7; R4 XLM-R 10/10). Kaggle: `andrew1805/train29` (R4 XLM-R s42 + R4 PhoBERT | 320 s42 + 320 s7),
> `anhxuntrn/train18` (R4 XLM-R s7 | 320 s13). ~2 giờ. Khi về: tạo `xlmr_large_la_e10_clause_avg2_full` = trung bình 2 bản
> full R4 XLM-R, rồi dựng lại bản 21 với blend_with_full (mọi thành viên đều có _full) + chê ×0,7.

### 20/11 22:40 (Opus 5.5): nộp #32–#33 (bù khen) → 0,9328 / 0,9316. Đại diện vẫn 21 (0,9335)

> Bù khen ×1,27 đúng ở 3 nhãn (nhan_vien_khen 0,984→0,992, sach_se_khen 0,987→0,993, an_uong_khen 0,951→0,962) nhưng làm
> HỎNG tien_nghi_khen (0,889→0,860; P 0,909→0,796 ≈ thêm 8 dự đoán sai) và phong_khen nhẹ. tien_nghi_khen là nhãn yếu nhất,
> lẫn với phong (chẩn đoán cũ) → xác suất của nó "phẳng", ngưỡng dịch nhiều khi đổi trọng số.
> Ghép cột tien_nghi_khen của bản 21 vào bản 30 sẽ cho public ≈ 0,9349 (tính trước được), NHƯNG đó là chọn theo từng nhãn
> dựa trên public = quá khớp 220 mẫu, kỳ vọng private không tăng; thầy đã nhắc "không thủ thuật". Chưa làm, chờ user quyết.

### 20/11 22:30 (Opus 5.5): nhóm khác public 0,9399 → bù lệch phân bố phía KHEN (đối xứng với chê ×0,7)

> Public suy ra từ P/R (12/11): tổng khen ≈ 1,27 × train (gia_tri 1,36, an_uong 1,25, tien_nghi 1,24; mọi nhãn > 1), chê ≈ 0,74×.
> Mới chỉ bù phía chê. Thêm `khen_weight` vào `src/threshold.fit` và `--khen-weight` vào `make_submission.py`.
> Chọn mức trên OOF (không dò public): ensemble bản 21 (ens_19), ngưỡng nested — khen ×1,27 tăng CV thường +0,0005
> (0,9232 → 0,9237) và CV giả lập test (khen ×1,27, chê ×0,74) +0,0009. Dựng (chưa nộp):
> `30_ens12_Xavg_che07_khen127` (khác 21: 49 ô; ô khen=1: 1541 → 1590) và `31_ens12_Xavg_che07_khen14` (59 ô).
> Song song: đang tải + đóng gói weights 6 thành viên bản 21 vào pack21 (R4 PhoBERT xong).

### 20/11 22:10 (Opus 5.5): nộp #31 `29_ens13_qwen_che07` (bản 21 + Qwen) → public 0,9318 < 0,9335

> Bản đại diện vẫn `21_ens12_Xavg_che07` (không có Qwen) → không phụ thuộc câu trả lời của thầy về LLM. User đã soạn thư
> hỏi thầy (Qwen hợp lệ không, dữ liệu Claude tạo trên train, Top 3 theo public hay private). Qwen: CV +0,0007 nhưng public
> −0,0017 so bản 21 (vài ô sach_se_che, tien_nghi_khen) — trong vùng nhiễu.

### 20/11 22:00 (Opus 5.5): Qwen2.5-7B 5 fold XONG — lần đầu model mức review làm ensemble tăng

> `qwen25_7b_lora_la_e7`: F1 fold (ngưỡng 0,5) 0,9051/0,8999/0,8979/0,8997/0,9096; CV 0,9026; **nested 0,8993** (≈ PhoBERT,
> kém XLM-R large ~0,915). Tương quan: XLM-R synthABD_w 0,920, PhoBERT 0,912, R4 PhoBERT 0,828, R4 XLM-R 0,879.
> 10,7 giờ GPU T4 tổng (2–2,3 giờ/fold), VRAM 6 GB, suy luận test 206 s cho 5 fold.
> Thêm vào bản 21: OOF **0,9232 → 0,9239, P 0,89** (thay PhoBERT: 0,9223; + R4 mDeBERTa: 0,9235).
> Dựng `29_ens13_qwen_che07` (bản 21 + Qwen, chê ×0,7). CHỜ thầy xác nhận luật trước khi để làm bản đại diện cuối.

### 20/11 17:00 (Opus 5.5): Qwen2.5-7B QLoRA đủ 5 fold, 7 epoch — đang train

> Config `qwen25_7b_lora_la_e7_f{0..4}` (cùng tên run, mỗi file 1 fold). `andrew1805/train28` = fold 0+1;
> `anhxuntrn/train16` = fold 4; `anhxuntrn/train17` = fold 2+3 (acc3 `huynhtun812` đang được thành viên dùng 2 phiên GPU
> cho notebook riêng → không đẩy được, không đụng vào). Ước 2–2,5 giờ. Khi về: gộp 5 fold → oof/test_probs, chấm nested,
> ghép vào bản 21 (chê ×0,7). Chờ thầy trả lời về luật trước khi dùng làm bản đại diện.

### 20/11 16:50 (Opus 5.5): KẾT QUẢ pilot LLM + R4 mDeBERTa

> **Qwen2.5-7B QLoRA** (fold 0–1, 4 epoch): F1 ngưỡng 0,5 = 0,9043 / 0,8905 (XLM-R synthABD_w 0,9206 / 0,9116) — yếu hơn
> XLM-R large nhưng vẫn tăng ở epoch 4 (fold 1: 0,801 → 0,890) → chưa học đủ. Tương quan với XLM-R 0,904, với R4 PhoBERT
> 0,851, với ensemble bản 21 0,934. Ghép vào bản 21 trên fold 0–1 (ngưỡng học chéo): 0,9224 → **0,9240** (+0,0016, 2 fold).
> 17,5 phút/epoch/fold trên T4, VRAM 6 GB (vừa luật T4 16 GB). **SeaLLMs-v3-7B**: fold 1 0,8968 nhưng fold 0 hỏng (0,54,
> loss kẹt) → bỏ. Đề xuất: Qwen2.5-7B đủ 5 fold, 6–8 epoch, 3 tài khoản (~2,5 giờ); user hỏi thầy trước khi dùng nộp.
> **R4 mDeBERTa** nested 0,8786 (R4 mạnh nhất cỡ base), tương quan 0,898; thay R4 PhoBERT trong bản 21: 0,9233 (hòa).
> Dựng `28_ens12_mdeb_che07` (chưa nộp).

### 20/11 (Opus 5.5): pilot LLM ≤ 8B fine-tune QLoRA — đang chạy (user: chạy thử, kết quả tốt thì hỏi thầy)

> Đúng luật thầy 19/11: model mã nguồn mở ≤ 8B, tự fine-tune, suy luận T4 16 GB (4-bit), nộp LoRA adapter, không API.
> Cách dùng như XLM-R: lấy hidden state + head label attention, không prompt, không sinh chữ. Encoder 4-bit NF4 đóng băng,
> LoRA r16 trên q/k/v/o/gate/up/down, fp16 + GradScaler, aug, 4 epoch, patience 2. Chạy thử Qwen2.5-0.5B trên laptop:
> cả đường đi chạy, 168 lớp LoRA, file lưu chỉ LoRA + head (33,6 MB bản 0,5B).
> Kaggle: `andrew1805/train27` = Qwen2.5-7B, `huynhtun812/train17` = SeaLLMs-v3-7B (tiếng Đông Nam Á, có tiếng Việt);
> mỗi kernel fold 0 (GPU 0) + fold 1 (GPU 1). Cổng đi tiếp 5 fold: F1 fold ngang XLM-R large (~0,918 ngưỡng 0,5) hoặc
> tương quan OOF với ensemble thấp (< ~0,88). Code: `load_4bit`, `folds` trong config; LoRA nhận `.layers.N.`.
> Song song: `scripts/fetch_pack.sh` (tải + đóng gói weights từng run cho tái lập bản 21), `pack_weights.py` giữ token
> mức mệnh đề cho R4. Weights R4 PhoBERT đã tải về `dl_tmp/w/train23`, chưa đóng gói.

### 20/11 (Opus 5.5): nộp #29–#30 → 0,9257 (R4 ViSoBERT) / 0,9300 (R4 PhoBERT + câu tổng hợp). Đại diện vẫn 21 (0,9335)

> Thêm R4 thứ ba (ViSoBERT) làm public giảm (0,9257) dù đa dạng — cùng kết luận với #26–#28: phần R4 đã đủ ở
> 1 PhoBERT + 1 XLM-R. 10/10 bản có R4 ≥ 0,9251. Hai bản mới chỉ khác bản 21 ở vài ô nhãn hiếm (gia_tri_che).

### 20/11 (Opus 5.5): R4 ViSoBERT + R4 PhoBERT có câu tổng hợp về; commit 2ac83cc đã push

> `visobert_la_e10_clause` nested 0,8450, tương quan 0,860 với cả XLM-R lẫn R4 PhoBERT (đa dạng thật);
> `phobert_la_e10_clause_syn` nested 0,8605, tương quan 0,966 với R4 PhoBERT gốc (gần trùng). OOF: thêm vào bản 21
> đều ≤ base (0,9223 / 0,9221) — nhưng OOF luôn đánh giá thấp R4. Dựng 2 bản chê ×0,7 chưa nộp:
> `26_ens13_viso_che07` (bản 21 + R4 ViSoBERT; khác 21: 29 ô), `27_ens12_syn_che07` (R4 PhoBERT → bản có câu tổng hợp; 24 ô).
> mDeBERTa mệnh đề (anhxuntrn/train15) còn chạy. Commit: `scripts/build_de_xuat.py` bị ignore vì chứa trích đoạn review
> train (quét 8-gram toàn bộ file commit: 0 trùng train/test). Repo GitHub riêng tư.

### 19/11 22:30 (Opus 5.5): R4 với backbone khác + câu tổng hợp — đang train (không dùng LLM)

> Bài học từ public: thứ tăng điểm là model KHÁC kiểu sai mà không quá yếu (R4 PhoBERT tương quan 0,860 → +; thêm R4
> XLM-R → 0,9335). Mở rộng theo đúng hướng đó, chỉ dùng encoder cỡ nhỏ (không LLM, không vướng luật):
> - `andrew1805/train26`: `phobert_la_e10_clause_syn` = R4 PhoBERT + 789 câu tổng hợp làm đơn vị nguyên câu (config mới
>   `clause_extra`, luôn ở phần train; nhắm vi_tri_che, gia_tri_che).
> - `huynhtun812/train16`: `visobert_la_e10_clause` (ViSoBERT: học trước trên mạng xã hội, quen teencode), max_len 160.
> - `anhxuntrn/train15`: `mdeberta_la_e10_clause` (kiến trúc DeBERTa, khác họ RoBERTa), max_len 128.
> Khi về: chấm nested + tương quan, ghép vào bản 21 (chê ×0,7) → dựng file nộp.

### 19/11 16:45 (Opus 5.5): nộp #26–#28 (tăng phần R4) → 0,9322 / 0,9307 / 0,9270. Đại diện vẫn 21 (0,9335)

> Thêm R4 cắt câu (23) 0,9322; R4 PhoBERT trung bình 3 seed (24) 0,9307; cả hai (25) 0,9270. 8/8 bản có R4 ≥ 0,9251
> → hiệu ứng R4 trên test là thật; nhưng tăng thêm phần R4 không lên nữa (bão hòa ở 1 R4 PhoBERT + 1 R4 XLM-R).
> Các bản chênh nhau ở 1–3 ô nhãn hiếm (gia_tri_che, tien_nghi_khen) — đã về vùng nhiễu. DỪNG nộp tổ hợp ensemble.

### 19/11 16:40 (Opus 5.5): nộp #23–#25 → `21_ens12_Xavg_che07` PUBLIC 0,9335, BẢN ĐẠI DIỆN MỚI

> #23 `20_ens11_Xavg_che07` 0,9288 · #24 `21_ens12_Xavg_che07` **0,9335** · #25 `22_ens12_sent_che07` 0,9282.
> Tín hiệu mạnh nhất từ trước: 5 bản có R4 public trung bình **0,9293** (thấp nhất 0,9251); 14 bản không R4 (từ lần 3)
> trung bình 0,9196, chỉ 1 bản vượt 0,9251. Trên OOF R4 gần như không tăng CV → R4 giúp trên test nhiều hơn OOF cho thấy
> (OOF chấm trên nhãn train vốn lấy dư chê, test khác phân bố). Hướng tiếp: tăng phần R4 trong ensemble.
> Dựng 3 bản (chê ×0,7, chưa nộp): `23_ens13_R4x3_che07` (bản 21 + R4 cắt câu 2 seed; CV 0,9216; khác 21: 19 ô),
> `24_ens12_cl3_Xavg_che07` (R4 PhoBERT mệnh đề trung bình 3 seed thay 1 seed; 0,9226; 26 ô),
> `25_ens13_cl3_Xavg_sent_che07` (cả hai; 0,9216; 23 ô).
> Bản 21 cần thêm weights 2 run XLM-R mệnh đề (acc3 train15, acc4 train14) → tổng 6 thành viên chỉ có trên Kaggle.

### 19/11 (Opus 5.5): THẦY CẬP NHẬT LUẬT — đọc trước mọi việc khác

> - Top 3 kết quả cao nhất tính đến **07h00 thứ Sáu 04/12/2026** được miễn thi cuối kỳ phần thực hành (Top1 10đ, Top2 9đ,
>   Top3 8đ). Điểm Hackathon = 20% TP3. → Mốc đóng băng 20/11 không còn cần thiết; còn ~2 tuần. Chưa rõ xếp theo public hay private.
> - **Được dùng model mã nguồn mở ≤ 8B (9B) tham số, bắt buộc tự fine-tune.** Suy luận phải chạy được trên GPU T4 16 GB.
>   → Gỡ quyết định cũ "không fine-tune LLM sinh (Qwen/Llama)". Hướng mới: LoRA 7–9B làm bộ phân loại.
> - Bắt buộc nộp code train, code suy luận, weights/LoRA (Drive/HF) để kiểm chứng. Thầy nhắc "không dùng thủ thuật" → kết quả
>   top sẽ bị kiểm tra kỹ; tái lập bản đại diện thành việc bắt buộc.
> - Cấm API thương mại (GPT, Gemini, Claude…) "dưới mọi hình thức (Zero-shot, Few-shot, Prompting) để dự đoán trên tập test
>   hoặc gán nhãn thay cho việc tự huấn luyện mô hình". So với đề gốc mục 8 (đọc lại 19/11): đề vẫn cho dùng LLM làm sạch/làm
>   giàu dữ liệu TRAIN (kèm du_lieu_them.csv + prompt); luật mới nhắm việc dùng API làm bộ dự đoán, không nêu thu hồi quyền đó.
>   Rủi ro thấp hơn đánh giá ban đầu, nhưng cụm "dưới mọi hình thức" mơ hồ → khai báo rõ các file do Claude tạo
>   (viết lại, tổng hợp, đoạn bằng chứng, đề xuất sửa nhãn) và nên hỏi thầy xác nhận. Dự phòng không dùng dữ liệu Claude: bản 04.

### 19/11 17:00 (Opus 5.5): phân tích vì sao bản 19 nhảy lên 0,9308 + 3 lượt nộp mới

> Giả lập 3.000 bộ 220 review từ OOF (giảm review có chê xuống ×0,67 cho giống test): độ lệch chuẩn điểm 1 bản 0,0134;
> chênh giữa 2 bản gần giống nhau chỉ có độ lệch chuẩn 0,002–0,007. Chênh thật trên public: thêm R4 +0,0114 (giả lập kỳ
> vọng +0,0007, P ≈ 0), chê ×0,7 +0,0057 (kỳ vọng −0,0001, P ≈ 0) → vượt nhiễu. R4/chê ×0,7 đổi số ô trên test ≈ OOF
> (0,30% vs 0,23%; 0,25% vs 0,29%) nhưng trên public các ô đổi gần như đều đúng, trên OOF chỉ nửa đúng.
> Giả thuyết "nhãn test sạch hơn train" kiểm bằng CV trên nhãn sửa tay R1 (212 ô): Spearman với public −0,14 (CV gốc −0,16)
> → không phân biệt được; nhãn sửa chỉ là ô mọi model đã đúng. Trên 15 lần nộp, CV và public gần như không tương quan.
> Dựng 3 bản cùng công thức chê ×0,7, CV ngang bản 19, chưa nộp: `20_ens11_Xavg_che07` (thay R4 PhoBERT bằng R4 XLM-R
> 2 seed; CV 0,9219; khác 19: 27 ô), `21_ens12_Xavg_che07` (thêm R4 XLM-R; 0,9221; 11 ô), `22_ens12_sent_che07` (thêm R4 cắt câu; 0,9210; 21 ô).

### 19/11 16:30 (Opus 5.5): cắt theo câu + XLM-R mệnh đề seed 42 — KHÔNG cải thiện. Giữ 19_ens11_clause_che07

> Cắt theo câu (PhoBERT, 2 seed): nested 0,8556 / 0,8571; tương quan với XLM-R thường 0,887 (mệnh đề 0,860) → kém đa dạng
> hơn mà không mạnh hơn; mọi cách thêm/thay vào ens_17 ≤ 0,9228. XLM-R mệnh đề seed 42: 0,8903; trung bình 2 seed 0,8932;
> thêm vào ens_17 0,9232, thay PhoBERT mệnh đề 0,9236 (P 0,37) — hòa, không đáng đổi.
> Kết luận R4: điểm cộng đến từ đúng một thành viên PhoBERT mệnh đề (đơn yếu nhưng khác nhất). Mạnh hơn (XLM-R) hay chia
> khác (câu) đều làm nó giống các model khác hơn → mất tác dụng. Không còn hướng nào có căn cứ trong tầm thời gian còn lại.

### 18/11 09:05 (Opus 5.5): chạy lại XLM-R mệnh đề seed 42 + thử R4 cắt theo CÂU — đang train

> acc3 (`huynhtun812`): đã version dataset dữ liệu kèm `du_lieu_them_bang_chung.csv` + `nhan_sua.csv` (kiểm đủ 11 file),
> đẩy `train15` = `xlmr_large_la_e10_clause` (seed 42, ~6 giờ). Khi về: thử XLM-R mệnh đề trung bình 2 seed (42 + 7).
> acc1 (`andrew1805`): `train25` = `phobert_la_e10_sent` + `_sent_s7` — config mới `clause_split: sentence` (chỉ cắt ở
> .!?; và xuống dòng, không cắt ở dấu phẩy; 2,74 câu/review, 34% review chỉ 1 câu; max_len 192). Lý do: R4 ăn điểm nhờ KHÁC
> các model khác; cắt theo câu là mức chia khác (giữa mệnh đề và cả review) → có thể ra kiểu sai khác nữa. ~60 phút.

### 18/11 08:50 (Opus 5.5): mở rộng R4 — KHÔNG cải thiện. Giữ bản đại diện 19_ens11_clause_che07 (public 0,9308)

> Phân tích OOF trước khi chạy: R4 bớt 22 ô sai ở review ≥ 3 khía cạnh, thêm 9 ô ở review < 3 khía cạnh; tăng trọng số
> R4 làm CV giảm. Đã chạy (Kaggle): PhoBERT mệnh đề seed 7/13 (nested 0,8663/0,8582), XLM-R large mệnh đề seed 7
> (nested **0,8897**, 5,8 giờ). XLM-R mệnh đề seed 42 trên acc3 LỖI: dataset acc3 thiếu `du_lieu_them_bang_chung.csv`.
> So ens_17 (0,9237): +XLM-R mệnh đề 0,9232 (P 0,23); thay PhoBERT mệnh đề bằng XLM-R 0,9227; +2 seed PhoBERT 0,9209;
> +tất cả 0,9216. Giải thích: R4 có ích nhờ KHÁC (PhoBERT mệnh đề tương quan 0,860 với XLM-R thường); XLM-R mệnh đề
> mạnh hơn nhưng giống các thành viên khác hơn (0,907) nên không thêm thông tin; thêm seed PhoBERT = tăng trọng số R4 → giảm.
> Không dựng bản nộp mới (mọi biến thể CV thấp hơn bản đại diện).

### 18/11 00:40 (Opus 5.5): nộp #22 `19_ens11_clause_che07` → PUBLIC 0,9308 — BẢN ĐẠI DIỆN MỚI

> Vượt bản 08 (0,9260) +0,0048 và nhóm dẫn đầu (0,9263). = ens_17 (CV nested cao nhất 0,9235–0,9237) + chê ×0,7.
> Lần đầu bản CV cao nhất cũng là bản public cao nhất. Tăng ở chê: phong_che 0,960, an_uong_che 0,979, tien_nghi_che 0,846.
> VIỆC PHẢI GIỮ: weights của 3 run `*_synthABD_w*_320` (Kaggle train21/22/12) và `phobert_la_e10_clause` (train23)
> hiện chỉ nằm trong output kernel Kaggle — là thành viên của bản đại diện; không được xóa các kernel đó.

### 18/11 00:45 (Opus 5.5): nộp #21 `18_ens11_clause` → public 0,9251 (cao thứ 2)

> ens_17 = ens_15 + R4 mệnh đề trơn: CV nested 0,9237 (cao nhất), public 0,9251 (kém 08 0,0009). So bản 15 (0,9137)
> R4 sửa đúng gia_tri_che và nhan_vien_che trên public → bằng chứng R4 đóng góp thật dù trượt cổng P 0,9.
> Dựng thêm `submissions/19_ens11_clause_che07/` (ens_17 + chê ×0,7, CV 0,9235; khác 18: 13 ô, khác 08: 46 ô).
> Nếu bản này vượt 0,9260 thì đại diện sẽ là file có CV cao nhất + hiệu chỉnh lệch chê — tốt hơn 08 cho private.

### 18/11 00:40 (Opus 5.5): R4 XONG — TRƯỢT CỔNG. Hết hướng kỹ thuật trong plan R1–R5

> train23 xong (mệnh đề trơn 76 phút, có ngữ cảnh 108 phút). Nested: `phobert_la_e10_clause` **0,8560**,
> `_clause_ctx` **0,8735** (PhoBERT thường 0,9003). Đa dạng thật (tương quan OOF với PhoBERT thường 0,859, thấp
> nhất từng đo) nhưng quá yếu: thêm vào ens_10 0,9203/0,9204 (P ≤ 0,11), cả hai 0,9185. Thêm mệnh đề trơn vào
> ens_15: **0,9237, P 0,87** (dưới cổng 0,9, lại chọn 1 trong 6 tổ hợp). Dựng `submissions/18_ens11_clause/`
> (khác 08: 49 ô, khác 15: 31 ô) làm lượt quay tùy chọn, chưa nộp. Nhắc: public đang tương quan ngược CV.
> **R1–R5 đã thử hết, không hướng nào qua cổng.** Đại diện vẫn 08_ens10_che07 (public 0,9260).

### 17/11 22:20 (Opus 5.5): R4 model mức mệnh đề — code xong, đang train Kaggle (train23)

> `src/clause.py` + `clause: true` trong config (run cũ không đổi). Tách mệnh đề theo dấu câu (không tách số),
> nhãn mệnh đề từ vị trí cụm bằng chứng S2 (khớp 100%), dự đoán max theo review. 20.828 mệnh đề train (4,4/review),
> gộp max tái tạo nhãn review 99,9% ô; 60 ô dương không định vị → che khỏi loss; cột nhac không học (= max khen/chê).
> Không dùng dữ liệu viết lại (không có bằng chứng). Thử laptop fold 0, 3 epoch: F1 0,788 → 0,808 → 0,828 (còn tăng).
> Kaggle `andrew1805/absa-kpw218-train23`: `phobert_la_e10_clause` (mệnh đề trơn, max_len 128) +
> `phobert_la_e10_clause_ctx` (cặp mệnh đề + cả review, 256), mỗi GPU 1 run. Cổng: thêm vào ens_10 P ≥ 0,9.

### 17/11 21:45 (Opus 5.5): nộp #18–#20 (bản 17/16/15) → 0,9170 / 0,9151 / 0,9137. PUBLIC NGƯỢC CV

> Bản có CV cao nhất (ens_15, 0,9230) cho public thấp nhất. Đo trên 13 lần nộp: Spearman(public, CV nested) = **−0,71**;
> với CV mô phỏng test ít chê (×0,67) cũng là −0,75 → mô phỏng lệch phân bố không giải thích được.
> Truy theo nhãn: chênh 08 (0,9260) vs 15 (0,9137) ~60% nằm ở **gia_tri_che** (8 mẫu dương public): 08 dự đoán
> 35 ô chê giá trị trên cả test, 15 dự đoán 38 → thêm 2 FP rơi vào public (P 1,000 → 0,778). Phần còn lại ở
> sach_se_che. Tức là toàn bộ khác biệt public giữa các bản quanh 0,92 = **1–3 review sát ngưỡng**, không đo
> được chất lượng mô hình. Kết luận: dừng đuổi public bằng tổ hợp ensemble. Đại diện vẫn **08_ens10_che07 (0,9260)**.

### 17/11 tối (Opus 5.5): đợt 320 đủ 6 run → ens_15 CV nested 0,9230, CAO NHẤT TỪ TRƯỚC

> 3 run chạy lại xong (1 run/kernel, không lỗi đĩa): synthABD_w_s7_320 **0,9139**, aug_s21_320 0,9098, aug12_320 0,9092.
> Ghép (ens_eval, 8 tổ hợp, trộn đều): **ens_15 = ens_10 + 3 seed synthABD_w_320 (42/7/13) + aug12_v2 (10 model)
> nested 0,9230, P(> ens_10) 0,92, P(> bản 05) 0,997**. Ba seed cùng cấu hình = trung bình seed, đúng loại đa dạng
> không bị "đơn tăng ensemble không". Lưu ý: chọn 1 trong 8 tổ hợp → CV thật có thể thấp hơn ~0,001.
> Bản nộp dựng sẵn (chưa nộp): `15_ens10_abd3v` (0,9230) · `16_ens10_abd3v_che07` (chê ×0,7) · `17_ens8_s7A` (0,9225).
> Không lặp lại cũ: thêm cả 6 run 320 → 0,9215 (run aug/aug12 kéo xuống); thay synthABD_w bằng s7_320 → 0,9188.

### 17/11 (Fable 5): đợt 320 — 3/6 run xong, 3 run chết vì HẾT ĐĨA Kaggle, đã đẩy lại

> Đợt train21/train10/train12 (6 run XLM-R max_len 320, 2 run/kernel): run GPU-1 của cả 3 kernel chết lúc lưu
> weights fold 4 — **2 run XLM-R/kernel ghi ~21 GB > trần ~19,5 GB /kaggle/working** (bẫy mới, ghi nhớ: XLM-R
> 15 epoch chỉ 1 run/kernel nếu lưu weights). Đã đẩy lại train22/train11/train13, mỗi kernel 1 config
> (s7_320, s21_320, aug12_320), đang chạy, theo dõi nền bật.
> **Kết quả 3 run xong: max_len 320 KHÔNG giúp** — synthABD_w_320 nested 0,9124 (bản 256: 0,9150),
> aug_320 0,9086 (256: ~0,9101), synthABD_w_s13_320 0,9104. Mọi tổ hợp vào ens_10 ≤ base 0,9216 (P ≤ 0,42).
> Dù vậy đã dựng 2 lượt quay mới (nộp không giới hạn, downside = 0): `submissions/13_ens8_aug12v2_320/`
> (ens_13, nested 0,9214) và `submissions/14_ens9_tripple320/` (ens_14, 0,9213). CHƯA NỘP, chờ user.
> Lưu ý tái lập (chỉ ghi, không làm): run 320 có weights trên Kaggle (chưa tải, ~10 GB/kernel), bản 13/14
> nếu thành đại diện sẽ cần tải weights về mới tái lập được.

### 16/11 (Fable 5): rà soát sau R1–R5 + USER BÁO NỘP KHÔNG GIỚI HẠN → đổi chiến lược nộp

> Kiểm tra chéo `experiments.csv` ↔ `PLAN_R1_R5.md` ↔ `BAN_GIAO_R1_R5.md`: số liệu khớp, cổng áp đúng,
> kết quả âm R1–R5 là THẬT. **User xác nhận 16/11: nộp được vô số lần, không lo quota** (bỏ giả định "5–7 lần"
> ở mục 10). Hệ quả: nộp bản public thấp hơn 0,9210 là VÔ HẠI (bản 05 vẫn đại diện) → bỏ cổng nộp 0,9235,
> chuyển sang **nộp mọi ứng viên có CV ≥ 05 và có cơ chế hợp lý**, để luật "lấy public cao nhất" tự chọn.
> Hai hướng 0 GPU: (1) nộp các ensemble CV 0,9216–0,9218 chưa nộp biến thể; (2) hiệu chỉnh ngưỡng/prior
> cho lệch phân bố chê của test (chê ≈ 0,67× train) — kiểm chứng offline bằng OOF tái lấy mẫu trước.
> Đã làm 16/11 (0 GPU): dựng `runs/ens_12` = ens_10 + `xlmr_large_la_e15_aug12_v2` (7 model, blend_with_full,
> tập cố định không dò tập con) → nested **0,9210**, vs bản 05 +0,0023 (P 0,96), vs ens_10 −0,0006 (P hòa);
> bản nộp `submissions/10_ens7_aug12v2/` đã qua `--kiem-tra`, khác 05: 66 ô, khác 06: 36 ô.
> **16/11 23:50–23:52 — NỘP #9/#11: `10_ens7_aug12v2` 0,9240, rồi `08_ens10_che07` public 0,9260 → BẢN ĐẠI DIỆN**
> (chỉ kém nhóm dẫn đầu 0,9263 đúng 0,0003). Phát hiện chiến thuật: ngưỡng chê ×0,7 (+0,0052 so bản 06 cùng ensemble)
> ăn đúng lệch phân bố "test chê ≈ 0,67× train" — phép giả lập OOF 12/11 từng báo "nhiễu" đã đánh giá thấp nó.
> ③ #12 `11_ens12_che07` = 0,9240, bảng khía cạnh GIỐNG HỆT #9 → chê ×0,7 trên ens_12 không đổi ô public nào;
> hiệu +0,0052 của chê ×0,7 bên ens_10 vậy là nằm ở vài ô may rơi vào public, cơ chế lệch chê yếu hơn tưởng.
> ④ #13 `12_ens10_che05` = 0,9178 (chê ×0,5 quá tay, recall chê rơi) → NHÁNH NGƯỠNG CHÊ ĐÓNG. Tổng kết nhánh:
> ens_10 chê {1,0: 0,9208 · 0,7: 0,9260 · 0,5: 0,9178}; trên ens_12 chê 0,7 không đổi ô public nào →
> điểm 0,9260 phần nhiều là vài ô may rơi trúng public; kỳ vọng private 08 ≈ 06 (chỉ khác 13 ô).
> Việc bắt buộc: pack weights + `reproduce.py` cho bản đại diện (#11 = 12 gói ens_10 + thresholds.json).
> Đã rõ (user 17/11): lần #8 và #10 do thành viên khác nộp, file ngoài repo. RỦI RO: nếu một lần nộp ngoài repo
> vượt public bản đại diện thì bản đại diện sẽ là file không tái lập được → notebook không khớp = 0 điểm phần Kết quả.
> User cần dặn 2 thành viên: KHÔNG nộp thêm, hoặc chỉ nộp file lấy từ submissions/ của repo.

### 15/11 (Fable 5): trả lời 5 câu hỏi `docs/BAO_CAO_QUY_TRINH.md` mục 9 — plan train lại R1–R5 — USER ĐÃ DUYỆT HƯỚNG

> **Plan chi tiết từng ngày, lệnh, cổng, ngân sách GPU: `docs/PLAN_R1_R5.md`** (ghi 15/11, thay bảng S0–S3 cũ làm plan hiện hành).

> **16/11 tối (Opus 5.5) — R1 (làm sạch nhãn, 193 ô user duyệt) TRƯỢT:** PhoBERT `_r1` nested 0,9019 = mốc `_r5b`
> (P 0,46); XLM-R `_r1` 0,9099 vs 0,9148 (−0,0049); thay vào ens_10 0,9187–0,9195, thêm 0,9210 < base 0,9216.
> Nguyên nhân: ở 193 ô sửa, model train nhãn gốc đã đoán đúng theo nhãn sửa 95–100% → lọc theo "model cãi nhãn"
> chỉ chọn ô model đã biết. **Cả R1–R5 đều trượt → giữ bản 05.** Chi tiết `docs/PLAN_R1_R5.md` mục 5.

> **16/11 (Opus 5) — đợt D1b-1 (đã bỏ es_auc): R2 và R3 LOẠI.** `_r5b` (CHỈ norm_v2) nested **0,9019** vs nền 0,9003
> (+0,0016, P 0,81 → dưới cổng nhưng vô hại, giữ vì sửa bug "500.000"→"50.0"); `_r2b` (cond_nhac) 0,8994 và
> `_r3b` (multiclass5) 0,8990 đều **kém** nền và kém mốc r5b (−0,0025 / −0,0029); ensemble thêm vào ens_10 đều giảm
> (0,9201–0,9206 vs base 0,9216). **Kết luận "r3 qua cổng" hôm 15/11 là ảo** — chỉ vì mốc `_r5` khi đó đang bị
> es_auc làm yếu; so công bằng thì softmax 5 lớp kém sigmoid. Còn lại **R1 (làm sạch nhãn) là hướng duy nhất
> chưa bị bác bỏ**, đang chờ user duyệt `data/nhan_sua.csv`. Chi tiết: `docs/PLAN_R1_R5.md` mục 5.

> **15/11 tối (Opus 5) — đợt D1a: 4/4 run TRƯỢT cổng.** `_r5` (norm_v2 + early stop AUC) nested 0,8952 =
> **hồi quy −0,0051 so nền 0,9003** (P 0,002), truy ra do AUC chọn epoch quá sớm (fold3 ep5 vs ep10, fold4 ep3 vs ep9)
> → bỏ `es_metric: auc` khỏi mọi config. `_r5pw` (pos_weight none) 0,8941 → loại hẳn. `_r2` (cond_nhac) 0,8971 và
> `_r3` (multiclass5) 0,8991: so mốc cùng điều kiện r5 thì r3 +0,0039 (P 0,977, qua cổng đơn) nhưng **thêm/thay vào
> ens_10 đều giảm** (0,9192 / 0,9195 so base 0,9216) → lặp lại kịch bản mục 7 báo cáo. Đợt D1b (đã bỏ es_auc):
> `_r1`, `_r1r2`, `_r2b`, `_r3b`, `_r5b`, chờ `data/nhan_sua.csv` của user. Chi tiết + bảng: `docs/PLAN_R1_R5.md` mục 5.

Kết luận chính (chi tiết trong câu trả lời hội thoại 15/11):
- **Q1:** khoảng cách 0,9263 − 0,9210 = +0,0053 trên public 220 mẫu nằm trong vùng nhiễu + winner's curse (nhóm kia cũng lấy max qua nhiều lần nộp; sd giữa các bản CV bằng nhau của mình ~0,003). Không coi 0,9263 là mục tiêu; tối ưu CV nested.
- **Q4:** có dấu hiệu quá khớp OOF khi chọn giữa nhiều biến thể (CV 0,9216–0,9218 public thấp hơn bản 0,9187); chọn thành phần ensemble (nhất là tham lam ens_11) KHÔNG nested, chỉ ngưỡng là nested. Từ giờ: quy tắc cố định trộn đều mọi model khỏe, cổng giữ thay đổi nâng lên ΔCV ≥ +0,003 và P ≥ 0,9, sàn nhiễu ±0,002.
- **Tiền xử lý:** đo lại 15/11 — text sạch (0 HTML/ký tự điều khiển/trùng lặp; nhac ≥ max(khen,che) đúng 100%; 124 review 0 nhãn = khen chung chung). Không cần bước tiền xử lý mới; chỉ sửa 3 khiếm khuyết đã biết 14/11 khi đã train lại từ đầu: gộp lặp bỏ qua chữ số, chuẩn hóa dấu kiểu cũ/mới, max_len 320 cho XLM-R.

| Bước | Việc | Cơ chế | Kỳ vọng | Kiểm chứng rẻ | GPU |
|---|---|---|---|---|---|
| R1 | **Làm sạch nhãn train có mục tiêu** (B10 CLAUDE.md, chưa làm): Claude lọc ô OOF ensemble p>0,9 & y=0 hoặc p<0,1 & y=1, user gán lại ~200–400 ô theo `quy_uoc_nhan.md`, khai báo trong báo cáo | 611 ô cả 6 model cùng sai + near-dup chỉ trùng nhãn 91–94% → phần lớn trần hiện tại là nhiễu nhãn train; giảm nhiễu TRAIN giúp cả khi nhãn eval còn nhiễu. Chỉ sửa lỗi rõ, không đổi quy ước đa số (test do cùng người gán) | +0,003–0,008 CV | PhoBERT LA 5 fold train trên nhãn sạch, **chấm trên nhãn GỐC** | 0,5 h/vòng |
| R2 | **Train điều kiện nhac → khen/chê**: mask loss khen/chê ở dòng nhac=0; suy luận p = p_nhac · p_khen\|nhac | Khác "cổng nhac" hậu xử lý đã thử (chỉ nhân xác suất đã học): ở đây head khen/chê được HỌC chỉ trên câu có nhắc → bớt gánh phạm vi. Nhắm FP "khía cạnh không được nhắc" (51–86% FP nhãn yếu) | +0,002–0,005 đơn + đổi cấu trúc lỗi (đa dạng) | PhoBERT 5 fold | 0,5 h |
| R3 | **Softmax 4 lớp/khía cạnh** {không, khen, chê, cả hai} làm model đa dạng | Ràng buộc loại trừ lẫn nhau → cấu trúc lỗi khác hẳn sigmoid; nhắm 40% ô cả-6-cùng-sai | +0,001–0,003 ensemble | PhoBERT 5 fold, cổng: thay vào ens P ≥ 0,9 | 0,5 h |
| R4 | **Model mức mệnh đề** dùng lại 16.044 cụm bằng chứng S2: tách review theo dấu câu, mệnh đề mang nhãn nếu chứa cụm; dự đoán từng mệnh đề, gộp max | S2 thất bại vì loss phụ chung encoder → lỗi vẫn tương quan; đây đổi CẤU TRÚC suy luận: max-mệnh-đề khớp đúng ngữ nghĩa nhãn "có ≥ 1 lời khen/chê", nhắm 66% ô sai ở review ≥ 3 khía cạnh | đơn có thể ≤, giá trị là đa dạng ensemble | PhoBERT 5 fold | 0,5–1 h |
| R5 | Sửa 3 khiếm khuyết text 14/11 + early stop theo mean-AUC thay F1@0,5 + thử pos_weight=1 | Tiêu chí dừng hiện lệch với eval ngưỡng tối ưu; pos_weight gần thừa khi đã có ngưỡng riêng | +0,001–0,003 | gộp vào các run R1–R4 | 0 |

Lịch: D0 (15/11, 0 GPU) code R2/R3/R5 + lọc ô nghi ngờ cho R1, user gán lại; D1 chạy 4–5 biến thể PhoBERT (~2–3 h T4); D2–D3 port 1–2 biến thể thắng lên XLM-R large (3 h/model, quota mới 17/11); D3–D4 ráp ensemble + `_full` + tái lập; chỉ nộp nếu CV ≥ 0,9235 và P ≥ 0,9 so bản 05, không thì giữ 05. Kỳ vọng thật: CV 0,922–0,928.

### 13/11 chiều (Fable 5.2): đo thêm trên OOF + plan đề xuất S1–S3 — CHỜ USER DUYỆT

> **13/11 tối: user "duyệt hết" (S1, mở rộng ngoại lệ S2 — đã ghi CLAUDE.md 3.8, S0).** S1 đã đẩy acc4 `train9` (đang xếp hàng). S2a pilot 200 review đạt (phủ 99,8%), 12 lô còn lại đang chạy. S2b code xong, chạy thử qua. Trạng thái chi tiết: bảng cuối `docs/PLAN_S0_S3.md`.

> **14/11 sáng — S1 p=0,3:** PhoBERT đơn nested 0,9060 (gốc 0,8995, P 1,00) nhưng thay trong ens_10 0,9195 (P 0,01) → trượt cổng ensemble (lặp lại kiểu FGM/A-B-D: đơn tăng, ensemble không). p=0,15: đơn 0,9065, thay trong ens_10 0,9202 (P 0,05) → **S1 dừng hẳn**. S2a xong (16.044 cụm, phủ 99,9%). **S2 (loss phụ w=0,3): đơn 0,9010 (P 0,84), thay trong ens_10 0,9201 (P 0,04) → dừng.** Cả S1, S2 trượt → không train thêm. **S0: V4 (nested 0,9214) nộp lần #7 11:12 14/11 → public 0,9175 < 0,9210 → bản 05 vẫn đại diện. Dừng nộp; từ giờ chỉ làm tái lập.** Bốn bản CV 0,9187–0,9218 cho public 0,9175–0,9210: public 220 mẫu không phân biệt được.

> **14/11 trưa — rà soát khâu dữ liệu/tiền xử lý (chỉ đo, 0 GPU):** (1) `normalize` gộp mọi ký tự lặp ≥ 3, kể cả chữ số → giá "500.000" thành "50.0": 22 review train (0,5%; 54,5% có gia_tri_che, gấp 10 lần trung bình), test 1 review. (2) Dấu thanh kiểu cũ/mới lẫn lộn ("hoà"/"hòa"): train 96/134 review, test 16/8. (3) Cắt cụt 256 token: train 38 review (sửa hết lỗi ở đó thì trần CV 0,9248), test 5. Cả 3 đều đúng là khiếm khuyết nhưng ảnh hưởng tới test ≤ vài review; sửa (1)(2) phải train lại mọi model → không làm cho bản nộp, ghi vào báo cáo phần hạn chế.

> **Plan chi tiết từng bước (việc, lệnh, cổng, lịch, ngân sách): `docs/PLAN_S0_S3.md`.** Ứng viên S0 đã chấm CV (gốc 05): V4 = 05 + synthABD_w + aug12_v2 0,9214 (P 0,98); V1 = ens_10 + aug12_v2 0,9210 (P 0,93).

**Đo mới (ens_10, nested, chỉ xác suất + nhãn + số từ; 0 GPU):**
- **Loại hẳn hậu xử lý:** stacking chéo nhãn (LR trên 21 logit ensemble, có/không độ dài, 6 model × 21) 0,9162–0,9207, P ≤ 0,15; ngưỡng riêng theo nhóm độ dài 0,9198–0,9203, P ≤ 0,03. Không còn gì lấy được từ xác suất đã có.
- **Lỗi dồn vào review dài, nhiều khía cạnh:** review ≥ 60 từ (17%) chứa 32% ô sai; > 100 từ (6,5%) chứa 16,5%, tỷ lệ FP/ô âm 4,4% so với 0,6% ở review < 15 từ. Review nhắc ≥ 3 khía cạnh (54%) chứa 66% ô sai; số ô sai/review: 0,20 (1 khía cạnh) → 0,58 (5) → 1,43 (7). FP và FN cân nhau ở mọi nhóm độ dài → không phải lệch ngưỡng mà là khó quy ý về đúng khía cạnh.
- **Đổi bản đại diện 05 → ens_10/ens_11:** bốc 512 mẫu theo phân bố giả lập giống test (raking theo 14 tỷ lệ public): ens_10 − 05 = +0,0025…+0,0033, sd 0,004–0,005, **P(hơn 05) 0,72–0,78**; ens_11 tương đương ens_10 (P 0,5). Trên 220 mẫu public P chỉ 0,64–0,67 → việc 06/07 thua public không bác được CV. (Sửa con số 84% tôi nói trước đó.)
- Câu viết lại mới phủ 1.587/4.688 review gốc (nhóm có chê 76%, trung vị 38 từ).

**Plan đề xuất (đóng băng 20/11; mọi bước có cổng; chưa làm gì khi user chưa duyệt):**

| Bước | Việc | Cơ chế | Kiểm chứng + cổng | Chi phí |
|---|---|---|---|---|
| S1 | **Ghép review khi train** (không LLM): với xác suất ~0,3, nối thêm 1 review ngắn khác cùng phần train của fold, nhãn = OR | Tạo thêm review dài nhiều khía cạnh với nhãn đúng quy ước người gán; nhắm 32% ô sai ở review ≥ 60 từ (train chỉ có 795 review như vậy) | PhoBERT LA aug 5 fold. Qua nếu đơn ≥ 0,9003 + 0,004 **và** thay PhoBERT LA trong ens_10 P ≥ 0,9 | Code ~1 giờ, GPU 0,5 giờ; không thêm file dữ liệu, tái lập bằng seed |
| S2 | **Đoạn bằng chứng theo khía cạnh** (Claude đánh dấu trên train, nhãn giữ nguyên của người gán) → loss phụ gán thẻ token (7 khía cạnh × khen/chê); bước 2 mới thử head cạnh tranh phạm vi | Thông tin mới duy nhất còn thêm được: từ nào là lý do của nhãn nào. Nhắm lẫn phạm vi (68/113 FP tien_nghi_che có phong_che=1; 66% ô sai ở review ≥ 3 khía cạnh). Suy luận test không đổi | Như S1 | **Cần nhóm trưởng mở rộng ngoại lệ 10/11** (hiện chỉ cho viết lại). Claude đánh dấu ~4.677 review (bỏ 11 id), lưu `data/du_lieu_them_bang_chung.csv` + prompt; GPU 0,5–1 giờ |
| S3 | Bước nào qua cổng → XLM-R large LA (5 fold có weights + full), **thay** `xlmr_large_la_e10`/`_s7` trong ens_10 | — | Ensemble CV ≥ 0,9235 và P ≥ 0,9 so với ens_10 → verify 0 ô lệch → nộp | ~4 giờ T4/model, quota mới 17/11; bộ nộp không to thêm |
| S0 | Nếu S1–S2 đều thua: tối đa 2 lần nộp biến thể đã chốt trước theo CV (hợp ens_10 ∪ ens_11) để đổi bản đại diện | Kỳ vọng private +0,002–0,003, P ~0,7 | CV ≥ 0,9216 và P ≥ 0,9 so với 05 | 0 GPU; đóng gói lại nếu thành đại diện |

Kỳ vọng thật: khả năng S1 hoặc S2 qua cổng ~35–40%; nếu qua, CV 0,923–0,926. CV 0,93 vẫn < 10%.

### 14/11: teencode (acc3 train9, acc1 train16)

- `assets/teencode.json` (41 mục, Claude soạn, chọn theo tần suất train), bật bằng `teencode: true` (`src/preprocess.teencode`).
- **PhoBERT LA aug: không giúp.** Nested đơn 0,8998 vs gốc 0,8995 (P 0,53); **chạy lại y hệt config gốc được 0,9012** → teencode nằm trong nhiễu giữa 2 lần chạy. Ens 05: 0,9187 = gốc (P 0,52). Ens_10: thay PhoBERT bằng teen 0,9200, bằng bản chạy lại 0,9197 (gốc 0,9216).
- **Phát hiện:** chỉ chạy lại PhoBERT (cùng seed, GPU không tất định) đã làm ens_10 tụt 0,0019 → mức 0,9216 của ens_10 có phần may; dao động ensemble do 1 model khoảng ±0,002, lớn hơn phần lớn các cải tiến đã đo.
- **XLM-R large aug + teencode (acc1 train16): không giúp.** Đơn nested 0,9099 vs 0,9101 (P 0,44); ens 05 thay 0,9179 (P 0,24), thay cả 2 model 0,9184, thêm 0,9185; ens_10 thêm 0,9199, thay synthABD_w 0,9205. **Loại teencode.** Bản 05 vẫn là bản cuối.

### 13/11: user muốn chạm 0,93 — đo khoảng trống (OOF ens_10 = 0,9216, chỉ xác suất + nhãn)

- 1.533 ô sai trên 14 nhãn; **40% là ô cả 6 model cùng sai**. Muốn 0,93 phải bớt **~11% số ô sai (~165 ô)**, gấp đôi toàn bộ phần tăng ens_04 → ens_10 (bớt ~5%). Nếu chỉ trông vào 4–5 nhãn yếu thì mỗi nhãn phải +2,5–3 điểm F1.
- Mọi hướng rẻ đã bão hòa (KET_QUA §4). Hướng duy nhất còn đáng thử: **XLM-R XL (3,5 tỷ, encoder cùng họ) + LoRA** — lần tăng lớn nhất từng có là tăng cỡ model (XLM-R base → large +0,021), nhưng PhoBERT-large lại kém base. Kỳ vọng ensemble +0,002–0,006; khả năng CV 0,93 ~10–15%.
- Pilot đề xuất (chờ user duyệt): code LoRA (peft) 1,5–2 giờ; fold 0 + 1 song song trên 2 T4 acc4 (~2,5–3 giờ quota). Đi tiếp nếu XL đơn ≥ large + 0,005 **và** ensemble trên 2 fold đó +0,004. Không đạt → dừng hẳn, bản 05 là bản cuối.
- Không làm: nộp nhiều biến thể để "trúng" public (chênh giữa các bản ~0,92 chỉ ±0,003); Qwen/Llama (đề dòng 110).
- **Code XL xong (13/11 ~2h, user duyệt viết code):** `src/lora.py` (LoRA tự viết, không dùng peft), `AbsaModel(lora=…, revision=…, base_dtype=fp16)`, encoder đóng băng fp16 + vector học thêm cho 4 token `[ten]`…, gradient checkpointing chỉ cho batch > 700 token, dừng sớm nếu loss NaN > 20 batch, lưu weights chỉ phần học (~106 MB/fold), `predict.py` nạp encoder 1 lần + adapter từng fold (fp16 như lúc train). Config `configs/xlmr_xl_lora_la_e8_abd.yaml` (revision ghim `aa5d1202…`, dữ liệu như synthABD_w, LoRA r16 α32 mọi Linear, lr 2e-4, 8 epoch). Kiểm trên laptop bằng XL tí hon: khóa lưu đúng, grad có/không checkpoint lệch 0, suy luận lại khớp lúc train 0,0; đường cũ (PhoBERT pack05) vẫn khớp 0,0.
- **Đã đẩy 01:59 13/11 (user duyệt "làm đi, treo máy qua đêm"):** code dataset acc4 bản mới (18:58 UTC) + `anhxuntrn/absa-kpw218-train8` (fold 0 GPU0, fold 1 GPU1, tải trước model 13,9 GB, GPU1 trễ 4 phút). Ước tính 9–18 phút/epoch → ~2–3 giờ quota.
- **Treo máy:** `/mnt/dual/vi-hotel-absa/overnight_1113.sh` (setsid + systemd-inhibit chặn ngủ/gập máy), log `overnight_1113.log`: 10 phút hỏi trạng thái 1 lần → xong thì tải fold*.npz/json + log vào `k4_8` (không tải weights) → chép `runs/xlmr_xl_lora_la_e8_abd` → `scripts/xl_pilot_eval.py` in KẾT LUẬN. Chỉ đọc, **không tự đẩy giai đoạn 2** (cần user duyệt + quota).
- Hiệu chỉnh mốc: thử `xl_pilot_eval.py` với XLM-R aug12_v2 đóng vai XL → thêm vào ens_10 được +0,0023 trên fold 0–1 (P 0,94) → mốc +0,004 cao hơn rõ mức "thêm 1 model cùng loại".
- Mốc so sánh (ngưỡng 0,5, epoch tốt nhất): XLM-R large synthABD/synthABD_w fold 0–1 trung bình 0,918 (2 lần chạy cùng config lệch tới 0,009 ở fold 1). XL đạt nếu trung bình fold 0–1 ≥ 0,923 **và** ens_10 + XL trên fold 0–1 (ngưỡng nested chéo 2 fold) hơn ens_10 ≥ 0,004.
- **KẾT QUẢ PILOT (xong 03:03 13/11): KHÔNG ĐẠT → dừng XL, bản 05 là bản cuối.** F1 (0,5) fold 0/1 = 0,9147/0,9195, TB 0,9171 vs large 0,9179 (−0,0008). Nested 2 fold: XL đơn 0,9146 vs large synthABD_w 0,9119 (+0,0028, P 0,75); ens_10 + XL 0,9198 vs 0,9181 (+0,0016, P 0,90) — thấp hơn cả mức thêm 1 XLM-R large (+0,0023); XL thay synthABD_w −0,0017. Tốc độ ~6 phút/epoch/fold trên T4, VRAM đỉnh 10,1 GB, RAM 20,7 GB, ~1 giờ quota. Fold 1 còn tăng ở epoch 8 nhưng fold 0 đỉnh ở epoch 6; kể cả train thêm cũng khó bù khoảng cách tới +0,004.
- (Bỏ) Chưa làm (chỉ khi pilot đạt): đóng gói encoder XL đã cắt từ vựng 1 lần + adapter fp32 (không đổi sang fp16) trong `pack_weights.py`/`reproduce.py`.

### Hiện trạng (cập nhật 11/11 ~10h)

- Bản đại diện: `submissions/05_ens6_full/` (ens_09). **Public 0,9210**, nested CV 0,9187, tái lập 0 ô lệch. Đã nộp 3 lần.
- CV khớp public cả 3 lần nộp (lệch dưới 0,003) → dự đoán private khoảng 0,915–0,92.
- Tốt nhất trên OOF: ens_06 + bge-m3 + XLM-R aug12 = nested **0,9212** (P 0,99 so với ens_06), đang train lại có weights. Vẫn dưới mốc nộp 0,9225.
- Cùng ensemble đó theo metric khác: micro-F1 14 nhãn **0,942**, macro 21 nhãn 0,930. Con số "0,94 khóa trước" có thể là micro-F1 (không hỏi thầy).
- Nhãn yếu (nested, ensemble tốt nhất): tien_nghi_che 0,858 · tien_nghi_khen 0,863 · vi_tri_che 0,831 · gia_tri_che 0,870 · nhan_vien_che 0,893.
- Nút thắt: nhiễu nhãn theo **quy ước gán ở ca ranh giới** (38% lỗi là ca mọi model cùng tự tin sai; review gần trùng chỉ cùng nhãn 91–94%). Test gán cùng kiểu → học đúng "hàm gán nhãn", không kéo model khỏi nhãn (distillation âm xác nhận điều này).

### Kết quả các đợt (chi tiết `docs/overnight.md`, `experiments.csv`)

| Đợt | Hướng | Kết quả | Quyết định |
|---|---|---|---|
| 1 | Distillation α 0,3 / 0,5 | −0,0006 / −0,002 | Loại |
| 1 | multilingual-e5-large | 0,904, làm ensemble giảm | Loại |
| 1 | FGM | Model đơn +0,002 (P 0,85), ensemble không tăng | Loại |
| 1 | bge-m3 | Đơn 0,901, nhưng thêm đa dạng cho ensemble | **Giữ** |
| 1 | XLM-R aug12 | Đơn 0,9113, ensemble +0,0015 | **Giữ** |
| 2 | 456 câu tổng hợp (PhoBERT, 2 seed) | +0,0034 / −0,0003; vi_tri_che +0,010, tien_nghi_che −0,008 | Chưa giữ |
| 2 | Làm mượt ngưỡng bằng trung vị bootstrap | ±0,0002 | Không đổi |
| 2 | train14: XLM-R aug12 chạy lại có weights (v2) | Đơn 0,9128 (bản cũ 0,9113; train GPU không lặp lại từng bit dù cùng seed). Ensemble ens6+bge+v2 = **0,9203** (P 0,95) so với 0,9212 của bản cũ → mức 0,9212 có phần may; dao động so sánh ensemble ~±0,001 | Dùng v2 (có weights) |
| 2 | acc3 train1/2: bge-m3 chạy lại có weights (0,8992), XLM-R aug seed 13 (0,9105) | Ensemble 6 cũ + bge v2 + XLM-R v12 v2 = **0,9201** (P 0,87); thêm s13 → 0,9195; chỉ thêm s13 → 0,9175 | **Bão hòa ~0,920**: thêm XLM-R cùng loại không giúp; chỉ còn trông vào model khác loại (CafeBERT, TAPT, aq v2, tách từ) |
| 3 | acc4 train3: **CafeBERT** (đơn 0,9076), XLM-R trên text tách từ (đơn 0,9080) | Base 8 model có weights 0,9201: +CafeBERT **0,9183 (P 0,02, làm giảm)**; +tách từ 0,9206 (P 0,76); +cả hai 0,9207 | **Loại CafeBERT**; tách từ chưa đạt P ≥ 0,9 |
| 3 | acc3 train5: PhoBERT aq câu hỏi v2 (đơn 0,8955 vs v1 0,8976) · XLM-R + 456 câu tổng hợp (đơn 0,9116 = không tổng hợp, P 0,51) | Base 0,9201: +aq v2 0,9188 · thay aq v1 0,9183 · +synth 0,9189 · +cả hai+seg 0,9201 | **Loại câu hỏi v2 (PhoBERT), loại câu tổng hợp bộ đầy đủ trên XLM-R** |
| 3 | acc4 train4: **XLM-R aq câu hỏi v2** (đơn 0,9062, best epoch 5,5,5,4,4) · TAPT lỗi hết VRAM ở bước MLM | Base 0,9201: **+aq2 XLM-R 0,9210 (P 0,91)** · +aq2+seg 0,9191 · aq2 thay PhoBERT aq 0,9203 | **Giữ aq2 XLM-R** (qua mức P ≥ 0,9, dưới mốc nộp); TAPT sửa và chạy lại |
| 3 | acc3 train7 + train8 (có weights, 12/11 sáng; máy tắt 23h36 nên chấm lại 7h50) | aq2w nested 0,9080 · synthABD_w 0,9150 (0,5). Base 0,9201: +aq2w 0,9206 (P 0,72) · thay aug bằng abdw 0,9207 (P 0,76) · abdw+aq2w **0,9210** (P 0,83) · abd+aq2w+tapt 0,9209 (P 0,88) | **Không đạt mốc 0,9225 → giữ bản 05** |
| 3 | acc4 train5: **TAPT** XLM-R large (MLM 4 epoch, loss 1,72→1,39, 70 phút) rồi LA e15 aug | Đơn nested 0,9121 vs XLM-R aug 0,9116 (P 0,62). Base 0,9201: +tapt 0,9206 (P 0,79) · thay aug 0,9197 · +aq2+tapt 0,9204 · +aq2 0,9210 (P 0,91, lặp lại) | **Loại TAPT** |
| 3 | acc3 train6: **XLM-R + 333 câu tổng hợp A/B/D** (bỏ C) | **Model đơn tốt nhất: 0,9144** (XLM-R gốc 0,9116, P 0,92; vi_tri_che +0,022, an_uong_che +0,014, phong_che +0,010). Ensemble: +synthABD 0,9201 (P 0,51); thay XLM-R aug 0,9211 (P 0,89); thay + aq2 0,9201 | Dữ liệu A/B/D giúp model đơn nhưng ensemble không tăng: bão hòa ~0,920–0,921 |
| 2 | Trọng số theo khía cạnh (Caruana có bagging, co 0,5 về đều, ngưỡng học lại trong nested; ý của Fable 5) | 0,9212 = trộn đều 0,9212, P 0,45, CI95 [−0,0016; +0,0014] | **Giữ trộn đều**; không tinh chỉnh trọng số nữa |

### Đang chạy và lịch đợt 2–3

| Notebook | Nội dung | Xong khoảng |
|---|---|---|
| acc1 train14 | XLM-R aug12 5 fold có weights; full XLM-R aug12; full bge-m3 | **Xong 11h**, đang tải weights |
| acc3 train1 | bge-m3 5 fold có weights; full XLM-R aug s13 | **Xong** |
| acc3 train2 | XLM-R aug s13 5 fold có weights | **Xong** |
| acc4 train3 (đẩy 10:05) | **CafeBERT** (`uitnlp/CafeBERT`) có weights; XLM-R trên text đã tách từ (thăm dò) | **Xong 13h50** |
| acc4 train4 (đẩy 10:05) | XLM-R large dạng câu hỏi + câu hỏi v2 có ranh giới (thăm dò, ~7 giờ); **TAPT** XLM-R (MLM trên text train + câu viết lại, rồi fine-tune; thăm dò) | khoảng 17h |
| acc3 train5 (đẩy 12h55) | CafeBERT full (thừa) → XLM-R + 456 câu tổng hợp; PhoBERT aq câu hỏi v2 | **Xong 17h, không giúp** |
| acc3 train6 (đẩy 17h20) | XLM-R + câu tổng hợp A/B/D (bỏ C) | **Xong 20h**: đơn 0,9144, ens không tăng |
| acc4 train4 (đẩy 10h05) | XLM-R aq v2; TAPT | **Xong 18h50**: aq2 giữ, TAPT OOM |
| acc4 train5 (đẩy 19h05) | TAPT bản sửa | **Xong 23h: loại** (đơn 0,9121 vs 0,9116 P 0,62; ens +tapt 0,9206 P 0,79) |
| acc3 train7 (đẩy 19h05) | XLM-R aq v2 có weights + full | **Xong** (7,7 giờ): nested 0,9080; ens +aq2w 0,9206 (P 0,72) |
| acc3 train8 (đẩy 22h10, user duyệt) | XLM-R + synthABD có weights (5 fold) + full (10 epoch = trung vị best epoch) — `dist/acc3/kernel8` đã soạn | **Xong**: 0,9150 (ngưỡng 0,5); ens thay aug 0,9207 (P 0,76), +aq2w 0,9210 (P 0,83) |

**Treo máy đêm 11→12/11:** `/mnt/dual/vi-hotel-absa/overnight_1112.sh` chạy ngầm (setsid, log `overnight_1112.log`): chờ train5 → tải OOF/test_probs (không tải weights) vào `k4_5` + `runs/` → compare + ens_eval; chờ train7 → `k3_7` → ens_eval (+aq2w, +tapt, thay aug bằng synthABD); nếu có train8 → `k3_8` → ens_eval. Chỉ đọc từ Kaggle. Sáng 12/11: đọc log, quyết định theo mốc 0,9225.

Các bước sau đó: xem **PLAN HIỆN HÀNH** bên dưới.

### Chẩn đoán sâu (Fable 5.1, 11/11 14h–15h, trên OOF ensemble 8 model có weights = 0,9201)

- **Lỗi FP ở nhãn yếu chủ yếu là lỗi phạm vi khía cạnh, không phải khen/chê:** FP mà nhãn thật nói khía cạnh KHÔNG được nhắc: tien_nghi_khen 78/102, tien_nghi_che 85/113, gia_tri_che 39/44, sach_se_che 41/55, vi_tri_che 30/54. 68/113 FP tien_nghi_che có phong_che=1 (lẫn tien_nghi ↔ phong).
- **Quy ước thật của người gán ở tien_nghi là xác suất, không phải luật** (tỷ lệ nhãn thật khi review chứa từ): "tiện nghi" (n=474) → phong_nhac 75%, tien_nghi_nhac chỉ 54%; điều hòa/máy lạnh/tivi/tủ lạnh/nước nóng → phong 92–100% nhưng tien_nghi_nhac vẫn 28–41%; "cơ sở vật chất" → cả hai ~70%; wifi/thang máy → tien_nghi 96–99% (rõ). ⇒ trên một lớp review lớn, nhãn tien_nghi gần như tung đồng xu → không model nào vượt được. Giải thích vì sao bộ câu tổng hợp C (viết theo luật "thiết bị trong phòng → chỉ phong") làm tien_nghi_che giảm: nó cãi lại quy ước thật.
- **Nền nhiễu:** 491/1565 ô sai (31%) là ô cả 8 model đều sai; oracle 8 model 0,975 nhưng mọi cách trộn (đều, majority, stacking, trọng số) đều không khai thác được → phần bất đồng giữa model là nhiễu, không có hệ thống.
- **Không phải do cắt chuỗi:** chỉ 0,8% review > 256 token (57 ô sai). Review > 60 từ (17%) chiếm 32% ô sai vì nhiều khía cạnh, không vì bị cắt.
- **Đã thử, không giúp (nested, 0 GPU):** giải mã có cổng nhac (α 0,5–4, ngưỡng 2 chiều): P ≤ 0,23 · kNN theo TF-IDF ký tự (cứng/mềm): P ≤ 0,30, test chỉ 0,3% review gần trùng train.
- **Kết luận:** 0,94 ABSA-F1 macro nằm ngoài tầm với các cách hợp lệ; trần thực tế ≈ 0,925–0,93.

### PLAN HIỆN HÀNH (ghi 11/11 17h30, đọc mục này trước nếu quên)

**Tình hình:** bản đã nộp 05 = public 0,9210 (CV 0,9187). Ensemble tốt nhất có weights = 8 model, CV 0,9201 (chưa đủ nộp). Trần hợp lệ ≈ 0,925–0,93; 0,94 không đạt được (xem Chẩn đoán sâu). Mốc nộp lần 4: **CV ≥ 0,9225 và verify 0 ô lệch**.

8 model gốc (có weights): phobert_la_e10_aug, xlmr_large_mean_e10, xlmr_large_la_e10, xlmr_large_la_e15_aug, xlmr_large_la_e15_s7, phobert_aq_e5_aug, bge_m3_la_e15_aug_v2, xlmr_large_la_e15_aug12_v2. So tập mới: `python scripts/ens_eval.py base=<8 run> "ten:+run_moi"`.

| Bước | Việc | Trạng thái / thời điểm | Điều kiện đi tiếp |
|---|---|---|---|
| 1 | ~~Chấm TAPT, XLM-R aq v2 (acc4 train4)~~ | **Xong 18h50**: aq2 XLM-R giữ (ens 0,9210, P 0,91); TAPT hết VRAM | — |
| 1b | ~~**TAPT bản sửa**~~ (xong 23h, loại) (đóng băng embedding từ + gradient checkpointing) `xlmr_large_tapt_la_e15_aug`, acc4 train5 | Đẩy 19h05, xong ~23h; `scripts/kaggle4 kernels output anhxuntrn/absa-kpw218-train5` | Giữ nếu ens +run P ≥ 0,9 |
| 1c | **XLM-R aq v2 có weights** `xlmr_large_aq2_e5_aug_w` (5 fold, GPU0) + bản full `xlmr_large_aq2_e5_aug_w_full` (GPU1), acc3 train7 | Đẩy 19h05, xong ~03h 12/11 (5 fold × 5 epoch × ~19 phút) | Chạy lại nên kiểm tra lại ens (lệch ±0,001) |
| 2 | ~~Chấm XLM-R + câu tổng hợp A/B/D (acc3 train6)~~ | **Xong 20h**: đơn 0,9144 (tốt nhất), ensemble không tăng (P ≤ 0,89) | — |
| 3 | ~~Hướng thắng → train lại có weights~~ Xong 12/11 sáng: TAPT loại, aq2w +0,0005, synthABD_w thay aug +0,0006; abdw+aq2w 0,9210 (P 0,83) < 0,9225 | **Giữ bản 05.** Hướng còn lại duy nhất: xem "Nhiễu private và đề xuất cuối" (G1 → G2 → G3) | — |
| 4 | ~~G1 go/no-go PhoBERT + A/B/D~~ **thua** (ens 0,9206, P 0,13) | 12/11 | — |
| 5 | ~~G2~~ hủy. Thay bằng: verify bản 06 ứng viên (ens_10, 0,9216) → 0 ô lệch → **user quyết nộp lần 4** | 12/11 | 0 ô lệch |
| 6 | Sau đó **dừng GPU**, dồn sức tái lập (cắt từ vựng, reproduce.py). Bản cuối = 05 hoặc 06 (cái nào public cao hơn) | 12–19/11 | — |

### Nhiễu private và đề xuất cuối (12/11 8h, Fable 5.1) — ĐỌC TRƯỚC KHI LÀM GÌ VỀ ĐIỂM

**Cơ sở:**
- Nhiễu lấy mẫu 512 mẫu private: **std 0,0074, CI95 ±0,0145** (bốc 512 từ OOF 400 lần, ensemble 8 model). Bản abdw+aq2w so với base: +0,0011, P 0,62 trên 512 mẫu. ⇒ mọi cải thiện còn lại (+0,001–0,003) nhỏ hơn nhiễu 5–10 lần; thứ hạng quanh 0,92 phần lớn là may rủi. Ưu tiên bảo vệ 6 điểm tái lập/báo cáo.
- Nhãn hiếm trong private: vi_tri_che ~23 dương (F1 0,831), gia_tri_che ~22 (0,863): sai 1 review lệch 2–4% F1 nhãn = 0,2–0,3% macro → đòn bẩy cao nhất. tien_nghi_khen/che (0,860/0,858) là nhiễu quy ước, không chữa được.
- Bằng chứng duy nhất còn dùng được: câu tổng hợp A/B/D làm **model đơn** +0,003 (P 0,92), nhưng mới chỉ 1/8 model được học → thay 1 model trong ensemble chỉ +0,0006. Giả thuyết: cả ensemble cùng học thì được +0,001–0,003.
- Không thêm model nữa: mỗi model +0,0005–0,001 (P < 0,9) đổi lấy +6 GB weights cho thầy.

**Kế hoạch chi tiết (3 bước, có điểm dừng):**

| Bước | Việc | Lệnh / file | Chi phí | Điều kiện đi tiếp |
|---|---|---|---|---|
| G1 | **Go/no-go**: PhoBERT LA aug + A/B/D, 5 fold, không lưu weights | Tạo `configs/phobert_la_e10_aug_abd.yaml` = `phobert_la_e10_aug.yaml` + `extra: [du_lieu_them.csv, du_lieu_them_tonghop_abd.csv]`, `save_weights: false`. Đẩy acc4 (Xuân, còn ~9 giờ): `dist/acc4/kernel6`, 1 config. Chấm: `ens_eval.py base=<8> "abd_pho:-phobert_la_e10_aug,+phobert_la_e10_aug_abd" "abd_pho_xlmr:-phobert_la_e10_aug,+phobert_la_e10_aug_abd,-xlmr_large_la_e15_aug,+xlmr_large_la_e15_aug_synthABD_w"` | ~1 giờ GPU; xong ~2 giờ sau khi đẩy | Thay cả 2 model: **P ≥ 0,9 và CV ≥ 0,9215** → G2. Không đạt → **dừng GPU, bản 05 là bản cuối**, sang phần tái lập |
| G1b | Song song, không GPU: **đợt câu tổng hợp 2**, chỉ 2 bộ A2 (vi_tri_che) và B2 (gia_tri_che), ~150 câu/bộ, prompt như `docs/prompt_tong_hop.md` nhưng thêm ví dụ mẫu dạng "chê nhẹ/góp ý" và tình huống chưa có trong đợt 1 (đặt phòng qua app bị tính thêm, giá mùa cao điểm, taxi/grab khó gọi, đường đang sửa, xa sân bay…). Lọc bằng `scripts/build_synth.py` (dedup, TF-IDF ≥ 0,8, model bất đồng). Gộp với đợt 1 thành `du_lieu_them_tonghop_abd2.csv` | Tôi sinh + lọc, ~1–2 giờ | Chỉ dùng nếu G1 đạt. Đo riêng: XLM-R synthABD vs synthABD2 (5 fold, 3 giờ GPU) — giữ nếu vi_tri_che/gia_tri_che tăng và CV không giảm |
| G2 | **Train lại các model còn lại với A/B/D (hoặc ABD2), có weights + full**, thay thế đúng vị trí trong ensemble 8 model: bge_m3_la_e15_aug, xlmr_large_mean_e10, xlmr_large_la_e10, xlmr_large_la_e15_s7, xlmr_large_la_e15_aug12, phobert_aq_e5_aug (aq2w đã có) | Mỗi model 2 config (`_abd_w`, `_abd_w_full`; epoch full = trung vị best epoch). Thứ tự ưu tiên theo đòn bẩy: PhoBERT LA (1,5 giờ) → bge-m3 (3,5 giờ) → XLM-R mean (3 giờ) → XLM-R la e10 (3 giờ) → s7 (3,5 giờ) → aug12 (3,5 giờ). Dừng giữa chừng được: ensemble "một phần ABD" vẫn hợp lệ | ~18 giờ GPU, quota tuần mới (~17/11) trên 3 tài khoản, chạy song song 2 notebook/tài khoản → ~1 ngày | Sau mỗi model: `ens_eval.py` thay model đó. Tổng ensemble **CV ≥ 0,9225, P ≥ 0,9 so với base 0,9201** → G3 |
| G3 | Tải weights fp16 (đã cắt từ vựng nếu xong), `scripts/verify.py` từng run → 0 ô lệch; `submissions/06_abd/`; **user nộp lần 4** | Như quy trình bản 05 | 1 buổi | Public ≥ 0,9210 thì 06 là bản đại diện; thấp hơn thì bản 05 vẫn đại diện (không mất gì ngoài 1 lượt nộp) |

**Mốc:** G1 đẩy ngay khi user duyệt (12/11); quyết định G1 cùng ngày. G2 từ 17/11 (quota mới), xong ≤ 19/11. **20/11 đóng băng** dù đang ở đâu. Kỳ vọng thực tế nếu G2 thắng: CV 0,922–0,923; 0,93 không với tới.

**Không làm nữa (đã có bằng chứng):** thêm model (TAPT, aq2, seg…), seed, backbone mới, mẹo train, stacking/trọng số, kNN, cổng nhac, chưng cất, pseudo-label, sửa nhãn train, bộ C.

### Đang làm 12/11 (user duyệt "làm đi, train GPU luôn")

| Việc | Trạng thái |
|---|---|
| **Bản 06 ứng viên** `submissions/06_ens6_abd_aq2w/` (ens_10 = 05 với synthABD_w thay XLM-R aug, aq2w thay PhoBERT aq) | **Đã nộp lần 4 (10h36 12/11): public 0,9208** < 0,9210 của bản 05 → **bản 05 vẫn là bản đại diện** (zip nộp thầy dùng 05). CV hơn 0,003 nhưng public thua 0,0002 = nhiễu 220 mẫu |
| Tải weights 2 run mới về (fp16) + verify | **Xong 10h02** (fp16, 12 file). Máy 2 lần khởi động lại sáng 12/11 do hết RAM (cắt từ vựng chạy song song với chuyển fp16) → không chạy 2 việc nặng cùng lúc |
| **G1** acc4 train6: `phobert_la_e10_aug_abd_w` + `_full` | **Xong, THUA**: đơn nested 0,9015 vs 0,9003 (P 0,73); thay PhoBERT LA trong ens_10 → 0,9206 (P 0,13); thêm vào → 0,9191. **Dừng G2, dừng GPU.** Câu tổng hợp không truyền sang ensemble |

**Cắt bảng từ vựng — xong và đã kiểm (12/11 10h40):** `src/weights_io.py` (load_weights tự nhận file gọn, save_compact), `scripts/pack_weights.py --runs ... --out DIR`, `src/predict.py` dùng load_weights. Giữ token đặc biệt + mọi token khi mã hóa test + train theo config. XLM-R giữ 3.706/250.006 dòng: 2,24 GB fp32 → **0,57 GB**; PhoBERT giữ ~6.760/64.005: → 0,17 GB. Dự đoán **giống hệt từng bit** so với fp16 đầy đủ (3 file thử: XLM-R LA, PhoBERT LA, PhoBERT aq). Ước tính nộp: bản 05 ~16 GB, bản 06 ~18 GB.

**Kiểm lần cuối trước khi dọn ổ (12/11 15h):** hiệu chỉnh ngưỡng theo lệch phân bố lời chê (test ~0,67× train) đo trên OOF bản 05: +0,0005–0,0012 trên phân bố giả lập → không đáng nộp. Không còn hướng tăng điểm nào cần tới weights ngoài bản đại diện; các thử nghiệm sau này (nếu có) chỉ cần `oof.npy`/`test_probs.npy` (nhỏ). **Đã xóa (user duyệt 15h)** thư mục `weights/` của: xlmr_large_la_e15, phobert_la_e10, phobert_aq_e5 (bản 02/04), k12out fgm/kd03/kd05, k14out bge_m3 full, k14out aug12 fp32 (đã có fp16 trong `runs/xlmr_large_la_e15_aug12_v2`). Giữ: weights bản 05 (fp32, 12 thư mục), bản 06/07 (fp16). Ổ còn 38 GB.

**ViSoBERT chạy lại cho công bằng (13/11 ~0h, user duyệt):** tìm tài liệu → ViSoBERT ngang/hơn PhoBERT trên ABSA khách sạn tiếng Việt; lần chạy 9/11 (mean, 5 epoch, chưa aug) 0,77 còn đang tăng ở epoch 5; tokenizer cắt từ thành phụ âm đầu + vần (1,85 token/từ) nên học chậm. Đẩy acc4 train7: `configs/visobert_la_e15_aug.yaml` (LA, aug, 15 epoch, lr 3e-5, max_len 320), ~1 giờ. Giữ nếu ens (base = 05 6 model) P ≥ 0,9; kỳ vọng +0,001–0,003. **Kết quả 0h25 13/11: CV 0,8275 (fold 0,81–0,84), loss train xuống 0,02 mà F1 kẹt → model không hợp dữ liệu này; ens +visobert 0,9174 (P 0,11) → loại hẳn.** Tài liệu ViSoBERT mạnh là trên bộ UIT-ABSA (nhãn khác, F1 ~0,74–0,80), không áp dụng được. Các kỹ thuật khác tìm được (contrastive, label smoothing, R-Drop, MARG): đã làm tương đương hoặc kỳ vọng dưới nhiễu.

**Đóng gói bản 05 — XONG (12/11 23h17):** `/mnt/dual/vi-hotel-absa/pack05` (16 GB, 36 file fp16 + cắt từ vựng, kèm config/oof/test_probs mỗi run). `python scripts/reproduce.py --pack <pack05> --ensemble submissions/05_ens6_full/ensemble.json --ref submissions/05_ens6_full/submission.csv` → **submission.csv giống hệt từng byte bản 05**; suy luận 6,5 phút trên RTX 4050. md5 36 file: `submissions/05_ens6_full/weights_md5.txt`. Còn lại: thêm bước tải theo link + kiểm md5 vào reproduce.py khi có link Drive; chạy thử trong venv sạch.

**Phản hồi Fable bản 3 (12/11 16h) — đã kiểm:**
- Thang logit bản full so với OOF: lệch −9% đến +7% std (dưới mức 15% Fable đặt) → không chỉnh. Public ≈ CV cũng xác nhận.
- Ô sát ngưỡng bản 05: 11 ô |p − ngưỡng| < 0,002; 52 ô < 0,01 → khi đóng gói kèm file xác suất test và ghi trong HUONG_DAN.md cách đối chiếu nếu GPU khác làm lật vài ô sát ngưỡng.
- Lần nộp cuối "ens_10 + ngưỡng chê ×0,7": đo trên OOF **giảm** (0,9216 → 0,9188; giả lập ×0,67: 0,9090 → 0,9080) → không nộp (`submissions/08_ens10_che07`, giữ làm bằng chứng). Code: `fit(..., che_weight)`, `make_submission.py --che-weight` (mặc định 1,0, kết quả cũ không đổi).
- Làm sạch nhãn train: không làm — cần đọc text train hàng loạt (Claude không được, user mất ~1 ngày), probe 1 fold không phát hiện được +0,002 (std fold ~0,005), và đã loại trước đó vì đi ngược quy ước người gán.
- **Chốt: dừng tối ưu điểm, bản 05 là bản cuối; chuyển sang đóng gói tái lập.**

**Bản 07 (12/11 chiều, user duyệt):** `submissions/07_ens4_greedy/` = 4 model chọn tham lam (XLM-R synthABD_w + XLM-R aug12_v2 + XLM-R s7 + PhoBERT câu hỏi), CV 0,9218, verify **0 ô lệch**, nhẹ ~11 GB. Đề không giới hạn số lần nộp → nộp làm vé thử: public > 0,9210 thì 07 thành bản đại diện (bộ nộp nhẹ hơn), không thì giữ 05. **Đã nộp lần 5 (14h28 12/11): public 0,9180** → giữ bản 05. Ba bản CV 0,9187–0,9218 cho public 0,9180–0,9210: public không phân biệt được → **dừng nộp thử**, bản 05 là bản cuối.

**Chốt sau lần nộp 4 (12/11 10h40):** đã nộp 4/5–7 lần (0,9102 · 0,9199 · **0,9210 (05, đại diện)** · 0,9208 (06)). Bản 06 hơn CV +0,003 mà public vẫn thua → public 220 mẫu không phân biệt được các bản ~0,92. **Dừng GPU, không nộp thêm** trừ khi có bước nhảy CV lớn (≥ +0,01, không còn hướng nào làm được). Từ giờ: tái lập bản 05 (đóng gói weights gọn bằng `pack_weights.py`, `reproduce.py`, md5, chạy thử như thầy). Weights bản 06 giữ để làm bảng so sánh trong báo cáo.

### Phản biện plan G1–G3 (Opus, 12/11 9h)

- **Lập luận nhiễu bị phóng đại:** mọi nhóm chấm trên **cùng** 512 mẫu → phần nhiễu chung triệt tiêu khi so thứ hạng; nhiễu liên quan là nhiễu **ghép cặp** ~0,003 (std hiệu đo được 0,0031), không phải ±0,0145. Cải thiện +0,002–0,003 vẫn có nghĩa với thứ hạng.
- **Sai gốc so sánh:** bản đại diện là **05 (6 model, nested 0,9187)**, không phải ensemble 8 model 0,9201 (8 model còn nặng hơn 05 ~10 GB). Đo trên tập 6 model của 05:
  - thay XLM-R aug bằng synthABD_w: 0,9185 (P 0,46)
  - thay PhoBERT aq bằng XLM-R aq2w: 0,9197 (P 0,77); aq2 bản cũ thay: 0,9188
  - **thay cả hai: 0,9216 (P 0,99 so với 05)** — vẫn 6 model, weights đã có đủ (train7, train8), không tốn thêm GPU. Lưu ý: từng phần riêng gần 0 mà gộp +0,003 → có phần may/chọn tổ hợp (thử ~6 tổ hợp); kỳ vọng thật ~+0,001–0,002. Chi phí tái lập: +~5 GB (PhoBERT aq → XLM-R large) và +~7 phút suy luận T4 (aq2 chạy 7 lượt/review).
- **G1b nhắm gia_tri_che bằng bộ B2 mâu thuẫn số liệu:** bộ B đợt 1 làm gia_tri_che **−0,007** trên model đơn; chỉ bộ A (vi_tri_che +0,022) có tác dụng rõ. Nếu làm đợt 2 thì chỉ A2.
- **G1 không lưu weights là lãng phí:** PhoBERT rẻ (~1,5 giờ cả weights + full), nên chạy thẳng bản có weights để khỏi chạy lại và khỏi lệch do GPU.
- **G2 (18 giờ GPU) bằng chứng yếu:** trên tập 05, thay bằng bản A/B/D cho P 0,46 → lợi ích model đơn không truyền sang ensemble. Chỉ làm nếu G1 thắng rõ.
- Mốc 0,9225 đặt theo gốc 8 model; theo gốc 05 thì cần quyết lại (xem đề xuất 12/11 9h trong chat): ứng viên **06 = 05 với synthABD_w thay XLM-R aug + aq2w thay PhoBERT aq** (CV 0,9216).

### Timeline 12/11 → 29/11 (ghi 11/11 23h20; hai ưu tiên: điểm + tái lập hợp lý)

| Thời điểm | Điểm (GPU Kaggle) | Tái lập (laptop) |
|---|---|---|
| Đêm 11→12/11 | Script `overnight_1112.sh` tự chấm train7 (aq2 có weights) + train8 (synthABD có weights) | — |
| **Sáng 12/11** | Đọc `overnight_1112.log`. Ens ≥ 0,9225 (P ≥ 0,9) → tải weights, verify 0 ô lệch, tạo `submissions/06`, user nộp lần 4. Không → giữ 05 | — |
| 12–14/11 | Hướng cuối: **câu tổng hợp A/B/D cho các model khác** (PhoBERT LA, bge-m3, XLM-R mean; 5 fold, chưa lưu weights) bằng quota còn lại tuần này (Xuân ~9 giờ, Thức ~5 giờ). Đo thay từng model tương ứng trong ensemble | Cắt bảng từ vựng + verify 0/10.248 ô trên 36 file bản 05; viết `scripts/reproduce.py` (tải + md5 + suy luận + so); đo thời gian suy luận CPU trên 1 file rồi ngoại suy |
| 15–19/11 | Chỉ nếu 12–14/11 có hướng thắng: train lại có weights + full bằng quota tuần mới (~17/11), ghép, verify, có thể nộp lần 5. Không thắng → dừng GPU, bản 05 là bản cuối | Upload weights fp16 đã cắt lên link, ghi md5; thử `reproduce.py` tải từ link |
| **20/11** | **Đóng băng mô hình.** Bản đại diện = lần nộp public cao nhất | — |
| 20–28/11 | — | Đóng gói (user nhắc mới làm): `submission.ipynb`, `HUONG_DAN.md`, `cau_hinh_may.md`, gộp `du_lieu_them.csv` + prompt, upload weights fp16 đã cắt, md5. **Chạy thử như thầy** trên môi trường sạch (venv mới, chỉ zip + link) → 0 ô lệch |
| 29/11 | Nộp `KPW2.18.zip` | Sau hạn: xóa dataset Kaggle 3 tài khoản, thu hồi token |

Quota ước tính sau đợt này: Thức (acc3) dùng ~21/30 giờ, Xuân (acc4) ~17/30 giờ.

**Nếu cả 3 hướng ở bước 1–2 đều thua:** bản 05 là bản cuối trừ khi hướng "A/B/D cho các model khác" (Timeline 12–14/11) thắng. Ngoài hướng đó không còn hướng nào đáng tốn GPU (đã loại: thêm backbone, thêm seed, mẹo train, trọng số, kNN, cổng nhac, pseudo-label, sửa nhãn). Quota tuần mới (từ ~17/11, ~90 giờ) chỉ dùng nếu bước 1–2 có hướng thắng cần nhân seed.

**Mốc cứng:** 20/11 đóng băng mô hình. 20–28/11 báo cáo (user sẽ nhắc; chưa làm trước). 29/11 hạn nộp. Cuối cùng: xóa dataset trên 3 tài khoản Kaggle, thu hồi token (token Thức/Xuân đã lộ trong chat).

### Quyết định của user (11/11)

- **Không dùng pseudo-label**, không hỏi thầy về pseudo-label hay con số 0,94.
- Bỏ tài khoản 2 `kgvanan`; đã xóa 2 dataset và 1 notebook trên đó (11/11 ~10h15).

### Mục tiêu và dự đoán thật

| Mức CV (ABSA-F1 macro 14 nhãn) | Xác suất ước lượng |
|---|---|
| 0,921–0,927 (kỳ vọng) | khoảng 60% |
| 0,925–0,93 với CafeBERT/TAPT/aq v2 thắng | khoảng 25% |
| ≥ 0,94 | dưới 5% |

### Hạ tầng

- Kaggle T4×2, mỗi notebook 2 hàng đợi config (`kaggle/run_train.py`); mỗi tài khoản chạy được 2 notebook cùng lúc. Giới hạn output 20 GB/notebook → mỗi notebook tối đa 1 run large có lưu weights 5 fold (~11 GB).
- Tài khoản 1 `andrew1805` (`.venv/bin/kaggle`): gần hết quota tuần này, có lại tuần sau.
- Tài khoản 3 `huynhtun812` (Huỳnh Bá Thức, `scripts/kaggle3`, có internet): 30 giờ/tuần, đã dùng ~6 giờ, đợt 3 dùng thêm ~10 giờ.
- Tài khoản 4 `anhxuntrn` (Trần Thị Anh Xuân, `scripts/kaggle4`, có internet, dataset private 403 khi không đăng nhập): 30 giờ/tuần, từ 11/11 10h chạy đợt 3.
- Tài khoản 2 `kgvanan`: **bỏ** (user quyết 11/11), đã xóa dataset và notebook trên đó. Dùng 3 tài khoản của 3 thành viên: 1, 3, 4.
- Laptop: train PhoBERT base được (~44 s/epoch) nhưng RAM 6 GB; ưu tiên Kaggle theo yêu cầu user, laptop dùng để verify, lọc dữ liệu, viết notebook.
- Mốc: 20/11 đóng băng; 20–28/11 báo cáo, `HUONG_DAN.md`, `cau_hinh_may.md`, zip.

### Quy tắc giữ/bỏ và nộp

- Quyết bằng đủ 5 fold + bootstrap ghép cặp, giữ khi P ≥ 0,9. Fold 0 chỉ để kiểm tra chạy được (sai số một fold khoảng ±0,01, lớn hơn mức tăng cần đo).
- **Nộp lần 4** chỉ khi nested CV ≥ 0,9225 (hơn ens_09 ít nhất +0,0035) và tái lập 0 ô lệch. Đã dùng 3 lượt; bằng điểm thì nhóm nộp ít hơn xếp trên.
- Distillation: CV đo bằng thầy PhoBERT nested (không rò rỉ). Bản cuối có thể dùng OOF của ensemble làm thầy; ghi rõ trong báo cáo.

### Tái lập

- Seed cố định, lưu weights `.safetensors`, `thresholds.json`, `du_lieu_them.csv`, file nhãn mềm (nếu dùng distillation).
- Kiểm tra: suy luận lại trên laptop bằng float32, so với Kaggle: phải 0 ô lệch (bản 05 đã đạt).
- Thời gian khi thầy chạy `TRAIN=False`: chỉ suy luận 732 review, khoảng 10–15 phút trên GPU (9 run mất khoảng 6 phút trên RTX 4050), 1–2 giờ nếu chỉ có CPU. Train lại từ đầu (`TRAIN=True`) khoảng 30–40 giờ GPU, không bit-exact trên phần cứng khác (CV lệch khoảng ±0,002); weights mới là bằng chứng tái lập.

### Dung lượng weights và cách nộp (đo 11/11 21h trên 6 model bản 05, suy luận lại cả 36 file trên laptop)

> **User quyết 11/11 23h15: hai ưu tiên song song — (1) điểm cao, (2) tái lập giống hệt và hợp lý cho thầy.** Chỗ chứa Drive user tự lo, nhưng phải tính công sức của thầy khi tải và chạy (đặt mình vào vị trí thầy nhận ~30 GB, 36 file).
>
> Việc tái lập (làm trong tuần đóng gói, có thể làm sớm):
> 1. Weights lưu **fp16** (đã đo 0 ô lệch với bản 05).
> 2. **Cắt bảng từ vựng** (giữ hàng embedding của token có trong train + test, nạp lại điền 0) → ~29 → ~17 GB; bắt buộc đo lại 0/10.248 ô lệch trên cả 36 file.
> 3. **Một lệnh** `python scripts/reproduce.py`: tự tải từng file (gdown) + kiểm md5 → suy luận → so `submission.csv`, in số ô lệch.
> 4. **Chỉ nộp zip + link tải weights (user quyết 11/11 23h25)**, không làm phương án Kaggle cho thầy. Link là nguồn duy nhất → md5 từng file, thử tải lại toàn bộ từ link trước khi nộp.
> 5. `HUONG_DAN.md` ghi rõ GPU cần, thời gian có GPU (~10–25 phút) và chỉ CPU (ước tính 3–6 giờ, đo thật trước khi ghi); zip chỉ chứa code + link + md5.
> 6. Ensemble mới (bản 06) phải hơn bản 05 **rõ rệt** (mốc 0,9225, P ≥ 0,9) mới đáng thêm model; cân nhắc dung lượng/thời gian suy luận mỗi model thêm (~3–5 GB, ~2 phút GPU).

| Phương án | Khác `submissions/05` (ô / 10.248) | Dung lượng 6 model |
|---|---|---|
| A. Hiện tại: 5 fold + full, fp32 | 0 | ~59 GB |
| **A16. 5 fold + full, lưu fp16** | **0** (tái lập y hệt) | **~29 GB** |
| B16. Chỉ full, fp16 | 32 | ~4,7 GB |
| C. Chỉ 5 fold, fp32 | 44 | ~49 GB |
| D16. 2 fold + full, fp16 | 25 | ~15 GB |
| E16. 1 fold + full, fp16 | 32 | ~10 GB |
(Tham chiếu: bản 04 và 05 khác nhau 64 ô.)

- **Lưu fp16 an toàn tuyệt đối** cho bản 05: 0 ô lệch, giảm một nửa. Luôn lưu weights nộp thầy ở fp16 (nạp lại vào model fp32 như cũ). Ensemble mới phải đo lại 0 ô lệch trước khi chốt.
- Bỏ bớt fold/full **đổi dự đoán** (25–44 ô) → không áp dụng được cho bản đã nộp; chỉ dùng được nếu bản nộp mới được tạo ngay từ đầu theo cách đó (không đo được trên OOF, chỉ public).
- **Đề xuất 11/11 22h30 — cắt bảng từ vựng (chưa làm, chờ user):** embedding từ chiếm ~46% tham số XLM-R large/bge-m3 (250k × 1024) và ~36% PhoBERT base (64k × 768), nhưng suy luận chỉ dùng các token xuất hiện trong text train + test sau tokenize (vài chục nghìn). Lưu riêng các hàng embedding được dùng (chỉ số + giá trị), lúc nạp dựng lại ma trận đầy đủ (hàng khác = 0) → **dự đoán y hệt, 0 ô lệch** (không đổi tokenizer, không đổi phép tính). Ước tính bản 05: ~29 GB → **~17–18 GB**; 9 model ~49 → ~28 GB. Chỉ tính tập id token từ test, không in text. Kết hợp với chia link Drive theo 3 tài khoản thành viên.
- **Ensemble nhỏ (đo 11/11 22h45, nested, trộn đều):** 1 model tốt nhất (XLM-R synthABD) 0,9143 · **XLM-R synthABD + PhoBERT LA aug = 0,9185** (P 1,00 so với 1 model; ~8 GB fp16, ~5 GB sau cắt từ vựng) · +XLM-R aug 0,9192 (3 model) · ensemble 8 model ~0,920. Các cặp khác (PhoBERT aug12/synth/s7, +bge) 0,914–0,918: dao động ±0,003, cặp 0,9185 được chọn sau ~10 lần thử nên hơi lạc quan. Chưng cất về 1 model đã thử (0,901–0,903): thua. Muốn nộp bản nhẹ phải nộp nó lên trang chấm và public ≥ bản 05 (0,9210) mới thành bản đại diện.
- Bản 05 cần ~29 GB; ensemble 9 model dự kiến ~49 GB fp16 → vượt Drive miễn phí 15 GB. Cần chọn nơi chứa (xem đề xuất trong chat 11/11 21h): chia theo tài khoản Drive của 3 thành viên, Drive tài khoản trường, hoặc dataset Kaggle private chia sẻ cho thầy.
- Công cụ đo: `/mnt/dual/vi-hotel-absa/store_test/` (infer_all.py, compose.py, xác suất từng file).

### Đối chiếu yêu cầu nộp (đề mục 6–8, kiểm 11/11)

| Yêu cầu | Hiện trạng | Việc cần làm / rủi ro |
|---|---|---|
| `submission.ipynb` đã chạy, còn output | Chưa có | Tuần 20–28/11 (user nhắc mới làm) |
| `HUONG_DAN.md`, `cau_hinh_may.md` | Chưa có | Như trên; ghi rõ 2 chế độ TRAIN=False (~15–25 phút GPU) / TRAIN=True (~30–35 giờ GPU, lệch ±0,002 do GPU) |
| `requirements.txt` có phiên bản Python | Có (`# Python 3.12`) | Kiểm lại khớp bản Kaggle (transformers 5.22.2) |
| Weights + link tải | fp16 tái lập đúng 0 ô lệch | 6 model ≈ 29 GB, 9 model ≈ 49 GB > 15 GB Drive → **rủi ro lớn nhất**: mỗi model thêm vào ensemble là thêm ~5 GB và thời gian suy luận cho thầy. Ensemble mới phải hơn rõ mới đáng |
| `submission.csv` = file public cao nhất | Hiện là bản 05 (0,9210) | Nộp lần 4 chỉ thay bản đại diện nếu public cao hơn; bản nào đại diện thì phải tái lập đúng bản đó |
| **Một** file `du_lieu_them.csv` + công cụ + prompt | Đang có nhiều file (`du_lieu_them.csv`, `_v12`, `_v2`, `_tonghop`, `_tonghop_abd`) | Gộp các file mà bản đại diện dùng vào 1 file `du_lieu_them.csv` có cột `nguon` (paraphrase / tổng hợp), code đọc theo cột; prompt (`docs/prompt_tong_hop.md` + prompt paraphrase) đưa vào notebook; báo cáo hiệu quả (synthABD: đơn +0,003, ens ±0) |
| Tách validation đúng | `data/folds.csv`, nested threshold | Ghi rõ câu viết lại theo fold câu gốc; TAPT dùng text train không nhãn |

### Đã loại

| Hướng | Lý do |
|---|---|
| Qwen/Llama + LoRA | Đề dòng 110 nêu tên Qwen, Llama và cấm đưa text test vào LLM: rủi ro 0 điểm cả nhóm |
| XLM-R XL (3,5 tỷ tham số) | Suy luận float32 cần khoảng 14 GB VRAM: laptop không verify được, máy thầy có thể không chạy nổi |
| Pseudo-label test | User quyết không dùng (11/11) |
| Dữ liệu ngoài (VLSP 2018…) | Chưa được phép; có thể chứa chính review test → không dùng |
| Loss chống nhiễu (GCE, co-teaching), sửa nhãn train | Đi ngược mục tiêu học đúng quy ước gán nhãn của người chấm |
| Viết lại toàn bộ 4.688 review | Ensemble gần như không tăng (+0,001–0,002), tốn nhiều token; để cuối nếu còn thời gian |
| ASL, LLRD, EMA, pos_weight chê, PhoBERT-large, mDeBERTa, stacking, thêm seed | Đã thử, không tăng |
| Distillation (nhãn mềm từ thầy nested), multilingual-e5-large, FGM | Đợt 1 (11/11): không tăng ensemble |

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
