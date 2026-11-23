# vi-hotel-absa — nhóm KPW2.18 (trên trang chấm: KPW2-NHOM18)

ABSA review khách sạn tiếng Việt, NLP Challenge môn **ELC3009 Khai phá dữ liệu Web**. Thành viên: Nguyễn Văn An (nhóm trưởng), Huỳnh Bá Thức, Trần Thị Anh Xuân.

> **Repo PRIVATE, có dữ liệu của thầy.** Không đổi sang public, không mời người ngoài nhóm, không chép dữ liệu đi nơi khác (xem mục 7).
> Cập nhật: 23/11/2026 tối. Nhật ký chi tiết nhất: [`docs/PLAN.md`](docs/PLAN.md) mục 0 (mới nhất ở trên cùng).

---

## 1. Tình hình (đọc phần này trước)

| | |
|---|---|
| **Hạn nộp** | **23:59 ngày 29/11/2026**. Top 3 chốt lúc 07:00 ngày 04/12 |
| **Bản đại diện hiện tại** | Lần nộp **#45, public 0,9389**. Nộp lúc 11:26 ngày 23/11, **ngoài repo, chưa có file và cách tạo**, cần thu về gấp (mục 6) |
| **Bản tốt nhất theo OOF** | Bản 49 (bản 21 + Qwen3.5-9B 60%), OOF nested **0,9288** trên 4.688 dòng; public 0,9221 |
| **Nhóm đầu bảng** | Khoảng 0,95 public |
| **Đang chạy** | 2 kernel trên `anhxuntrn`: Qwen3.5-9B + câu viết lại, fold 0, 1, 4. Dự kiến xong **~23h ngày 23/11** |
| **Kế tiếp** | Dựng bản 51 = bản 21 + Qwen3.5 gốc + Qwen3.5 câu viết lại. OOF kỳ vọng ~0,932–0,933 |

**Public chỉ có 220 mẫu nên rất nhiễu.** Bản 49 và 50 chỉ khác nhau 33 ô mà public lệch 0,0105. Hãy chọn mô hình theo **OOF nested trên 4.688 dòng**, không chọn theo public. Bảng xếp hạng lấy lần nộp có **public cao nhất** làm bản đại diện, và file đó **bắt buộc** phải tái lập được.

## 2. Bài toán và điểm

- Input là 1 review tiếng Việt. Output là **21 nhãn 0/1**: 7 khía cạnh × {`nhac`, `khen`, `che`}.
  7 khía cạnh: `nhan_vien`, `sach_se`, `vi_tri`, `phong`, `gia_tri`, `an_uong`, `tien_nghi`.
- **Điểm = trung bình F1 của 14 nhãn khen/chê** (macro). `nhac` không tính điểm.
- Test có 732 mẫu, gồm 220 public và 512 private. Xếp hạng cuối tính theo private.
- Private dưới 0,80 thì phần Kết quả được 0 điểm. Từ 0,80 trở lên, điểm tính theo thứ hạng (top 20% được 4,0).
- Quy ước nhãn (chê gồm cả "bình thường", "tạm được", góp ý…) ở [`CLAUDE.md`](CLAUDE.md) mục 1 và [`docs/quy_uoc_nhan.md`](docs/quy_uoc_nhan.md).

## 3. Hướng đã làm và kết quả chính

| Hướng | OOF nested | Ghi chú |
|---|---|---|
| TF-IDF + LinearSVC | 0,757 | Mốc ban đầu |
| PhoBERT / XLM-R-large + label-wise attention + câu viết lại | 0,90–0,915 | Từng model encoder |
| **Bản 21**: ensemble 12 encoder (PhoBERT, XLM-R-large), chê ×0,7 | **0,9221** | Public 0,9335. Tái lập 0/10.248 ô lệch |
| Qwen3-8B LoRA (Claude) | 0,90 | Không làm ensemble tăng |
| **Qwen3.5-9B-Base QLoRA (công thức Thức)** chạy riêng | 0,9190 | ~1,6 giờ/fold trên T4 |
| **Bản 21 + Qwen3.5 (60%)** → bản 49 | **0,9288** | P = 1,00 so với bản 21 |
| Qwen3.5 + câu viết lại, fold 2–3 | Riêng 0,9151 so với 0,9043 | Thêm vào bản ghép: 0,9206 → **0,9245** (P 0,97) |

**Đã thử, không giúp:**
- GLM-4-9B, BGE-M3.
- Qwen3.5 cấu hình v4 (max_len 448, lr 8e-5).
- Trọng số theo từng nhãn, stacking LR.
- Sửa nhãn train (relabel).
- Pseudo-label: không làm, theo quyết định của nhóm.

Bảng đầy đủ: [`experiments.csv`](experiments.csv), [`docs/KET_QUA.md`](docs/KET_QUA.md), [`submissions/public_summary.csv`](submissions/public_summary.csv).

## 4. Cấu trúc repo

```
src/                 logic: data, preprocess, models/, train, threshold, ensemble, evaluate
scripts/             lệnh chạy (train, make_submission, ens_*, combo_eval, perlabel_eval, reproduce, thuc_to_npz…)
configs/*.yaml       mỗi thí nghiệm encoder 1 file
llm_thuc/            code LLM của Thức (train_llm.py, infer_llm.py) + folds_thuc.csv + README công thức
kaggle/run_train.py  chạy train trên Kaggle (encoder và LLM của Claude)
data/                train.csv, test_blind.csv, folds.csv, du_lieu_them*.csv (câu viết lại), nhan_sua*.csv…
runs_nho/            output mọi run (oof.npy, test_probs.npy, config, metrics), KHÔNG có weights
dl_tmp/              output tải từ Kaggle (npz OOF của Thức trong dl_tmp/thuc/), gói tái lập, notebook đã đẩy
submissions/NN_*/    mỗi lần nộp: submission.csv, thresholds.json, NOTE.md (lệnh, commit, CV, public)
docs/                PLAN.md (nhật ký), KET_QUA.md, quy_uoc_nhan.md, các prompt LLM, phân tích lỗi
experiments.csv      log mọi run
CLAUDE.md            quy tắc dự án (đọc mục 3)
```

## 5. Chạy thử

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
ln -s runs_nho runs        # máy mới clone: src/ đọc output ở runs/

# Chấm OOF một bản ghép (CPU, vài phút)
python scripts/combo_eval.py q35=dl_tmp/thuc/thuc_f0.npz,dl_tmp/thuc/thuc_f1.npz,dl_tmp/thuc/thuc_f2.npz,dl_tmp/thuc/thuc_f3.npz,dl_tmp/thuc/thuc_f4.npz \
  -- "base:1" "base:0.4,q35:0.6"

# Dựng file nộp bản 21 + LLM (ghi submissions/<tên>/, tự chạy --kiem-tra)
python scripts/ens_llm.py --npz dl_tmp/thuc/thuc_f{0,1,2,3,4}.npz --alpha 0.6 --name 99_thu

# Kiểm tra định dạng trước khi nộp
python data/score_absa.py --kiem-tra submissions/<tên>/submission.csv data/test_blind.csv
```

- `base` = bản 21 (`runs/ens_19`). Mọi điểm đều tính **nested**: ngưỡng học trên 4 fold, chấm trên fold còn lại, chê ×0,7.
- Fold của nhóm nằm ở `data/folds.csv`. **LLM của Thức dùng cách chia khác**, ở `llm_thuc/folds_thuc.csv`. Dùng `scripts/thuc_to_npz.py` để đặt OOF đúng dòng.
- Train LLM: chạy trên Kaggle T4, xem [`llm_thuc/README.md`](llm_thuc/README.md). Máy nhóm trưởng (RTX 4050 6 GB) không chạy nổi LLM 9B.

## 6. Việc cần làm (ai nhận thì ghi tên vào đây)

1. **[GẤP] Thu file và cách tạo lần nộp #45 (0,9389).** Cần `submission.csv`, notebook/lệnh, weights (adapter LoRA). Đưa vào `submissions/45_*/` kèm NOTE.md. Không có thì bản đại diện không tái lập được, và phần Kết quả có nguy cơ bị 0 điểm.
2. Khi 2 kernel `anhxuntrn/absa-qwen35-9b-aug-f01` và `-aug-f4` xong:
   - Chuyển sang npz bằng `scripts/thuc_to_npz.py`.
   - Chấm bản 21 + v2 + aug trên 4.688 dòng.
   - Dựng bản 51. Chỉ nộp nếu OOF tăng rõ (≥ +0,003).
3. **Không chạy gì trên `anhxuntrn` cho tới khi 2 kernel trên xong**, vì chúng cần hết quota còn lại.
4. Quota Kaggle đặt lại (dự kiến thứ Bảy 28/11): chạy thêm seed hoặc model train trên toàn bộ dữ liệu. Mỗi fold ~1,6 giờ (v2) hoặc ~3,2 giờ (aug). Phải chừa giờ để xong trước 23:59 ngày 29/11.
5. Tái lập LLM: giữ adapter LoRA trong output các kernel `absa-qwen35-9b-*`, **không xóa trước khi đóng gói**. Suy luận lại trên T4 bằng `llm_thuc/infer_llm.py`.
6. Đóng gói zip `KPW2.18.zip` cho thầy: notebook đã chạy, code, weights (link Drive), `du_lieu_them.csv` và prompt. Danh sách đầy đủ ở `CLAUDE.md` mục 11.

**Tài khoản Kaggle** (notebook luôn để **private**):

| Tài khoản | Người | Wrapper CLI |
|---|---|---|
| `andrew1805` | An | `.venv/bin/kaggle` |
| `huynhtun812` | Thức | `scripts/kaggle3` |
| `anhxuntrn` | Xuân | `scripts/kaggle4` |

## 7. Quy tắc bắt buộc (vi phạm thì cả nhóm 0 điểm)

- **Không đưa text của `test_blind.csv` cho LLM hay trợ lý AI** (Claude, ChatGPT, trợ lý Kaggle…), và không in text test ra output notebook.
- Không dùng LLM hay API để gán nhãn test. Không gán tay test. Không tìm review gốc trên mạng. Không pseudo-label.
- **Thầy đã cho dùng LLM mã nguồn mở ≤ 9B do nhóm tự fine-tune** (23/11). Dữ liệu do LLM sinh ra phải lưu vào `du_lieu_them*.csv` kèm prompt (`docs/prompt_*.md`, `data/aug/prompt*.md`).
- **Cam kết với thầy (8/11):** dữ liệu chỉ dùng cho bài này. Không chia sẻ hay đăng tải cho người ngoài nhóm. Không tìm cách xác định người viết hay khách sạn.
  - Repo này private, chỉ thành viên nhóm, theo duyệt của nhóm trưởng ngày 23/11.
  - Kaggle chỉ để private. **Xóa dataset, kernel có dữ liệu và dữ liệu trong repo (cả lịch sử Git) sau khi xong môn.**
- Pipeline phải chạy lại được từ `train.csv` tới `submission.csv`, seed cố định. Mọi lần nộp phải có thư mục `submissions/NN_*` tương ứng.
- Mỗi thay đổi chỉ được giữ khi OOF nested tăng và bootstrap P(mới > cũ) ≥ 0,9.
