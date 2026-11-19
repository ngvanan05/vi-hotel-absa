# Bàn giao: kết quả đợt train lại R1–R5 (15–16/11/2026)

Tài liệu tự đủ để một agent khác tiếp tục. Không chứa review nào. Đọc kèm: `docs/BAO_CAO_QUY_TRINH.md`
(bối cảnh, mục 1–8), `docs/PLAN_R1_R5.md` (plan + checklist chi tiết), `experiments.csv` (mọi run, dòng `*_eval` là chấm nested).

## 1. Kết luận

- **Không hướng nào trong R1–R5 qua cổng.** Giữ **bản 05** làm đại diện (CV nested 0,9187, public 0,9210). Không nộp thêm.
- Mốc ensemble so sánh: **ens_10 = 0,9216** (6 model: `phobert_la_e10_aug`, `xlmr_large_mean_e10`, `xlmr_large_la_e10`,
  `xlmr_large_la_e15_aug_synthABD_w`, `xlmr_large_la_e15_s7`, `xlmr_large_aq2_e5_aug_w`; trộn đều, ngưỡng nested).
- Mốc PhoBERT đơn: nền `phobert_la_e10_aug` **0,9003** nested; `_r5b` (nền + norm_v2) **0,9019**.
- Cổng đã chốt trước (không đổi giữa chừng): giữ thay đổi nếu ΔCV nested ≥ +0,003 **và** bootstrap ghép cặp P ≥ 0,9;
  nộp nếu ensemble ≥ 0,9235 và P ≥ 0,9 so bản 05. Sàn nhiễu ±0,002 (chạy lại y hệt dao động ±0,0015 đơn, ±0,002 ensemble).

## 2. Bảng kết quả (CV nested, chấm trên nhãn gốc)

| Run | Thay đổi so với nền | nested | So mốc | Vào ens_10 (base 0,9216) | Kết luận |
|---|---|---|---|---|---|
| `phobert_la_e10_aug_r5` | norm_v2 + early stop theo AUC | 0,8952 | −0,0051 vs nền (P 0,002) | — | hồi quy |
| `phobert_la_e10_aug_r5pw` | như r5 + bỏ pos_weight | 0,8941 | −0,0011 vs r5 | — | loại |
| `phobert_la_e10_aug_r2` | như r5 + cond_nhac | 0,8971 | +0,0019 vs r5 (P 0,82) | thêm 0,9207 | (mốc lỗi, xem 3.2) |
| `phobert_la_e10_aug_r3` | như r5 + multiclass5 | 0,8991 | +0,0039 vs r5 (P 0,977) | thêm 0,9192 · thay 0,9195 | (mốc lỗi, xem 3.2) |
| `phobert_la_e10_aug_r5b` | **chỉ** norm_v2 (es F1) | **0,9019** | +0,0016 vs nền (P 0,81) | thay/thêm 0,9206 | dưới cổng, vô hại, giữ |
| `phobert_la_e10_aug_r2b` | norm_v2 + cond_nhac | 0,8994 | −0,0025 vs r5b | thêm 0,9204 | **R2 loại** |
| `phobert_la_e10_aug_r3b` | norm_v2 + multiclass5 | 0,8990 | −0,0029 vs r5b | thêm 0,9201 | **R3 loại** |
| `phobert_la_e10_aug_r1` | norm_v2 + nhãn sửa tay | 0,9019 | ±0,0000 vs r5b (P 0,46) | thay cả 2 R1: 0,9187 | **R1 loại** |
| `xlmr_large_la_e15_aug_synthABD_w_r1` | thành viên mạnh nhất ens_10 + norm_v2 + nhãn sửa | 0,9099 | −0,0049 vs bản gốc 0,9148 (P 0,006) | thay 0,9195 · thêm 0,9210 | **R1 loại** |

Các hướng: R1 làm sạch nhãn · R2 train điều kiện nhac→khen/chê (mask loss khen/chê theo nhãn nhac, suy luận p_nhac·p_cond)
· R3 softmax 5 lớp/khía cạnh {không nhắc, trung tính, khen, chê, cả hai} · R4 model mức mệnh đề (**chưa code**)
· R5 sửa nhỏ: norm_v2, early stop AUC, pos_weight none.

## 3. Phát hiện quan trọng (có bằng chứng)

### 3.1. Early stopping theo mean ROC-AUC là hồi quy −0,0067
`_r5` (norm_v2 + es AUC) 0,8952 so với `_r5b` (chỉ norm_v2) 0,9019. Truy bằng `best_epoch` trong `runs/<run>/fold*.json`:
nền chọn epoch [8, 4, 5, 10, 9], es AUC chọn [10, 4, 6, **5**, **3**]. AUC phẳng sớm trong khi F1 các nhãn hiếm còn tăng
thêm 4–6 epoch. **Giữ early stopping theo F1@0,5 như cũ.**

### 3.2. Một kết luận "qua cổng" đã từng là ảo
Ngày 15/11, `_r3` được báo +0,0039 (P 0,977) — nhưng so với mốc `_r5` đang bị es AUC làm yếu. So công bằng (cùng es F1,
`_r3b` vs `_r5b`) thì multiclass5 **kém** −0,0029. Bài học quy trình: mốc mới phải tự chứng minh ≥ nền trước khi làm mốc
cho nhánh khác; mỗi run chỉ đổi một thứ (R5 gộp 2 thay đổi nên mất một đợt GPU mới tách được).

### 3.3. Vì sao làm sạch nhãn (R1) không thể ăn điểm theo cách đã làm
- Lọc ô nghi sai: OOF trung bình 6 model ens_10, p > 0,9 mà y = 0 hoặc p < 0,1 mà y = 1 → 578 ô/479 review
  (`scripts/flag_nhan.py`). Claude đề xuất 216 ô sửa (`scripts/build_de_xuat.py`), user duyệt từng ô
  (`scripts/gan_nhan.py`) → **193 ô đổi thật trên 178 review** (0→1: 170, 1→0: 23). User đồng ý đề xuất 192/216 (89%).
- Nhãn sửa chỉ áp vào loss phần train mỗi fold (`relabel: true`, `src/data.py::apply_relabel`, khớp cả câu viết lại theo
  `source_id`); mọi phép chấm vẫn trên nhãn gốc.
- **Chẩn đoán:** ở chính 193 ô đó, model train trên **nhãn gốc** đã đoán đúng theo nhãn sửa **95–100%** (OOF: PhoBERT
  `_r5b` 95,3%, XLM-R synthABD_w 100%). Tiêu chí lọc "model cãi nhãn" chỉ chọn ra ô model **vốn đã biết** → nhãn sai ở đó
  không làm model học lệch, sửa không thêm thông tin. Nhiễu gây hại thật là ô nhãn sai **mà model cũng sai theo** — cách
  lọc này không thấy được. Thêm nữa, chấm trên nhãn gốc nên chính các ô đã sửa không bao giờ được tính điểm.
- XLM-R `_r1` gộp relabel + norm_v2 nên −0,0049 chưa tách; không đáng thêm GPU vì cơ chế trên.

### 3.4. Quan sát khi đọc 474 review bị lọc (dùng cho phân tích lỗi)
Nhóm "nghi gán nhầm" (model chắc 0, nhãn 1) phần lớn là **nhãn đúng, model trượt**: teencode ("bửn", "csvc", "bị chém"),
review không dấu, review dài nhiều khía cạnh, giọng mỉa mai. Nhóm "nghi sót" (model chắc 1, nhãn 0) phần lớn là người gán
sót thật: ý nằm giữa câu liệt kê, góp ý (P7), "tạm/tương đối" (P2), phụ thu (A18), "khách sạn cũ" → tien_nghi (A12).
Vùng lưỡng lự thật: `phong` ↔ `tien_nghi` (23/24 ô user bác đề xuất nằm ở ca ranh giới).

### 3.5. DAPT (MLM trên corpus review khách sạn) — đã xét và loại
Bản hợp luật (MLM trên chính train = TAPT, `src/tapt.py`) đã thử trước đó: ±0,001. Bản đủ mạnh cần corpus ngoài cỡ trăm MB,
tức cào Agoda/Booking — đúng nguồn dữ liệu đề → rủi ro kéo về review của test (rò rỉ = 0 điểm) + nhóm đã quyết không dùng
dữ liệu ngoài khi chưa hỏi thầy.

## 4. Thay đổi code còn lại trong repo (đều mặc định TẮT, run cũ tái lập nguyên vẹn)
- `src/preprocess.py`: `normalize(text, v2=False)` — v2 không gộp lặp chữ số ("500.000" v1 thành "500.0"), chuẩn dấu
  kiểu cũ/mới (hoà→hòa, có chặn "quý").
- `src/train.py`: khóa config `norm_v2`, `es_metric: auc`, `relabel`, `cond_nhac`, `multiclass5`, `pos_weight: none`;
  `predict_ids(..., groups)` cho softmax; `to_cols` quy đổi multiclass5/cond_nhac về 21 cột.
- `src/models/transformer.py`: head LA nhận `n_out` bất kỳ chia hết 7. `src/predict.py`: truyền `sm_groups`.
- `src/data.py`: `load_relabel`, `apply_relabel`.
- Scripts: `flag_nhan.py`, `build_de_xuat.py`, `gan_nhan.py`, `xuat_nhan_sua.py`, `xem_tu_quyet.py` (2 cái cuối in text
  → user tự chạy). `scripts/kaggle_prepare.sh` nay chép cả `data/du_lieu_them*.csv` và `nhan_sua.csv`.

## 5. Dữ liệu dẫn xuất (trong `data/`, gitignore, không commit)
`nhan_nghi_ngo.csv` (578 ô lọc), `nhan_sua_de_xuat.csv` (đề xuất + lý do), `nhan_sua.csv` (quyết định user: id, cot,
y_moi, ghi_chu), `nhan_sua_bao_cao.csv` (193 ô đổi thật, không text), `nhan_sua_tu_quyet.csv` (24 ô user khác đề xuất),
`train_nhan_sua.csv` (train đầy đủ đã áp nhãn sửa, CÓ text). Khai báo phương pháp: `docs/prompt_gan_nhan.md`.

## 6. Hạ tầng và bẫy đã gặp
- Kaggle acc1 `andrew1805` (`.venv/bin/kaggle`). Kernel train17–20 đã dùng. Dataset `absa-kpw218-data` hiện đủ 11 file.
- **`kaggle datasets version` THAY TOÀN BỘ dataset** — thiếu file trong `dist/` là phiên bản mới mất file (train19 lỗi vì vậy).
- **Đẩy kernel ngay sau khi version dataset có thể gắn nhầm phiên bản cũ** dù `datasets status` báo ready (train20 v1 lỗi).
  Kiểm `kaggle datasets files` thấy đủ file rồi mới push.
- Tải output: `kaggle kernels output <kernel> -p <dir> --file-pattern '(oof\.npy|test_probs\.npy|metrics\.json|config\.json|train_log\.csv|fold[0-9]\.json|experiments\.csv|\.log)'`
  (bỏ weights 2,6 GB/run). Output chỉ tải được khi cả kernel xong.
- **Quy tắc user (CLAUDE.md toàn cục):** mọi thao tác thay đổi Kaggle/server (version dataset, push kernel, xóa…) phải hỏi
  và được đồng ý rõ **mỗi lần**, nêu lệnh chính xác + ảnh hưởng. Lệnh chỉ đọc (status, files, output) không cần hỏi.
- Đĩa: `dl_tmp/train17` còn ~10 GB weights của run đã trượt (user chưa quyết xóa).

## 7. Việc còn mở (chưa ai làm)
- R4 (model mức mệnh đề, dùng 16.044 cụm bằng chứng S2) — chưa code; mọi hướng tương tự trước đều "đơn tăng, ensemble không".
- Nếu muốn đánh nhiễu nhãn kiểu khác: cần cách tìm ô sai mà model cũng sai (ví dụ review gần trùng nhưng nhãn lệch —
  báo cáo mục 6 đo được near-dup chỉ trùng nhãn 91–94%), không phải lọc theo "model cãi nhãn".
- Đóng băng kỹ thuật 20/11, hạn nộp 29/11. Bản 05 đã tái lập từng byte (`scripts/reproduce.py`).
