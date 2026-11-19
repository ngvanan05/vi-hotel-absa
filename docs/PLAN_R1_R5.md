# PLAN R1–R5: train lại nhắm nhiễu nhãn + đa dạng ensemble (15/11 → đóng băng 20/11)

Ghi 15/11 (Fable 5), user đã duyệt hướng. Nền tảng: chẩn đoán `docs/BAO_CAO_QUY_TRINH.md` mục 6
(611 ô cả 6 model cùng sai; near-dup chỉ trùng nhãn 91–94%; 66% ô sai ở review ≥ 3 khía cạnh;
FP nhãn yếu 51–86% là "khía cạnh không được nhắc"). Kết luận: nút thắt là **nhãn train + thiếu đa dạng ensemble**,
không phải sức mạnh model đơn. Bản đại diện hiện tại: **05 (CV nested 0,9187, public 0,9210)**; mốc so sánh ensemble: **ens_10 (0,9216)**.

## 0. Nguyên tắc xuyên suốt (chốt trước, không đổi giữa chừng — chống quá khớp OOF)

- **Sàn nhiễu ±0,002.** Mọi chênh lệch ≤ 0,002 coi là hòa, không bàn.
- **Cổng model đơn** (so `phobert_la_e10_aug` nền 0,8995): giữ nếu ΔCV nested ≥ **+0,003** và P ≥ 0,9 (bootstrap ghép cặp, `scripts/compare.py`).
- **Cổng ensemble**: thay/thêm vào ens_10 bằng `scripts/ens_eval.py`, giữ nếu ΔCV ≥ **+0,003** và P ≥ 0,9. KHÔNG chọn tham lam, KHÔNG dò trọng số — trộn đều mọi model qua cổng.
- **Cổng nộp**: CV nested ≥ **0,9235** và P ≥ 0,9 so với bản 05 → nộp đúng 1 lần. Không đạt → giữ 05 làm đại diện, không đốt lần nộp.
- Mỗi lần chỉ đổi một thứ so với config nền. Mọi run ghi `experiments.csv` như cũ.
- Đánh giá luôn chấm trên **nhãn gốc** `data/train.csv` (kể cả run R1 train bằng nhãn sửa).
- Thứ tự ưu tiên khi thiếu giờ: **R1 > R2 > R5 > R3 > R4**.

## 1. Việc code (D0, 15–16/11, 0 GPU) — Claude làm, user duyệt diff

### R1 — làm sạch nhãn có mục tiêu
1. `scripts/flag_nhan.py`: từ OOF blend của ens_10 (`runs/ens_10/oof.npy`), xuất `data/nhan_nghi_ngo.csv`
   gồm `id, nhan (1/14 nhãn chính), y_goc, p_oof, huong (FP_nghi/FN_nghi)`, lọc `p > 0,9 & y=0` hoặc `p < 0,1 & y=1`,
   sắp theo |p − y| giảm dần, kèm cột trống `y_moi, ghi_chu`. Ước lượng ~250–450 ô. Claude KHÔNG đọc text — chỉ id + số.
2. User mở train.csv theo id, gán lại theo `docs/quy_uoc_nhan.md`, điền `y_moi` (bỏ trống = giữ nguyên),
   lưu thành `data/nhan_sua.csv` (chỉ các dòng có sửa; commit được vì chỉ chứa id + nhãn, không text).
   **Quy tắc gán lại:** chỉ sửa lỗi rõ so với quy ước đa số của người gán gốc; chỗ lưỡng lự thật (điều hòa: phong hay tien_nghi) → GIỮ NGUYÊN.
3. `src/data.py`: hàm `apply_relabel(df)` đọc `nhan_sua.csv`, bật bằng config `relabel: true`.
   Trong `src/train.py` chỉ áp vào **y của hàng train của fold** (y validation và mọi phép chấm giữ nhãn gốc).
   Nhớ luật `nhac = max(nhac, khen, che)` sau khi sửa.
4. Khai báo trong báo cáo: số ô sửa, cách lọc, ai gán (mục "làm sạch nhãn" — đề cho phép, phải khai).

### R2 — train điều kiện nhac → khen/chê
- Config `cond_nhac: true`. Trong `train_fold`: loss khen/chê nhân mask `y_nhac=1` theo từng khía cạnh
  (21 cột: cột nhac giữ loss như cũ). Suy luận: `p_khen_final = p_nhac × p_khen`, `p_che_final = p_nhac × p_che`
  (áp trong `src/train.py` lẫn `src/predict.py` trước khi lưu `oof.npy`/`test_probs.npy` để mọi script hạ nguồn không đổi).
- Khác "cổng nhac" hậu xử lý đã thử (thất bại): ở đây head khen/chê được HỌC chỉ trên câu có nhắc.

### R3 — softmax 4 lớp/khía cạnh (model đa dạng)
- Config `multiclass4: true`: head LA ra Linear(hidden, 4)/khía cạnh, softmax {không, khen, chê, cả_hai},
  loss CE với class weight 1/sqrt(tần suất). Quy về 21 cột xác suất: `khen = p_khen + p_ca_hai`,
  `che = p_che + p_ca_hai`, `nhac = 1 − p_khong` → mọi thứ hạ nguồn (ngưỡng, ensemble) không đổi.

### R4 — model mức mệnh đề (dùng lại bằng chứng S2 theo cách khác)
- `scripts/build_clause.py`: tách mỗi review thành mệnh đề theo `[.!?;\n…] và ","` (giữ mệnh đề ≥ 3 từ, không thì nhập vào mệnh đề trước);
  mệnh đề mang nhãn k=1 nếu chứa ≥ 70% ký tự của một cụm bằng chứng của nhãn k (`data/du_lieu_them_bang_chung.csv`);
  nhac theo max(khen, che) của mệnh đề + cụm nhac nếu có. Lưu cache tạm (không commit — dẫn xuất từ train).
- Config `clause: true`: train như model thường trên hàng mệnh đề; suy luận: dự đoán từng mệnh đề của review (train OOF lẫn test)
  rồi **gộp max** theo review → `oof.npy` 4688×21 chuẩn. Backbone PhoBERT (câu ngắn, rẻ).
- Vì sao làm lại dù S2 cũ trượt: S2 cũ là loss phụ chung encoder → lỗi vẫn tương quan; đây đổi cấu trúc suy luận
  (max-mệnh-đề khớp ngữ nghĩa "có ≥ 1 lời khen/chê"), kỳ vọng ở đa dạng, không ở điểm đơn.

### R5 — sửa hệ thống nhỏ (gộp vào mọi run mới)
- `normalize_v2` (config `norm_v2: true`): gộp ký tự lặp **bỏ qua chữ số** (sửa bug "500.000"→"50.0");
  chuẩn hóa dấu kiểu cũ/mới về một kiểu (bảng thay thế òa/óa/ỏa/õa/ọa, òe/…, ùy/… ↔ oà/oé/uỳ…).
- Early stopping theo **mean ROC-AUC 14 nhãn** (config `es_metric: auc`, mặc định mới) thay F1@0,5.
- Tùy chọn `pos_weight: none` — thử 1 run xem calibration tốt hơn có lợi cho ngưỡng + ensemble không.
- XLM-R max_len **320** (chỉ ở bước D3, đo lại VRAM/thời gian 1 fold trước).

## 2. Lịch chạy và ngân sách GPU (quota 3 acc × ~30 h/tuần, reset 17/11)

| Ngày | Việc | Lệnh chính | GPU |
|---|---|---|---|
| **D0 15–16/11** | Code mục 1 + test local `--limit 400 --folds 0 --epochs 1`; chạy `flag_nhan.py`; **user gán lại nhãn** (việc tay, ~2–4 giờ, làm song song) | `python scripts/train.py --config ... --limit 400 --folds 0 --epochs 1` | 0 (laptop) |
| **D1 16–17/11** | 5 run PhoBERT LA 5 fold trên acc còn quota: ① `phobert_la_e10_aug_r5` (nền mới: norm_v2 + es_auc — làm MỐC); ② `_r1` (relabel); ③ `_r2` (cond_nhac); ④ `_r1r2`; ⑤ `_r3` (multiclass4). Mỗi run ~30 phút | `python scripts/compare.py` từng run vs mốc ① | ~3 h T4 |
| **D1 tối** | Chấm cổng đơn; R4 (clause) nếu ② ③ ⑤ xong sớm; thử ⑥ `pos_weight: none` nếu còn giờ | `scripts/ens_eval.py base=<ens_10> "thử:−phobert_la_e10_aug,+<run mới>"` | ~1 h |
| **D2 17/11 (quota mới)** | Port **tối đa 2** biến thể qua cổng lên XLM-R large LA e15 aug (max_len 320): ví dụ `xlmr_large_la_e15_aug_r1r2` + seed 7. 3–3,5 h/run, chạy song song 2 acc | như các config xlmr hiện có + khóa mới | 7–14 h |
| **D3 18/11** | Ghép ensemble: ens_10 thay các thành viên bằng bản r_; nếu R3/R4 qua cổng ensemble thì THÊM (không thay). Chốt tập theo cổng mục 0. Train `_full` cho model mới (epoch = trung vị best epoch, **×2 seed lấy trung bình**) | `ens_eval.py`, `scripts/train.py` config `_full` | 6–10 h |
| **D4 19/11** | `make_submission.py` → `--kiem-tra` → đóng gói weights (`pack_weights.py`) → `reproduce.py` đối chiếu từng byte trên laptop → **nộp nếu qua cổng nộp** → NOTE.md + experiments.csv | | 2 h + laptop |
| **D5 20/11** | Dự phòng trượt lịch / verify. Đóng băng. | | — |

Tổng dự kiến 20–30 h T4 — dư so với quota. Nếu D1 **không run nào qua cổng đơn**: dừng toàn bộ, giữ bản 05, chuyển giờ sang báo cáo (kịch bản này cũng là kết quả: ghi vào phần so sánh hướng).

## 3. Kỳ vọng và xác suất (ước lượng thật, không lạc quan hóa)

| Nguồn | Kỳ vọng CV | P(qua cổng) |
|---|---|---|
| R1 nhãn sạch | +0,003–0,008 | ~50% |
| R2 điều kiện | +0,002–0,005 đơn; chuyển được vào ensemble nhờ đổi cấu trúc lỗi | ~40% |
| R3/R4 đa dạng | +0,001–0,003 ensemble | ~30% |
| R5 es_auc + norm_v2 | +0,001–0,003 | ~50% |
| **Tổng nếu thuận** | **CV 0,922–0,928** | P(CV ≥ 0,9235 để nộp) ~45–55% |

Không coi public 0,9263 của nhóm khác là mục tiêu (phần lớn là nhiễu 220 mẫu + winner's curse — phân tích 15/11).

## 4. Luật và tái lập (nhắc lại cho các bước mới)

- Claude không đọc text train (trừ 3 ngoại lệ đã duyệt); R1: Claude chỉ xuất id + xác suất, **user** đọc và gán.
- `data/nhan_sua.csv` (id + nhãn, không text) commit được; cache mệnh đề R4 và mọi file dẫn xuất chứa text: KHÔNG commit, nộp kèm zip.
- Mọi khóa config mới phải vào `runs/<name>/config.yaml` để `reproduce.py` chạy đúng; seed cố định như cũ.
- Khai báo trong báo cáo: làm sạch nhãn (số ô, quy trình), cách dùng cụm bằng chứng cho R4.

## 5. Checklist chốt (tick khi xong)

- [x] D0 (15/11): code R1–R5 xong, qua unit test + smoke GPU local (r5/r2/r3/r1, 400 dòng 1 epoch).
      Khóa config mới: `norm_v2`, `es_metric: auc`, `relabel`, `cond_nhac`, `multiclass5`, `pos_weight: none`.
      6 config `configs/phobert_la_e10_aug_r*.yaml`. `data/nhan_nghi_ngo.csv` đã xuất: **578 ô nghi ngờ,
      479 review, 574 ô cả 6 model cùng ngược nhãn**; nhiều nhất tien_nghi (138), phong (117) — khớp chẩn đoán.
      Ghi chú kỹ thuật: r2 (cond_nhac) có F1@0,5 ≈ 0 ở epoch đầu là bình thường (xác suất đã nhân cổng), AUC mới là thước; R4 (mệnh đề) chưa code, chỉ làm nếu D1 còn giờ.
- [x] D0b (15/11 tối, ngoại lệ nhóm trưởng duyệt — đã ghi CLAUDE.md 3.8): Claude đọc 572 ô / 474 review bị lọc
      (trừ 11 id), đề xuất từng ô theo `docs/quy_uoc_nhan.md` → `data/nhan_sua_de_xuat.csv`
      (**186 đề xuất →1, 30 đề xuất →0, 356 giữ nguyên**; sinh lại: `scripts/build_de_xuat.py`).
      Khai báo phương pháp: `docs/prompt_gan_nhan.md`. Quan sát quan trọng cho phân tích lỗi: nhóm "nhầm?"
      (model chắc 0 mà nhãn 1) đa số là NHÃN ĐÚNG, model trượt vì teencode/không dấu/review dài/mỉa mai —
      đúng chẩn đoán mục 6 BAO_CAO; nhóm "sót?" (model chắc 1 mà nhãn 0) đa số là người gán sót thật.
- [ ] D0c: user duyệt đề xuất bằng `python scripts/gan_nhan.py` (hiện đề xuất + lý do, phím `d` = đồng ý) → `data/nhan_sua.csv`
- [x] **D1a XONG (15/11 tối, Opus 5): cả 4 run TRƯỢT, và R5 là hồi quy.** Kernel `absa-kpw218-train17` chạy xong,
      tải file nhỏ bằng `--file-pattern` (bỏ weights 1,7 GB/run), chép vào `runs/`, chấm nested + bootstrap:

      | Run | nested | vs nền 0,9003 | vs mốc r5 | ens_10 (base 0,9216) | Kết luận |
      |---|---|---|---|---|---|
      | `_r5` (norm_v2 + es_auc) | 0,8952 | **−0,0051 (P 0,002)** | — | — | **HỒI QUY, bỏ es_auc** |
      | `_r2` (cond_nhac) | 0,8971 | −0,0032 | +0,0019 (P 0,82) | thêm 0,9207 (P 0,18) | trượt cả 2 cổng |
      | `_r3` (multiclass5) | 0,8991 | −0,0012 | **+0,0039 (P 0,977)** | thêm 0,9192 (P 0,00) · thay 0,9195 (P 0,02) | qua cổng đơn, **trượt ensemble** |
      | `_r5pw` (pos_weight none) | 0,8941 | −0,0062 | −0,0011 (P 0,28) | — | LOẠI hẳn |
      | thêm cả 4 vào ens | — | — | — | 0,9180 (P 0,00) | — |

      **Nguyên nhân R5 hồi quy (đã truy ra bằng `best_epoch`):** early stop theo AUC chọn epoch quá sớm —
      fold3 epoch 5 (nền 10), fold4 epoch 3 (nền 9). AUC phẳng trước khi F1 của nhãn hiếm còn tăng, nên dừng
      theo AUC cắt mất 4–6 epoch tinh chỉnh. Giả thuyết "F1@0,5 lệch tiêu chí" của Fable 5 SAI về hướng tác động.
      → **Bỏ `es_metric: auc` khỏi mọi config** (đã xoá khỏi `_r1`, `_r1r2`). `norm_v2` chưa tách được
      (R5 đổi 2 thứ cùng lúc — vi phạm nguyên tắc mục 0), nên có `_r5b` để tách.
      Bài học quy trình: mốc mới phải tự chứng minh ≥ nền TRƯỚC khi dùng làm mốc cho nhánh khác.
- [x] **D1b-1 XONG (16/11): R2 và R3 LOẠI; norm_v2 trung tính-dương.** Kernel `absa-kpw218-train18`, cả 3 run dùng es F1.

      | Run | nested | vs nền 0,9003 | vs mốc r5b | ens_10 (base 0,9216) | Kết luận |
      |---|---|---|---|---|---|
      | `_r5b` (CHỈ norm_v2) | **0,9019** | +0,0016 (P 0,81) | — | thay 0,9206 · thêm 0,9206 (P 0,11) | dưới cổng nhưng vô hại → **giữ norm_v2**, làm mốc cho `_r1` |
      | `_r2b` (cond_nhac) | 0,8994 | −0,0009 (P 0,33) | −0,0025 | thêm 0,9204 (P 0,10) | **R2 LOẠI** |
      | `_r3b` (multiclass5) | 0,8990 | −0,0013 (P 0,25) | −0,0029 | thêm 0,9201 (P 0,03) | **R3 LOẠI** |

      **Hai bài học ghi lại cho báo cáo:**
      1. `es_auc` làm mất −0,0067 (so `_r5` 0,8952 với `_r5b` 0,9019, cùng norm_v2) — xác nhận chẩn đoán hôm 15/11.
      2. Kết luận "`_r3` qua cổng đơn +0,0039 (P 0,977)" hôm 15/11 là **ẢO**: nó chỉ hơn một mốc đang bị lỗi.
         So công bằng (cùng es F1) thì softmax 5 lớp **kém** sigmoid −0,0029. Đây đúng là rủi ro quá khớp
         khi chọn mốc mà báo cáo mục Q4 đã cảnh báo — nay có bằng chứng thực nghiệm trong chính dự án.
      → Còn lại **R1 (làm sạch nhãn) là hướng duy nhất chưa bị bác bỏ**. R4 (mức mệnh đề) chưa code, ưu tiên thấp.
- [x] **D1b-2 XONG (16/11): R1 TRƯỢT cả hai cổng.** (train19, train20 v1 lỗi thiếu `du_lieu_them.csv`; train20 v2 chạy được.)
      Nhãn sửa đã áp đúng (log: 212 ô trong file → 300 ô gồm câu viết lại). Chấm trên nhãn gốc:

      | Run | nested | So mốc | ens_10 (base 0,9216) |
      |---|---|---|---|
      | PhoBERT `_r1` | 0,9019 | = `_r5b` 0,9019 (P 0,46) | thay cả 2: 0,9187 |
      | XLM-R `_r1` | 0,9099 | **−0,0049** so bản gốc 0,9148 (P 0,006) | thay 0,9195 · thêm 0,9210 (P 0,25) |

      **Chẩn đoán vì sao R1 không thể ăn điểm (kiểm trên OOF, 0 GPU):** ở 193 ô đã sửa, các model train trên nhãn GỐC
      đã đoán đúng theo nhãn sửa **95–100%**. Vì các ô được lọc đúng theo tiêu chí "model cãi nhãn với p > 0,9", phương pháp
      lọc chỉ chọn ra những ô model **vốn đã biết** — nhãn sai ở đó không làm model học lệch, nên sửa không thêm thông tin.
      Nhiễu nhãn gây hại thật là ô sai mà model cũng sai theo — cách lọc này không nhìn thấy được.
      XLM-R `_r1` gộp relabel + norm_v2 nên phần −0,0049 chưa tách được; nhưng vì PhoBERT cùng cặp thay đổi chỉ ra 0,0000
      và cơ chế trên, không đáng tốn thêm GPU để tách.
      → **Kết luận đợt R1–R5: không hướng nào qua cổng.** Theo quy tắc mục 2 plan: dừng, **giữ bản 05** làm đại diện.
- [ ] D1: đủ 6 run PhoBERT + bảng cổng đơn (ghi vào PLAN.md mục 0)
- [ ] D2: ≤ 2 config XLM-R large chạy xong
- [ ] D3: ensemble mới qua/trượt cổng — quyết định nộp hay giữ 05
- [ ] D4: reproduce 0 ô lệch; nộp (nếu có) + lưu `submissions/<NN>/`
