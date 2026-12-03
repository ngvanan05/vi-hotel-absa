# vi-hotel-absa: phân tích cảm xúc theo khía cạnh cho review khách sạn tiếng Việt

Bài nhóm **KPW2.18** môn ELC3009 Khai phá dữ liệu Web (ĐH Kinh tế Đà Nẵng, ABSA Hackathon 2026).

| Thành viên | Mã SV |
|---|---|
| Trần Thị Anh Xuân | 231124029244 |
| Nguyễn Văn An (nhóm trưởng) | 231121514101 |
| Huỳnh Bá Thức | 241124029240 |

> Repo **private** và có dữ liệu của giảng viên. Không đổi sang public, không mời người ngoài nhóm, không chép dữ liệu đi nơi
> khác. Xóa dữ liệu (cả lịch sử) hoặc xóa repo sau khi có điểm.

## Kết quả

| | |
|---|---|
| Mô hình nộp | Qwen3.5-9B-Base fine-tune QLoRA, 20 adapter (5 fold × 4 seed) |
| ABSA-F1 kiểm định chéo (OOF 5 fold) | **0,926** (KTC 95% bootstrap 0,922 đến 0,931) |
| ABSA-F1 công khai (220 mẫu) | **0,9465** (lần nộp #72, nộp lại ở #100) |
| Chạy lại trên Colab T4 miễn phí | khớp **100,00%** ô nhãn với `submission.csv`, khoảng 60 phút, RAM tối đa 7,7/12 GB |
| Bài nộp giảng viên | `nop/dist/KPW2.18.zip` (dựng bằng `scripts/dong_goi_nop.sh`), đã nộp 03/12/2026 |

## Bài toán

Mỗi review tiếng Việt cần 21 nhãn 0/1: 7 khía cạnh (nhân viên, sạch sẽ, vị trí, phòng, giá trị, ăn uống, tiện nghi) × {nhắc,
khen, chê}. Điểm là trung bình F1 của 14 nhãn khen/chê. Train có 4.688 review, test 732 (220 công khai, 512 riêng tư); điểm cuối
do giảng viên chạy `KPW2.18.py` trên bộ chấm riêng. Quy ước nhãn ở [`docs/quy_uoc_nhan.md`](docs/quy_uoc_nhan.md).

## Mô hình

- **Đầu vào:** prompt cố định `"Đánh giá khách sạn: {review} / Phân loại khen/chê theo 7 khía cạnh: ..."`, tối đa 320 token
  (review dài giữ 60% đầu và 40% cuối). Tiền xử lý chỉ chuẩn hóa NFC và khoảng trắng.
- **Kiến trúc:** `Qwen/Qwen3.5-9B-Base` (phần văn bản) cộng một lớp tuyến tính 21 đầu ra trên token cuối, sigmoid, BCE.
- **QLoRA:** mô hình gốc nạp 4-bit NF4, LoRA r = 32 trên mọi lớp chiếu, 3 epoch, giữ checkpoint có ABSA-F1 validation cao nhất.
  Mỗi adapter khoảng 1,8 giờ trên Kaggle T4, tổng 35,4 giờ GPU.
- **Dự đoán:** trung bình xác suất 20 adapter, 21 ngưỡng riêng chọn trên OOF; khen hoặc chê bằng 1 thì nhắc bằng 1.

## Chạy lại (Google Colab, GPU T4)

```python
!wget -O KPW2.18.pkl "https://drive.usercontent.google.com/download?id=1HpIOMC_tUmEmUf32bBr5XSA0lYGC8RIt&export=download&confirm=t"
# chép nop/KPW2.18.py, nop/requirements.txt và file dữ liệu vào cùng thư mục
!pip install -q -r requirements.txt
!python KPW2.18.py test_blind.csv ket_qua.csv --doi-chieu submission.csv
```

Chi tiết từng bước và các cảnh báo bình thường: [`nop/HUONG_DAN.md`](nop/HUONG_DAN.md). Notebook chạy thử dựng sẵn:
[`nop/thu3_colab.ipynb`](nop/thu3_colab.ipynb).

## Các hướng đã thử

Cùng một validation (OOF 4.688 dòng, ngưỡng chọn lồng). Bảng đầy đủ 13 hướng ở mục 3 của [`submission.ipynb`](submission.ipynb).

| Hướng | ABSA-F1 OOF | Công khai |
|---|---|---|
| TF-IDF + hồi quy logistic | 0,752 | |
| PhoBERT-base + label-attention | 0,899 | |
| XLM-R-large + label-attention | 0,905 | |
| Ensemble 12 encoder (PhoBERT, XLM-R) | 0,923 | 0,9335 |
| Qwen3-8B QLoRA, 25 adapter | 0,924 | |
| **Qwen3.5-9B QLoRA, 20 adapter (nộp)** | **0,926** | **0,9465** |
| Qwen3.5 + prompt quy ước + XLM-R | 0,930 | 0,9388 |
| Ghép cột 8 nguồn (#92) | 0,928 | 0,9567 |

## Những điều rút ra

1. **OOF trên train không chuyển nguyên sang test.** Train lấy dư lời chê. Mọi tổ hợp thêm thành phần vào Qwen3.5 đều có OOF
   nhỉnh hơn nhưng điểm công khai thấp hơn, và toàn bộ phần chênh nằm ở nhãn chê. Bốc thử 220 dòng từ OOF cho thấy chênh lệch
   như vậy chỉ có khoảng 2% khả năng là nhiễu, nên nhóm chọn mô hình đơn giản nhất được cả hai nguồn ủng hộ.
2. **Ghép cột theo điểm công khai là học thuộc 220 mẫu.** Bản #92 có điểm công khai cao nhất (0,9567), nhưng mô phỏng chia
   220/512 trên OOF cho thấy cách ghép này làm điểm riêng tư giảm trong 76% số lần. Nó cũng cần khoảng 64 GB trọng số.
3. **Mô hình nộp phải chạy được ở máy người chấm.** Thử trên một phiên Colab mới bắt được lỗi mà Kaggle không thấy:
   `pip install torch==2.11.0` để nguyên torchvision cài sẵn của Colab, làm `import peft` lỗi `torchvision::nms`. Sửa bằng
   cách ghim `torchvision==0.26.0`.
4. **Đóng gói file lớn vào một pickle mà không tràn RAM.** `KPW2.18.pkl` gồm nhiều bản ghi pickle nối tiếp; `nap_model` lập chỉ
   mục vị trí và chỉ đọc adapter khi cần, nên 6,4 GB vẫn chạy trên máy 12 GB RAM.

## Cấu trúc repo

```
nop/                  bài nộp: KPW2.18.py, requirements.txt, HUONG_DAN.md, KPW2.18.docx, notebook chạy thử Colab
submission.ipynb      báo cáo đã chạy: log huấn luyện, so sánh mô hình, chỉ số tin cậy, chi phí, phân tích lỗi
submissions/          mỗi lần nộp: submission.csv, ngưỡng, NOTE.md (v21w_02_q35 = bản nộp cuối)
llm_thuc/v19/         code huấn luyện và suy luận LLM (train_llm.py, infer_llm.py), log và xác suất OOF/test
scripts/              build_pkl.py, make_notebook.py, make_docx.py, dong_goi_nop.sh, bao_cao.py, các phân tích
src/, configs/        pipeline encoder (PhoBERT, XLM-R) và TF-IDF
docs/                 PLAN.md (nhật ký đầy đủ), KET_QUA.md, quy ước nhãn, phân tích lỗi
GuiSV/                thông báo nộp bài và mẫu KPWX.Y.py, KPWX.Y.docx của giảng viên
```

Nhật ký quyết định theo thời gian: [`docs/PLAN.md`](docs/PLAN.md) (mới nhất ở trên cùng).
