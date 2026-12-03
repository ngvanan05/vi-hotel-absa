# Vietnamese Hotel ABSA: phân tích cảm xúc theo khía cạnh cho review khách sạn tiếng Việt

Hệ thống đọc một review khách sạn tiếng Việt và cho biết, với từng khía cạnh trong 7 khía cạnh (nhân viên, sạch sẽ, vị trí,
phòng, giá trị, ăn uống, tiện nghi), review có nhắc tới không, có khen không, có chê không: 21 nhãn nhị phân cho mỗi review.

Mô hình cuối là **Qwen3.5-9B fine-tune bằng QLoRA làm bộ phân loại**, đạt **ABSA-F1 0,926** trên kiểm định chéo và **0,9465**
trên tập test công khai, đóng gói thành một file chạy lại được trên GPU T4 miễn phí của Colab.

## Kết quả

| | |
|---|---|
| ABSA-F1 kiểm định chéo (5 fold, 4.688 review) | **0,926** (khoảng tin cậy 95% bootstrap: 0,922 đến 0,931) |
| ABSA-F1 test công khai (220 review) | **0,9465** |
| F1 khen / F1 chê | 0,954 / 0,898 |
| Khía cạnh khó nhất | tiện nghi (phạm vi rộng, chồng lấn với phòng) |
| Suy luận 732 review trên Colab T4 | khoảng 50 phút, RAM tối đa 7,7 GB, VRAM khoảng 9 GB |

ABSA-F1 là trung bình F1 của 14 nhãn khen/chê. Một review có thể vừa khen vừa chê cùng một khía cạnh ("phòng rộng nhưng cách âm
kém"), nên mỗi nhãn là một bài toán nhị phân độc lập với sigmoid riêng, không dùng softmax theo khía cạnh.

## Dữ liệu và khó khăn

- 4.688 review có nhãn, độ dài trung vị 27 từ, dài nhất 836 từ. Nhiều teencode ("ks", "nv", "k/ko", "đc"), trộn tiếng Anh
  ("view", "vibe", "take care"), khoảng 3% review không dấu.
- Lời chê được lấy dư trong train: tập test có ít lời chê hơn khoảng 1/3, nên phân bố train và test khác nhau.
- Quy ước gán nhãn khắt khe: "bình thường", "tạm được" và lời góp ý đều tính là chê; khen chê chung cho cả khách sạn không
  thuộc khía cạnh nào. Ranh giới khó nhất là phòng ↔ tiện nghi và tiếng ồn trong phòng ↔ tiếng ồn bên ngoài (vị trí).

## Cách tiếp cận

### 1. Đi từ baseline lên LLM

| Hướng | ABSA-F1 (OOF) |
|---|---|
| TF-IDF (từ 1–2 + ký tự 2–5) + hồi quy logistic | 0,752 |
| PhoBERT-base + label-wise attention | 0,899 |
| XLM-R-large + label-wise attention | 0,905 |
| Ensemble 12 encoder (PhoBERT, XLM-R) | 0,923 |
| Qwen3-8B QLoRA, 25 adapter | 0,924 |
| **Qwen3.5-9B QLoRA, 20 adapter** | **0,926** |

**Label-wise attention:** với encoder, mỗi nhãn có một vector truy vấn riêng, tự chú ý vào những token liên quan tới khía cạnh và
cực của nó, rồi ghép với mean pooling của cả câu. Cách này hơn hẳn lấy [CLS] khi một review nói về nhiều khía cạnh.

**LLM làm bộ phân loại, không sinh chữ:** `Qwen/Qwen3.5-9B-Base` được gắn một lớp tuyến tính 21 đầu ra trên token cuối, train bằng
BCE. Fine-tune theo QLoRA: mô hình gốc nạp 4-bit NF4, LoRA r = 32 trên mọi lớp chiếu (kể cả các lớp linear attention của
Qwen3.5), lớp phân loại train đầy đủ. Mỗi adapter mất khoảng 1,8 giờ trên một GPU T4; 5 fold × 4 seed = 20 adapter.

### 2. Đánh giá cẩn thận để không tự lừa mình

- **Một validation cho mọi mô hình:** chia 5 fold bằng MultilabelStratifiedKFold (phân tầng theo nhãn), mọi mô hình so trên cùng
  dự đoán out-of-fold của 4.688 review.
- **Ngưỡng chọn lồng:** mỗi nhãn có ngưỡng riêng, học trên 4 fold rồi áp vào fold còn lại, để điểm OOF không bị thổi phồng do
  chọn ngưỡng trên chính dữ liệu chấm. Ngưỡng cuối lấy trung vị các ngưỡng cho F1 gần cực đại, ổn định hơn chọn đúng một điểm.
- **Bootstrap ghép cặp:** hai mô hình được so trên cùng các mẫu bốc lại; chỉ giữ thay đổi khi P(mới tốt hơn) ≥ 0,9.
- **Chống "lời nguyền người thắng":** khi quét nhiều tổ hợp, chọn trên fold 0–2 và báo cáo trên fold 3–4 chưa từng dùng để chọn.
  Quét 317 tổ hợp trọng số: điểm trên fold chọn tăng tới 0,9325 nhưng điểm trên fold báo cáo đứng yên ở 0,927, tức phần tăng chỉ
  là học theo nhiễu.
- **Mô phỏng lệch phân bố:** gán trọng số lại cho các dòng OOF bằng IPF (raking) để tỉ lệ 14 nhãn khớp tỉ lệ suy ra từ test,
  rồi chấm lại. Kết quả: thứ hạng mô hình không đổi, và chỉnh ngưỡng theo phân bố test không giúp gì.

### 3. Chọn mô hình khi hai thước đo nói ngược nhau

Các tổ hợp có OOF nhỉnh hơn Qwen3.5 đơn (khoảng 0,930) lại thấp hơn rõ trên test công khai (0,9388 so với 0,9465), và toàn bộ
phần chênh nằm ở nhãn chê. Bốc thử 220 dòng từ OOF 3.000 lần cho thấy nếu quan hệ trên OOF giữ nguyên ở test thì chênh như vậy
chỉ xảy ra khoảng 2% số lần. Kết luận: phần cộng thêm có lợi trên phân bố train nhưng không chuyển sang test, nên chọn mô hình
đơn giản nhất được cả hai nguồn ủng hộ.

Ngược lại, bản có điểm công khai cao nhất (0,9567) được ghép cột theo F1 công khai của từng nhãn từ 8 nguồn. Mô phỏng chia
220/512 trên OOF cho thấy cách ghép này làm điểm trên phần test còn lại giảm trong 76% số lần: nó học thuộc 220 mẫu công khai.

### 4. Đóng gói và kiểm thử khả năng chạy lại

Yêu cầu là một file `.pkl` duy nhất mà người chấm chạy bằng một lệnh cố định trên Colab T4 (12 GB RAM).

- **Pickle nhiều bản ghi:** `KPW2.18.pkl` (6,4 GB) gồm một bản ghi cấu hình rồi đến các bản ghi `(tên, bytes)` nối tiếp. Bộ
  nạp chỉ lập chỉ mục vị trí từng bản ghi và đọc adapter khi cần, nên RAM chỉ tốn cỡ một adapter thay vì cả file. Script đóng
  gói tự ghi mã lệnh pickle theo luồng, dùng 200 MB RAM cho file 6,4 GB.
- **Báo lỗi rõ khi file hỏng:** file tải về thiếu hoặc thừa byte bị phát hiện bằng cách so kích thước sau khi quét chỉ mục.
- **Tái lập từng ô:** dự đoán từ pkl được đối chiếu với file đã nộp; yêu cầu tối thiểu 99,5%, đạt **100,00%** (15.372/15.372 ô).
- **Thử trên đúng môi trường chấm:** chạy trên Kaggle T4 trước, rồi trên một phiên Colab T4 mới tinh (điều khiển bằng Google
  Colab CLI). Colab bắt được lỗi Kaggle không thấy: `pip install torch==2.11.0` để nguyên torchvision cài sẵn, làm
  `import peft` lỗi `torchvision::nms does not exist`. Sửa bằng cách ghim `torchvision==0.26.0`.
- **Đo tài nguyên thật:** RSS 16 GB đo trên Kaggle hóa ra phần lớn là trang file ánh xạ bộ nhớ; tách `RssAnon` và `RssFile` trên
  Colab cho thấy bộ nhớ thật chỉ 2,8 GB, RAM trống thấp nhất còn 8,7 GB.

## Chạy lại

Trên Google Colab, chọn GPU T4:

```python
!wget -O KPW2.18.pkl "https://drive.usercontent.google.com/download?id=1HpIOMC_tUmEmUf32bBr5XSA0lYGC8RIt&export=download&confirm=t"
# chép nop/KPW2.18.py, nop/requirements.txt và file dữ liệu (cột id, text) vào cùng thư mục
!pip install -q -r requirements.txt
!python KPW2.18.py du_lieu.csv ket_qua.csv
```

Mô hình gốc `Qwen/Qwen3.5-9B-Base` tự tải từ Hugging Face. Từng bước và các cảnh báo bình thường: [`nop/HUONG_DAN.md`](nop/HUONG_DAN.md).

## Cấu trúc

```
nop/                  bản đóng gói: KPW2.18.py, requirements.txt, hướng dẫn, notebook chạy thử Colab
submission.ipynb      báo cáo đã chạy: log huấn luyện, so sánh 13 hướng, chỉ số tin cậy, chi phí, phân tích lỗi
llm_thuc/v19/         huấn luyện và suy luận LLM (train_llm.py, infer_llm.py), log 20 lần train
src/, configs/        pipeline encoder (PhoBERT, XLM-R + label-attention) và TF-IDF
scripts/              đóng gói pkl (build_pkl.py), phân tích chọn mô hình (scan_pkl_combo.py, scan_shift.py), báo cáo
docs/                 nhật ký quyết định (PLAN.md), kết quả các lần thử (KET_QUA.md), quy ước nhãn, phân tích lỗi
```

## Công nghệ

PyTorch 2.11 · Transformers 5.20 · PEFT (LoRA/QLoRA) · bitsandbytes (4-bit NF4) · scikit-learn · iterative-stratification ·
Kaggle và Google Colab (GPU T4) · Google Colab CLI

## Dữ liệu

Bộ dữ liệu thuộc về học phần và **có nằm trong repo này** (`data/`), nên repo phải giữ **private**, không phân phối lại.
Muốn giới thiệu công khai thì dựng một bản sạch không có dữ liệu và kết quả dự đoán, đừng đổi repo này sang public.
