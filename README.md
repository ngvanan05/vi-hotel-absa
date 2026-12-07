<div align="center">

# 🏨 Vietnamese Hotel ABSA

**Phân tích cảm xúc theo khía cạnh cho review khách sạn tiếng Việt: Qwen3.5-9B fine-tune bằng QLoRA làm bộ phân loại 21 nhãn, đóng gói thành một file chạy lại được trên GPU T4 miễn phí.**

*NLP Challenge · ELC3009 Khai phá dữ liệu Web · Đại học Kinh tế Đà Nẵng · Nhóm KPW2.18*

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-5.20-FFD21E)
![PEFT](https://img.shields.io/badge/PEFT-QLoRA%204--bit-8A2BE2)
![Model](https://img.shields.io/badge/model-Qwen3.5--9B-615CED)
![GPU](https://img.shields.io/badge/GPU-T4%2016GB-76B900?logo=nvidia&logoColor=white)

![OOF](https://img.shields.io/badge/ABSA--F1%20OOF-0.926-2ea44f)
![Public](https://img.shields.io/badge/ABSA--F1%20public-0.9567-2ea44f)
![Reproduce](https://img.shields.io/badge/tái%20lập-15.372%2F15.372%20ô-blue)
![Grade](https://img.shields.io/badge/điểm%20môn-9%2F10-gold)

</div>

---

## ✨ Làm được gì

Đưa vào một review khách sạn, mô hình trả về **21 nhãn 0/1**: với từng khía cạnh trong 7 khía cạnh, review có **nhắc** tới không, có **khen** không, có **chê** không.

> *"Phòng rộng, view biển đẹp nhưng cách âm kém, lễ tân hơi chậm."*
>
> 🛏️ phòng → nhắc ✅ khen ✅ chê ✅ · 👩‍💼 nhân viên → nhắc ✅ chê ✅

| | |
|---|---|
| 🧠 **LLM làm bộ phân loại** | Qwen3.5-9B-Base nạp 4-bit NF4, LoRA r = 32 trên mọi lớp chiếu, thêm một lớp tuyến tính 21 đầu ra trên token cuối, train bằng BCE. Không sinh chữ, không prompt. |
| 🎯 **Đánh giá không tự lừa mình** | Một bộ 5 fold dùng chung cho mọi mô hình, ngưỡng chọn lồng theo fold, bootstrap ghép cặp, tách fold chọn và fold báo cáo để chống "lời nguyền người thắng". |
| ⚖️ **Chọn mô hình khi hai thước đo cãi nhau** | Mô phỏng chia public/private trên OOF để phát hiện bản "học thuộc" 220 mẫu public, chọn bản đơn giản nhất được cả OOF lẫn test ủng hộ. |
| 📦 **Một file, một lệnh** | 20 adapter gói trong một `.pkl` 6,4 GB, nạp theo chỉ mục nên chỉ tốn RAM cỡ một adapter. Chạy được trên Colab T4 12 GB RAM, tái lập 100% từng ô. |

## 🗂️ Bài toán

| Khía cạnh | Phạm vi | F1 khen | F1 chê |
|---|---|:-:|:-:|
| 👩‍💼 `nhan_vien` | thái độ, tốc độ phục vụ, lễ tân, check-in/out | 0,980 | 0,908 |
| 🧹 `sach_se` | độ sạch phòng, ga gối, mùi, côn trùng | 0,994 | 0,911 |
| 📍 `vi_tri` | khoảng cách tới biển/trung tâm, ồn từ bên ngoài | 0,962 | **0,829** |
| 🛏️ `phong` | kích thước, nội thất, giường, view, cách âm | 0,954 | 0,935 |
| 💰 `gia_tri` | đáng tiền không, phụ thu, tính tiền sai | 0,961 | 0,877 |
| 🍳 `an_uong` | bữa sáng, nhà hàng, bar, đồ uống | 0,962 | 0,944 |
| 🏊 `tien_nghi` | hồ bơi, spa, gym, wifi, đưa đón, thang máy | **0,867** | 0,885 |

**Thước đo:** ABSA-F1 = trung bình F1 của 14 nhãn khen/chê (macro). Một review có thể vừa khen vừa chê cùng một khía cạnh ("phòng rộng nhưng cách âm kém"), nên mỗi nhãn là một bài toán nhị phân với sigmoid riêng, không dùng softmax theo khía cạnh.

**Cái khó:**
- 🗣️ Teencode dày đặc ("ks", "nv", "k/ko", "đc", "5*"), trộn tiếng Anh ("view", "vibe", "take care"), khoảng 3% review không dấu.
- 📉 Lời chê được lấy dư trong train: tập test có ít lời chê hơn khoảng 1/3, nên phân bố train và test lệch nhau.
- 📏 Quy ước gán nhãn khắt khe: "bình thường", "tạm được" và lời góp ý đều tính là chê. Ranh giới khó nhất là phòng ↔ tiện nghi và ồn trong phòng ↔ ồn bên ngoài.

## 🏗️ Kiến trúc

```mermaid
graph LR
  A[📝 Review] --> B[Chuẩn hóa<br/>NFC · lowercase · gộp ký tự lặp]
  B --> C[Tokenizer Qwen3.5<br/>max_len 320]
  C --> D[🧠 Qwen3.5-9B-Base<br/>4-bit NF4 + LoRA r=32]
  D --> E[Hidden state<br/>token cuối]
  E --> F[Linear 21 đầu ra<br/>sigmoid]
  F --> G{{Trung bình<br/>20 adapter}}
  G --> H[Ngưỡng riêng<br/>14 nhãn]
  H --> I[✅ 21 nhãn 0/1<br/>nhac = max·nhac,khen,che·]
```

20 adapter = 5 fold × 4 seed. Mỗi adapter train khoảng 1,8 giờ trên một GPU T4 (Kaggle).

## 📈 Hành trình từ baseline tới LLM

```mermaid
xychart-beta
  title "ABSA-F1 trên OOF 5 fold (4.688 review)"
  x-axis ["TF-IDF+LR", "PhoBERT LA", "XLM-R-L LA", "12 encoder", "Qwen3-8B", "Qwen3.5-9B"]
  y-axis "ABSA-F1" 0.70 --> 0.95
  bar [0.752, 0.899, 0.905, 0.923, 0.924, 0.926]
```

| Hướng | ABSA-F1 (OOF) | Ghi chú |
|---|:-:|---|
| TF-IDF (từ 1–2 + ký tự 2–5) + hồi quy logistic | 0,752 | baseline, 43 giây trên CPU |
| PhoBERT-base + label-wise attention | 0,899 | mỗi nhãn một vector truy vấn attention riêng |
| XLM-R-large + label-wise attention | 0,905 | |
| Ensemble 12 encoder (PhoBERT, XLM-R) | 0,923 | |
| Qwen3-8B QLoRA, 25 adapter | 0,924 | |
| 🏆 **Qwen3.5-9B QLoRA, 20 adapter** | **0,926** | CI95 bootstrap [0,922; 0,931] |

## 📊 Kết quả

| Chỉ số | Giá trị |
|---|---|
| ABSA-F1 kiểm định chéo (5 fold) | **0,926** (CI95: 0,922 – 0,931) |
| ABSA-F1 test công khai, mô hình đóng gói | **0,9465** |
| ABSA-F1 test công khai, bản đại diện trên bảng xếp hạng | **0,9567** |
| F1 khen / F1 chê | 0,954 / 0,898 |
| Precision / Recall trung bình | 0,922 / 0,931 |
| Kappa / MCC trung bình | 0,912 / 0,912 |
| Khía cạnh khó nhất | 🏊 tiện nghi (phạm vi rộng, chồng lấn với phòng) |
| Suy luận 732 review trên Colab T4 | ~50 phút · RAM tối đa 7,7 GB · VRAM ~9 GB |

## 🔬 Đánh giá cẩn thận để không tự lừa mình

- **Một validation cho mọi mô hình:** chia 5 fold bằng `MultilabelStratifiedKFold` (phân tầng theo 14 nhãn), lưu thành `data/folds.csv`. Mọi mô hình so trên cùng dự đoán out-of-fold.
- **Ngưỡng chọn lồng:** mỗi nhãn có ngưỡng riêng, học trên 4 fold rồi áp vào fold còn lại, để điểm OOF không bị thổi phồng. Ngưỡng cuối lấy trung vị các ngưỡng cho F1 gần cực đại.
- **Bootstrap ghép cặp:** hai mô hình so trên cùng các mẫu bốc lại; chỉ giữ thay đổi khi P(mới tốt hơn) ≥ 0,9.
- **Chống lời nguyền người thắng:** quét 317 tổ hợp trọng số, chọn trên fold 0–2, báo cáo trên fold 3–4. Điểm trên fold chọn tăng tới 0,9325 nhưng trên fold báo cáo đứng yên ở 0,927: phần tăng chỉ là học theo nhiễu.
- **Mô phỏng lệch phân bố:** gán lại trọng số OOF bằng IPF (raking) cho khớp tỉ lệ nhãn suy ra từ test. Thứ hạng mô hình không đổi, chỉnh ngưỡng theo phân bố test không giúp gì.

## ⚖️ Khi OOF và test công khai nói ngược nhau

> Các tổ hợp có OOF nhỉnh hơn (~0,930) lại **thấp hơn** trên test công khai (0,9388 so với 0,9465), và toàn bộ phần chênh nằm ở nhãn chê.

Bốc thử 220 dòng từ OOF 3.000 lần: nếu quan hệ trên OOF giữ nguyên ở test thì chênh như vậy chỉ xảy ra khoảng **2%** số lần. Kết luận: phần cộng thêm có lợi trên phân bố train nhưng không chuyển sang test, nên chọn mô hình đơn giản nhất được cả hai nguồn ủng hộ.

Ngược lại, bản điểm công khai cao nhất (0,9567) ghép cột theo F1 công khai của từng nhãn từ 8 nguồn. Mô phỏng chia 220/512 trên OOF cho thấy cách ghép này làm điểm phần test còn lại **giảm trong 76%** số lần: nó học thuộc 220 mẫu công khai.

## 📦 Đóng gói và kiểm thử khả năng chạy lại

Yêu cầu: **một file `.pkl` duy nhất**, người chấm chạy bằng một lệnh cố định trên Colab T4 (12 GB RAM).

| | |
|---|---|
| 🗃️ **Pickle nhiều bản ghi** | `KPW2.18.pkl` (6,4 GB) = một bản ghi cấu hình + các bản ghi `(tên, bytes)` nối tiếp. Bộ nạp chỉ lập chỉ mục vị trí rồi đọc adapter khi cần. Script đóng gói tự ghi mã lệnh pickle theo luồng, chỉ tốn 200 MB RAM. |
| 🧪 **Báo lỗi rõ khi file hỏng** | File tải về thiếu hoặc thừa byte bị phát hiện bằng cách so kích thước sau khi quét chỉ mục. |
| 🎯 **Tái lập từng ô** | Dự đoán từ pkl đối chiếu với file đã nộp: yêu cầu ≥ 99,5%, đạt **100,00%** (15.372/15.372 ô). |
| 🐛 **Thử trên đúng môi trường chấm** | Kaggle T4 trước, rồi một phiên Colab T4 mới tinh. Colab bắt được lỗi Kaggle không thấy: `torch==2.11.0` để nguyên torchvision cũ làm `import peft` lỗi `torchvision::nms does not exist` → ghim `torchvision==0.26.0`. |
| 📏 **Đo tài nguyên thật** | RSS 16 GB trên Kaggle phần lớn là trang file ánh xạ bộ nhớ; tách `RssAnon`/`RssFile` trên Colab cho thấy bộ nhớ thật chỉ 2,8 GB. |

## 🎓 Cho khóa sau

Muốn làm lại bài này với dữ liệu của khóa bạn: đọc [`HUONG_DAN_KHOA_SAU.md`](HUONG_DAN_KHOA_SAU.md) (lộ trình, lệnh chạy từng bước, các bẫy khi đánh giá).

## 🚀 Chạy lại

Trên Google Colab, chọn GPU T4:

```python
!wget -O KPW2.18.pkl "https://drive.usercontent.google.com/download?id=1HpIOMC_tUmEmUf32bBr5XSA0lYGC8RIt&export=download&confirm=t"
# chép nop/KPW2.18.py, nop/requirements.txt và file dữ liệu (cột id, text) vào cùng thư mục
!pip install -q -r requirements.txt
!python KPW2.18.py du_lieu.csv ket_qua.csv
```

Mô hình gốc `Qwen/Qwen3.5-9B-Base` tự tải từ Hugging Face. Từng bước và các cảnh báo bình thường: [`nop/HUONG_DAN.md`](nop/HUONG_DAN.md).

## 🧰 Công nghệ

| Tầng | Công cụ |
|---|---|
| Mô hình | Qwen3.5-9B-Base, Qwen3-8B-Base, XLM-R-large, PhoBERT-base-v2 |
| Fine-tune | PyTorch 2.11 · Transformers 5.20 · PEFT (LoRA/QLoRA) · bitsandbytes (4-bit NF4) |
| Đánh giá | scikit-learn · iterative-stratification · bootstrap ghép cặp tự viết |
| Hạ tầng | Kaggle Notebook (T4 ×2) · Google Colab (T4) · Google Colab CLI · laptop RTX 4050 6 GB |

## 🗺️ Cấu trúc

```
nop/                  📦 bản đóng gói: KPW2.18.py, requirements.txt, hướng dẫn, notebook chạy thử Colab
submission.ipynb      📓 báo cáo đã chạy: log huấn luyện, so sánh 13 hướng, chỉ số tin cậy, chi phí, phân tích lỗi
llm_thuc/v19/         🧠 huấn luyện và suy luận LLM (train_llm.py, infer_llm.py), log 20 lần train
src/, configs/        ⚙️ pipeline encoder (PhoBERT, XLM-R + label-attention) và TF-IDF
scripts/              🛠️ đóng gói pkl, phân tích chọn mô hình (scan_pkl_combo.py, scan_shift.py), báo cáo
docs/                 📚 nhật ký quyết định (PLAN.md), kết quả các lần thử (KET_QUA.md), quy ước nhãn, phân tích lỗi
data/                 🔢 chỉ còn folds.csv, bộ chấm score_absa.py và bảng sửa nhãn theo id
```

## 💡 Bài học rút ra

- 📐 **Validation là sản phẩm chính.** Phần lớn công sức nằm ở việc biết khi nào một con số tăng là thật, không nằm ở mô hình.
- 🎲 **Điểm public 220 mẫu rất ồn.** Ghép theo điểm public cho bản cao nhất bảng nhưng mô phỏng cho thấy nó dễ tụt trên private.
- 🧱 **Thử trên đúng môi trường chấm.** Lỗi phiên bản torchvision chỉ lộ ra trên Colab sạch, không lộ trên Kaggle.

## 🔒 Dữ liệu

Bộ dữ liệu thuộc về học phần, chỉ dùng cho bài này theo cam kết của nhóm với giảng viên. Sau khi kết thúc môn, dữ liệu review (train, test, dữ liệu viết lại, đoạn bằng chứng) **đã được xóa khỏi repo**. Lịch sử git cũ vẫn còn bản sao, nên repo phải giữ **private** cho tới khi dọn lịch sử hoặc xóa repo.

---

<div align="center">

**Nhóm KPW2.18** · Nguyễn Văn An (nhóm trưởng) · Trần Thị Anh Xuân · Huỳnh Bá Thức

*GV hướng dẫn: Nguyễn Thành Thủy · ELC3009 Khai phá dữ liệu Web · 2026*

</div>
