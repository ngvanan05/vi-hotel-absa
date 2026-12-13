# Vietnamese Hotel ABSA

Dự án phân tích cảm xúc theo khía cạnh cho đánh giá khách sạn tiếng Việt. Mô hình dự đoán 21 nhãn nhị phân, gồm ba nhãn **có nhắc**, **khen** và **chê** cho mỗi khía cạnh: nhân viên, sạch sẽ, vị trí, phòng, giá trị, ăn uống và tiện nghi.

Ví dụ, với câu “Phòng rộng nhưng cách âm kém”, hai nhãn khen và chê của khía cạnh phòng đều bật. Chỉ số chính là ABSA-F1, tức macro-F1 trên 14 nhãn khen và chê.

## Mô hình

Bản đóng gói dùng Qwen3.5-9B-Base lượng tử hóa 4-bit NF4 và fine-tune bằng QLoRA. Một lớp tuyến tính trên biểu diễn token cuối dự đoán 21 nhãn. Khi suy luận, pipeline lấy trung bình xác suất từ 20 adapter (5 fold × 4 seed), rồi áp dụng ngưỡng riêng theo nhãn.

Các thí nghiệm dùng chung 5 fold để so sánh dự đoán out-of-fold (OOF). Ngưỡng của mỗi fold được chọn từ bốn fold còn lại. So sánh giữa các cấu hình dùng bootstrap ghép cặp.

| Mô hình | ABSA-F1 OOF |
| --- | ---: |
| TF-IDF + hồi quy logistic | 0,752 |
| PhoBERT + label-wise attention | 0,899 |
| XLM-R-large + label-wise attention | 0,905 |
| Ensemble 12 encoder | 0,923 |
| Qwen3-8B QLoRA, 25 adapter | 0,924 |
| Qwen3.5-9B QLoRA, 20 adapter | **0,926** |

## Kết quả

| Phép đo | Kết quả |
| --- | ---: |
| OOF 5 fold, bản đóng gói | 0,926 (CI 95%: 0,922–0,931) |
| Test công khai, bản đóng gói | 0,9465 |
| Test công khai, bản đại diện trên bảng xếp hạng | 0,9567 |
| Đối chiếu đầu ra bản đóng gói với file đã nộp | 15.372/15.372 ô trùng khớp |

Bản đại diện trên bảng xếp hạng ghép kết quả theo điểm từng nhãn trên tập công khai. Bản đóng gói dùng cấu hình ổn định hơn trong kiểm định OOF. Một lượt suy luận 732 review mất khoảng 50 phút trên Colab T4.

## Chạy suy luận

Làm theo [hướng dẫn bản đóng gói](nop/HUONG_DAN.md) để chuẩn bị GPU T4, tải `KPW2.18.pkl` và đặt file cạnh script. Đầu vào là CSV có hai cột `id` và `text`.

```bash
cd nop
pip install -r requirements.txt
python KPW2.18.py du_lieu.csv ket_qua.csv
```

## Tài liệu và mã nguồn

| Đường dẫn | Nội dung |
| --- | --- |
| [`nop/`](nop/) | Script suy luận, hướng dẫn đóng gói và notebook kiểm thử |
| [`llm_thuc/v19/`](llm_thuc/v19/) | Huấn luyện và suy luận QLoRA |
| [`src/`](src/) và [`configs/`](configs/) | Baseline TF-IDF và các mô hình encoder |
| [`submission.ipynb`](submission.ipynb) | Báo cáo thí nghiệm và phân tích lỗi |
| [`GUIDELINE.md`](GUIDELINE.md) | Các bước tái lập với dữ liệu được phép sử dụng |

## Dữ liệu

Dữ liệu review thuộc học phần và được sử dụng theo cam kết của nhóm với giảng viên. Các tập review gốc đã được xóa khỏi bản hiện tại, nhưng vẫn còn trong lịch sử Git. Repo này cần giữ ở chế độ private cho tới khi có bản phát hành đã loại bỏ dữ liệu hạn chế.
