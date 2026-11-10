# ABSA Hackathon 2026 - Học phần KHAI PHÁ DỮ LIỆU WEB

*Phân tích cảm xúc theo khía cạnh – đánh giá khách sạn tiếng Việt*

> Nguồn: https://hoctructuyen.top (tab **Đề bài**) — cào ngày 2026-11-09.

> ⚠️ **Lưu ý quan trọng**
> - Điểm hiển thị trên trang này chỉ mang tính **tham khảo**. **Điểm cuối cùng do giảng viên chấm lại** (chạy lại notebook, đối chiếu với submission.csv, kiểm tra tuân thủ quy tắc).
> - Nhóm **gian lận** (kể cả gọi API/LLM để tạo file kết quả) nhận **0 điểm cho cả nhóm**, bất kể điểm hiển thị.

---

## 1. Bài toán

Một đánh giá khách sạn thường nói về nhiều mặt và cảm xúc ở mỗi mặt có thể khác nhau (khen nhân viên, chê bữa sáng). Xây dựng hệ thống đọc một đánh giá tiếng Việt và cho biết, với **từng khía cạnh trong 7 khía cạnh**: khách có **nhắc tới** không, có **khen** không, có **chê** không.

| Input | Output |
| --- | --- |
| Một chuỗi văn bản tiếng Việt (cột `text`). Tên riêng, số điện thoại, email đã được thay bằng [TEN], [SO], [EMAIL], [URL]. | 21 giá trị 0/1: mỗi khía cạnh có 3 nhãn `nhac`, `khen`, `che`. |

*Ví dụ:* "Nhân viên rất nhiệt tình, phòng rộng nhưng cách âm kém. Bữa sáng bình thường." → `nhan_vien`: nhac=1 khen=1 che=0 | `phong`: nhac=1 khen=1 che=1 | `an_uong`: nhac=1 khen=0 che=1 | 4 khía cạnh còn lại: 0 0 0.

## 2. Dữ liệu

| File | Số đánh giá | Nội dung |
| --- | --- | --- |
| `train.csv` | 4.688 | Có nhãn; 23 cột: id, text, 21 cột nhãn. Phân bố nhãn khác test (lời chê được lấy dư). |
| `test_blind.csv` | 732 | Không có nhãn (id, text); dùng để chấm. 220 mẫu công khai + 512 mẫu riêng tư; nhóm không biết mẫu nào thuộc tập nào. |
| `submission_demo.csv` | 732 | File mẫu đúng định dạng nộp. |
| `score_absa.py` | – | Codebase chấm điểm và kiểm tra định dạng, chạy được trong notebook. |

*Link tải dữ liệu do giảng viên cung cấp. Không đưa dữ liệu lên Internet hoặc chia sẻ ngoài lớp.*

## 3. Bảy khía cạnh và ba nhãn

| Khía cạnh (tiền tố cột) | Nội dung chính |
| --- | --- |
| Nhân viên (`nhan_vien`) | Thái độ, tốc độ phục vụ, nhận/trả phòng, xử lý sự cố, hóa đơn; "dịch vụ" chung chung |
| Sạch sẽ (`sach_se`) | Độ sạch phòng, phòng tắm, ga gối, hồ bơi; mùi hôi, ẩm mốc, côn trùng |
| Vị trí (`vi_tri`) | Khoảng cách tới biển/trung tâm/điểm tham quan; đi lại; khu vực xung quanh; tiếng ồn từ bên ngoài |
| Phòng (`phong`) | Kích thước, nội thất, giường, phòng tắm, thiết bị trong phòng, tầm nhìn từ phòng, cách âm, giấc ngủ |
| Giá trị so với giá (`gia_tri`) | Đáng tiền hay không; phụ thu, tính tiền sai |
| Ăn uống (`an_uong`) | Bữa sáng, nhà hàng, bar của khách sạn; đồ uống; thực đơn |
| Tiện nghi khách sạn (`tien_nghi`) | Hồ bơi chung, spa, gym, khuôn viên, tour, đưa đón, WiFi, bãi đỗ xe, thang máy, sảnh |

- `_nhac` = 1: đánh giá có nói tới khía cạnh (kể cả chỉ mô tả). `_khen` = 1: có ít nhất một lời khen. `_che` = 1: có ít nhất một lời chê (kể cả chê nhẹ, "bình thường", "tạm được", gợi ý cải thiện).
- Khen hoặc chê bằng 1 thì nhắc phải bằng 1 (hệ thống tự sửa và báo). Vừa khen vừa chê: khen = che = 1. Khen chê chung cho cả khách sạn không thuộc khía cạnh nào.
- Quy ước đầy đủ và bảng các trường hợp ranh giới: xem file đề (DeBai_ABSA.docx).

## 4. Nộp bài

- Mỗi nhóm cử **một đại diện** nộp bằng gmail đã đăng ký: nhập gmail ở tab **Nộp bài** → nhận mã 6 số trong hộp thư (kiểm tra cả Spam) → hệ thống tự nhận ra nhóm. Được nộp nhiều lần đến hạn nộp.
- **submission.csv**: UTF-8, 22 cột (id và 21 cột nhãn đúng tên, đúng thứ tự như train.csv), giá trị 0 hoặc 1, đủ 732 dòng, id khớp test_blind.csv, không trùng id. Kiểm tra trước trên máy: `python score_absa.py --kiem-tra submission.csv test_blind.csv`
- **Sau khi trang chấm đóng**, nộp cho giảng viên một file zip tên theo nhóm (ví dụ KPW1.10.zip) gồm:
  1. **Code Python**: submission.ipynb (đã chạy, còn output, hiển thị các chỉ số) và các file .py nếu có; cố định hạt giống ngẫu nhiên.
  2. **requirements.txt**: thư viện kèm số phiên bản; ghi rõ phiên bản Python.
  3. **Hướng dẫn chạy code và tái hiện kết quả** (HUONG_DAN.md): cài môi trường, nơi đặt dữ liệu, các lệnh chạy theo thứ tự, thời gian chạy dự kiến, cách đối chiếu với submission.csv.
  4. **Nếu dùng mô hình học sâu**: file mô hình đã huấn luyện dạng **pickle** (hoặc .pt/.pth/.h5/.safetensors nếu framework dùng định dạng riêng; file lớn thì để link tải) kèm **cấu hình máy** đã dùng: CPU, RAM, GPU/VRAM, hệ điều hành, phiên bản Python/CUDA/thư viện, thời gian huấn luyện.
  5. **submission.csv** (đúng file có điểm công khai cao nhất) và, nếu có thêm dữ liệu huấn luyện do công cụ/LLM tạo ra, **du_lieu_them.csv** kèm công cụ và prompt trong notebook.

  *Không nộp kèm train.csv, test_blind.csv gốc. Giảng viên cài môi trường, chạy lại và đối chiếu với submission.csv đã nộp.*

## 5. Cách tính điểm trên trang chấm

Với mỗi nhãn nhị phân (TP, FP, FN, TN là số mẫu đoán đúng/sai so với đáp án):

```
Precision = TP / (TP + FP)          Recall   = TP / (TP + FN)
F1 = 2·TP / (2·TP + FP + FN)        Accuracy = (TP + TN) / n
```

**ABSA-F1 (điểm xếp hạng chính)** = trung bình cộng F1 của **14 nhãn**: 7 khía cạnh × {khen, chê}, mỗi nhãn trọng số như nhau. Nhãn nhac và trung tính không tính vào điểm chính. Nhãn nào không xuất hiện ở cả đáp án lẫn dự đoán thì bỏ qua khi lấy trung bình.

**Accuracy, Precision, Recall** hiển thị ở bảng xếp hạng là trung bình của 14 nhãn đó. Accuracy luôn cao vì phần lớn ô nhãn bằng 0 (đoán toàn 0 vẫn đạt khoảng 0,8), chỉ để đối chiếu, không dùng để so mô hình. Precision để trống khi mô hình không dự đoán nhãn dương nào.

*Ví dụ minh họa: nhãn phong_che có 119 mẫu chê thật; mô hình đoán 150 mẫu là chê, đúng 95. TP = 95, FP = 55, FN = 24 → Precision = 0,633; Recall = 0,798; F1 = 190/269 = 0,706. ABSA-F1 là trung bình 14 giá trị F1 như thế.*

| Tập công khai (220 mẫu) | Tập riêng tư (512 mẫu) |
| --- | --- |
| Điểm hiện ngay sau mỗi lần nộp; dùng kiểm tra định dạng và so sánh sơ bộ. Chênh lệch lớn so với điểm riêng tư là dấu hiệu quá khớp. | Công bố sau hạn nộp. Khi đó bảng xếp hạng chuyển sang xếp theo điểm riêng tư. |

Kết quả sau mỗi lần nộp còn có F1 khen, F1 chê, kappa và bảng P/R/F1 theo từng khía cạnh. Mốc tham chiếu: đoán toàn 0 đạt ABSA-F1 0,000 trên tập riêng tư.

## 6. Cách xếp hạng ở "Bảng xếp hạng"

1. Mỗi nhóm chỉ có **một dòng**: lần nộp có điểm công khai cao nhất (cùng điểm thì lấy lần sớm hơn). Cột "Thời gian" là thời điểm của lần nộp đó; "Số lần nộp" là tổng số lần nhóm đã nộp.
2. Sắp theo thứ tự ưu tiên: **(1) điểm cao hơn**; **(2) bằng điểm thì ít lần nộp hơn**; **(3) vẫn bằng thì nộp sớm hơn**.
3. Điểm được so ở **4 chữ số thập phân**, đúng như số hiển thị (0,60004 và 0,60001 đều hiện 0,6000 nên coi là bằng nhau).
4. Trước hạn nộp xếp theo điểm công khai; sau khi công bố, xếp theo điểm riêng tư (vẫn theo thứ tự ưu tiên trên).

*Bảng này chỉ để xem nhanh. Xếp hạng và điểm cuối cùng do giảng viên chốt.*

## 7. Thang điểm (10 điểm, do giảng viên chấm)

| Phần | Điểm | Yêu cầu |
| --- | --- | --- |
| Kết quả trên tập riêng tư | 4,0 | ABSA-F1 < 0,80: 0 \| ABSA-F1 ≥ 0,80, xếp theo thứ hạng trong số nhóm đạt: top 20% = 4,0 \| 20–40% = 3,5 \| 40–60% = 3,0 \| 60–80% = 2,5 \| còn lại = 2,0 |
| Pipeline và tái lập | 2,0 | Đủ sản phẩm nộp sau hạn (code Python, requirements.txt, hướng dẫn chạy; file mô hình và cấu hình máy nếu học sâu); giảng viên chạy lại được, kết quả khớp submission.csv; notebook có output; tách validation đúng |
| So sánh mô hình | 1,5 | Ít nhất hai hướng trên cùng validation, có bảng so sánh |
| Chỉ số độ tin cậy | 1,0 | Đủ F1, Precision, Recall, Accuracy, kappa, MCC, balanced accuracy, khoảng tin cậy bootstrap trên validation |
| Chi phí và phân tích lỗi | 1,5 | Thời gian huấn luyện/suy luận, phần cứng; khía cạnh khó nhất; ít nhất 5 ví dụ dự đoán sai kèm nhận xét; nếu có dữ liệu thêm do công cụ/LLM tạo ra thì báo cáo hiệu quả |

**Điểm tối thiểu chấp nhận: ABSA-F1 trên tập riêng tư ≥ 0,80; dưới 0,80 thì phần Kết quả tính 0 điểm. Từ 0,80 trở lên, điểm tính theo thứ hạng.**

*Bài sai định dạng, notebook không chạy được, kết quả không khớp submission.csv hoặc giảng viên không tái hiện được kết quả từ sản phẩm đã nộp: phần Kết quả tính 0 điểm.*

## 8. Quy tắc và xử lý gian lận

- **File submission.csv phải do một mô hình do nhóm tự xây dựng dự đoán** (huấn luyện hoặc tinh chỉnh từ dữ liệu của nhóm: TF-IDF + hồi quy logistic, PhoBERT, ViSoBERT tinh chỉnh...).
- **Không gọi API hay LLM** (ChatGPT, Gemini, Claude, Llama, Qwen...) để sinh nhãn cho test_blind.csv rồi nộp; không đưa văn bản test_blind.csv vào LLM hay prompt.
- Được dùng **bất kỳ công cụ nào (kể cả LLM)** để làm sạch, chuẩn hóa, làm giàu dữ liệu huấn luyện hoặc để viết code. Phần dữ liệu thêm do công cụ/LLM tạo ra phải nộp kèm **du_lieu_them.csv**, công cụ và prompt trong notebook.
- Pipeline phải chạy lại được từ train.csv (và dữ liệu thêm đã nộp) đến submission.csv; giảng viên sẽ chạy lại để đối chiếu.
- Không gán nhãn thủ công test_blind.csv; không tìm lại đánh giá gốc trên Internet; không dùng điểm sao; không sao chép bài giữa các nhóm.
- **Nhóm gian lận nhận 0 điểm cho cả nhóm**, bất kể điểm hiển thị trên trang này. Điểm trên trang chỉ mang tính tham khảo; điểm cuối cùng do giảng viên chấm lại.
