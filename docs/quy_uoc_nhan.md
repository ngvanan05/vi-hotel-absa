# Quy ước nhãn của nhóm KPW2.18

Trạng thái: nhóm trưởng Nguyễn Văn An duyệt ngày 2026-11-09.

**Đây không phải quy ước chính thức của giảng viên.** Đề nhắc tới bảng các trường hợp ranh giới nhưng file `DeBai_ABSA.docx` nhóm có không chứa bảng này. Bảng dưới đây do nhóm suy ra từ định nghĩa trong đề và thống kê trên `train.csv`. Nếu nhận được bảng chính thức, bảng chính thức được ưu tiên và phải đối chiếu lại tài liệu này.

File này không chứa câu review nào, để an toàn khi đưa lên Git.

## Phạm vi sử dụng

- Dùng cho: gán lại nhãn để đo trần (giai đoạn 2), phân tích lỗi, báo cáo.
- **Không dùng để sửa hàng loạt nhãn train**, vì test có thể mang cùng kiểu nhãn với train. Mọi sửa nhãn chỉ áp dụng ở phần train của từng fold, validation luôn giữ nhãn gốc, và chỉ giữ khi CV trên nhãn gốc tăng.

## Cách đọc

- **Nguồn**: `Đề` = đề đã ghi; `Data` = đề không nêu, suy ra từ train; `Duyệt` = dữ liệu chưa đủ rõ, nhóm chọn theo quyết định D1–D5.
- Số liệu đo bằng so khớp từ khóa trên review ngắn của train. Ca có n nhỏ chỉ mang tính gợi ý, và review nói nhiều ý có thể làm nhiễu tỷ lệ.

## 1. Khen hay chê

| # | Trường hợp | Quy ước | Bằng chứng trong train | Nguồn |
|---|---|---|---|---|
| P1 | "bình thường" | Chê | `an_uong` chê 54%, khen 5% (n=41) | Đề |
| P2 | "tạm", "tạm được" | Chê | `an_uong` chê 46%, khen 8% (n=71) | Đề |
| P3 | "ok", "oke" | Khen | Bữa sáng 9/9, nhân viên 5/5, giá 6/6, phòng khen 92% (n=12) | Data |
| P4 | "ổn" đứng một mình | Khen | Giá 4/4; bữa sáng khen 80% (n=5) | Data |
| P5 | "tạm ổn", "chỉ ở mức ổn" | Chê | 2/2 với nhân viên, n rất nhỏ | Duyệt (D2) |
| P6 | "hơi", "khá" + ý xấu; "chưa", "không... lắm" | Chê | "chưa": `an_uong` chê 38%, khen 3% (n=39) | Data |
| P7 | Góp ý ("nên", "cần thêm") | Chê; câu chúc giữ chất lượng thì không tính | Quan sát trên mẫu, chưa đo tỷ lệ riêng | Đề |
| P8 | Chỉ mô tả, kể cả "có/không có" một dịch vụ | Chỉ `nhac=1` | Trung tính chiếm 0–1% mỗi khía cạnh | Data |

## 2. Thuộc khía cạnh nào

| # | Trường hợp | Quy ước | Bằng chứng trong train | Nguồn |
|---|---|---|---|---|
| A1 | "phòng sạch" | Chỉ `sach_se` | `sach_se` 100%, `phong` 28% (n=61) | Data |
| A2 | Phòng tắm sạch/bẩn | `sach_se`; thêm `phong` nếu có ý khác về phòng | `sach_se` 100%, `phong` 69% (n=16, có nhiễu) | Data |
| A3 | Mùi hôi, côn trùng | `sach_se` | Mùi: chê 85%, `phong` 35% (n=20) | Đề |
| A4 | Dọn phòng | `nhan_vien` và `sach_se` | Đều 85% (n=20) | Data |
| A5 | Hồ bơi sạch | Chỉ `sach_se`, trừ khi có nhận xét khác về hồ bơi | `sach_se` 100%, `tien_nghi` 62% (n=13, gộp cả sạch và bẩn) | Duyệt (D1) |
| A6 | Hồ bơi bẩn | `sach_se` chê và `tien_nghi` chê | Như A5 | Duyệt (D1) |
| A7 | Ồn từ đường, công trình, bên ngoài | `vi_tri` chê | `vi_tri` 100%, `phong` 20% (n=5) | Đề |
| A8 | Cách âm, thiết bị ồn, ồn hành lang | `phong` chê | Cách âm 14/14 | Đề |
| A9 | "ồn" không rõ nguồn; "yên tĩnh" | `phong` | Ồn: `phong` 86% (n=7); yên tĩnh: `phong` 100%, `vi_tri` 25% (n=12) | Data |
| A10 | View | `phong` | `phong` 83%, `vi_tri` 21% (n=24) | Đề |
| A11 | Từ "tiện nghi" | Gắn với phòng là `phong`; gắn với khách sạn là `tien_nghi` | Khách sạn + tiện nghi: `tien_nghi` 91%, `phong` 9% (n=11) | Data |
| A12 | "cơ sở vật chất" | `tien_nghi`; thêm `phong` nếu nói về đồ trong phòng | `tien_nghi` 83%, `phong` 42% (n=12) | Duyệt (D3) |
| A13 | Wifi, thang máy, bãi xe | `tien_nghi` | Wifi 100% (n=34), thang máy 100% (n=9), bãi xe 91% (n=11) | Đề |
| A14 | Điều hòa, TV, tủ lạnh | `phong` | 100% (n=15 và n=7) | Đề |
| A15 | "dịch vụ" chung; nhận/trả phòng | `nhan_vien` | Dịch vụ chỉ 61% (n=28); nhận/trả phòng 89% (n=288) | Đề |
| A16 | Đưa đón, xe điện | `tien_nghi`; `nhan_vien` chỉ khi nói về thái độ | `tien_nghi` 100%, `nhan_vien` 57% (n=7) | Đề |
| A17 | Giá đồ ăn đắt/rẻ | `gia_tri`; thêm `an_uong` nếu có nhận xét về món | `gia_tri` 75%, `an_uong` 62% (n=8) | Data |
| A18 | Phụ thu, tính tiền sai | `gia_tri`; thêm `nhan_vien` chỉ khi nói về thái độ hoặc xử lý hóa đơn | `gia_tri` 86% (n=7); `nhan_vien` 86% nhưng thường là ý riêng | Duyệt (D4) |
| A19 | Nhân viên nhà hàng phục vụ kém | `nhan_vien` và `an_uong` | Chưa có bằng chứng tốt: các review khớp thường là hai ý riêng | Duyệt (D5) |
| A20 | Khen/chê cả khách sạn, không nói mặt cụ thể | Không gán khía cạnh | 124 review (2,6%) không có khía cạnh nào | Đề |

## 3. Quy trình gán lại nhãn

Làm một mình nên không đo được độ đồng thuận giữa nhiều người, và trần đo được chỉ là con số gần đúng.

1. Đọc bảng này, luyện trên khoảng 50 review train có nhãn, đối chiếu từng lỗi với nhãn gốc.
2. Gán độc lập khoảng 200 review train khác, không nhìn nhãn gốc.
3. Chấm ABSA-F1 so với nhãn gốc để ước lượng trần.

## 4. Hạn chế đã biết

- Trong train có nhãn không khớp với định nghĩa của đề (ví dụ `nhan_vien` với "dịch vụ" chỉ đạt 61%), nên bảng này mô tả xu hướng chứ không giải thích được mọi nhãn.
- Các quy trình tham khảo từ SemEval-2016, VLSP 2018, UIT-ViSFD, Polish-ASTE và Domain-Expanded ASTE được lấy từ phần tóm tắt; nhóm chưa đọc được guideline khách sạn gốc của SemEval và VLSP.
