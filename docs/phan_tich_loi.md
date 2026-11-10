# Phân tích lỗi trên OOF (10/11/2026)

Mô hình: `ens_02` (PhoBERT + label attention, XLM-R large), bản đã nộp, public 0,9102. Ngưỡng nested như khi chấm CV.
File này không chứa câu review (để an toàn khi đưa lên Git); ví dụ chỉ ghi `id`. Notebook báo cáo sẽ đọc lại text từ `train.csv` lúc chạy.
Phần đọc ví dụ có dùng Claude (được nhóm trưởng cho phép, chỉ trên ví dụ sai của train, bỏ `train_2572`, `train_4125`).

## 1. Số liệu

| Nhãn | F1 | Báo thừa | trong đó khía cạnh không được nhắc | Bỏ sót |
|---|---|---|---|---|
| `vi_tri_che` | 0,805 | 54 | 32 | 50 |
| `gia_tri_che` | 0,833 | 46 | 37 | 41 |
| `tien_nghi_che` | 0,839 | 88 | 66 | 116 |
| `tien_nghi_khen` | 0,852 | 143 | 107 | 97 |
| `nhan_vien_che` | 0,889 | 63 | 41 | 69 |
| `sach_se_che` | 0,902 | 55 | 47 | 34 |
| `phong_che` | 0,923 | 107 | 66 | 91 |
| `an_uong_che` | 0,929 | 37 | 28 | 54 |
| `gia_tri_khen` | 0,941 | 31 | 27 | 45 |
| `phong_khen` | 0,943 | 74 | 45 | 102 |
| `vi_tri_khen` | 0,953 | 74 | 52 | 71 |
| `an_uong_khen` | 0,960 | 44 | 18 | 26 |
| `nhan_vien_khen` | 0,977 | 68 | 50 | 47 |
| `sach_se_khen` | 0,991 | 18 | 15 | 8 |

- **Khía cạnh khó nhất: tiện nghi** (cả khen lẫn chê), sau đó là vị trí chê và giá trị chê.
- Phần lớn lỗi báo thừa xảy ra ở khía cạnh **không được nhắc** trong nhãn: lỗi xác định khía cạnh, không phải lỗi cực cảm xúc.
- Cặp nhầm nhiều nhất: **tiện nghi ↔ phòng** (25 ca chê, 19 ca khen), rồi vị trí ↔ phòng/tiện nghi.
- Review càng dài càng dễ sai: dưới 15 từ 14% review có lỗi, 60–120 từ 44%, trên 120 từ 57%. Không do cắt bớt: chỉ 0,6% (PhoBERT) và 0,8% (XLM-R) review vượt 256 token.
- Review không dấu (2,8% train, 0,1% test): 56% có lỗi so với 26% ở review có dấu. Ảnh hưởng tới test rất nhỏ.
- **38% số ô sai là ca cả 3 model cùng tự tin theo hướng sai** (báo thừa với xác suất trên 0,8 ở mọi model, hoặc bỏ sót với xác suất dưới 0,2). Đây là dấu hiệu mạnh của nhãn không nhất quán, tức một phần lỗi là trần của dữ liệu chứ không sửa được bằng mô hình.

## 2. Nhóm lỗi (từ ví dụ đọc được)

| Nhóm | Ví dụ (id) | Nhận xét |
|---|---|---|
| Từ "tiện nghi" gắn với phòng | `train_0285`, `train_0081`, `train_2893` | Nhãn gán `phong` khi "tiện nghi" đi với phòng, giường, chỗ nghỉ; mô hình gán `tien_nghi`. Đúng quy ước A11 nhưng khó vì chỉ dựa vào ngữ cảnh gần |
| Khen chung khách sạn | `train_3745`, `train_1419`, `train_2214` | "Khách sạn mới, đẹp, sang trọng" thường không được gán khía cạnh (A20), mô hình gán `tien_nghi_khen` |
| Nhãn không nhất quán | `train_2410` so với `train_3745`, `train_2794` | "Khách sạn nhỏ nhưng đẹp" lúc được gán `tien_nghi` khen và chê, lúc không gán gì |
| Quy ước ngầm của người gán | `train_4004`, `train_3374`, `train_4341` | "Chỗ ăn sáng nhỏ", "chỗ đậu xe" (không kèm nhận xét), "không được vào casino" đều được gán `tien_nghi_che` |
| Vị trí: đường sá, công trình | `train_3749`, `train_4013`, `train_3273` | Đường đang sửa, phải đi vòng, đường nhỏ: mô hình gán `vi_tri_che`, nhãn gốc thường không gán. Có thể là thiếu nhãn |
| Vị trí: ồn từ bên ngoài | `train_0056`, `train_2795` | Quy ước A7 gán `vi_tri_che`, mô hình bỏ sót vì câu nói về "phòng ồn" |
| Bãi biển, địa hình resort | `train_0072`, `train_2936` | Bãi biển trước resort bẩn, resort dốc: nhãn gán `tien_nghi`, mô hình gán `vi_tri` |
| "nhưng", phủ định nhẹ | `train_2793`, `train_0570` | "Không quá gần... nhưng bù lại", "đẹp nhưng đi hơi xa": cực trái chiều trong một câu |
| Không dấu, teencode | `train_0399`, `train_3738`, `train_4134` | Review không dấu và viết tắt khiến mô hình bỏ sót lời chê vị trí |

## 3. Hệ quả cho hướng làm tiếp

1. **Không sửa nhãn train hàng loạt**: nhiều lỗi là nhãn không nhất quán hoặc quy ước ngầm, và test nhiều khả năng mang cùng kiểu nhãn. Sửa nhãn có thể làm điểm thật giảm.
2. **Trần thực tế có thể gần**: 38% lỗi là ca mọi model cùng tự tin sai. Mức tăng từ thêm kỹ thuật train sẽ nhỏ dần; ensemble nhiều model khác nhau giúp trung hòa phần nhiễu tốt hơn.
3. **Đáng thử**:
   - Thêm model mạnh và khác (PhoBERT-large, XLM-R large 15 epoch) để giảm lỗi ngẫu nhiên.
   - Dạng câu hỏi theo khía cạnh: nhắm đúng lỗi xác định khía cạnh (tiện nghi ↔ phòng).
4. **Ít đáng thử**: khôi phục dấu (test chỉ 0,1% không dấu), tăng `max_len` (dưới 1% bị cắt).
5. Dữ liệu LLM sinh cho các quy ước ngầm (khách sạn nhỏ, chỗ đậu xe, ồn bên ngoài) có rủi ro dạy sai quy ước; chỉ thử nếu còn thời gian, và chỉ giữ khi CV tăng.
