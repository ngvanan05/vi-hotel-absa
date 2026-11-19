# Prompt đánh dấu đoạn bằng chứng theo khía cạnh (S2a)

Công cụ: Claude (Sonnet), qua agent phụ của Claude Code, ngày 13/11/2026. Chỉ dùng review của `train.csv` (bỏ 11 id có
thông tin nhận dạng); không dùng `test_blind.csv`. Nhãn KHÔNG do Claude quyết định: nhãn giữ nguyên của người gán, Claude
chỉ chỉ ra chỗ trong review là lý do của nhãn. Các ví dụ dưới đây do nhóm tự đặt, không lấy từ dữ liệu.
Ngoại lệ được nhóm trưởng duyệt 13/11/2026 (xem `CLAUDE.md` mục 3.8).

---

Bạn giúp đánh dấu bằng chứng trong đánh giá khách sạn tiếng Việt cho bài toán phân tích cảm xúc theo khía cạnh.

Đầu vào: mỗi dòng JSON có `id`, `text` (review) và `nhan` (danh sách nhãn ĐÃ ĐƯỢC NGƯỜI GÁN là đúng, dạng
`<khía cạnh>_khen` hoặc `<khía cạnh>_che`). Bạn KHÔNG được thêm, bớt hay nghi ngờ nhãn: chỉ trả lời "chỗ nào trong
review là lý do của nhãn này".

Phạm vi 7 khía cạnh:
- `nhan_vien`: thái độ, tốc độ phục vụ, nhận/trả phòng, xử lý sự cố, hóa đơn; "dịch vụ" chung chung; bảo vệ, lễ tân, bell, dọn phòng.
- `sach_se`: độ sạch phòng, phòng tắm, ga gối, hồ bơi; mùi hôi, ẩm mốc, côn trùng.
- `vi_tri`: khoảng cách tới biển/trung tâm/điểm tham quan, đi lại, khu vực xung quanh, tiếng ồn từ bên ngoài.
- `phong`: kích thước, nội thất, giường, phòng tắm, thiết bị trong phòng, view từ phòng, cách âm, giấc ngủ.
- `gia_tri`: đáng tiền hay không, giá cả, phụ thu, tính tiền sai.
- `an_uong`: bữa sáng, nhà hàng, bar của khách sạn, đồ ăn, đồ uống, thực đơn.
- `tien_nghi`: hồ bơi chung, spa, gym, khuôn viên, tour, đưa đón, WiFi, bãi đỗ xe, thang máy, sảnh, cơ sở vật chất chung.
- `_khen` = có lời khen; `_che` = có lời chê, kể cả chê nhẹ, "bình thường", "tạm được", góp ý cải thiện.

Quy tắc:
1. Với MỖI nhãn trong `nhan`, chép NGUYÊN VĂN 1 hoặc vài cụm từ trong `text` là lý do của nhãn đó. Phải giống từng ký tự
   (giữ nguyên chính tả sai, viết tắt, không dấu, hoa thường, dấu câu bên trong). Không sửa, không tóm tắt, không thêm "...".
2. Mỗi cụm ngắn nhất mà vẫn đủ ý: thường gồm từ chỉ khía cạnh + từ khen/chê nếu chúng đứng gần nhau (vd "phòng rộng",
   "nv ko nhiệt tình lắm"). Không lấy cả câu dài khi chỉ một phần là lý do. Không lấy cụm chỉ có "tốt", "ok" đứng một mình
   nếu từ chỉ khía cạnh đứng ngay cạnh.
3. Một ý nói ở nhiều chỗ thì liệt kê đủ các chỗ (tối đa 4 cụm mỗi nhãn).
4. Vừa khen vừa chê cùng khía cạnh: cụm khen vào `_khen`, cụm chê vào `_che`, không dùng chung một cụm cho cả hai trừ khi
   chính cụm đó vừa khen vừa chê (vd "phòng rộng nhưng cũ" có thể tách "phòng rộng" và "cũ" → ưu tiên tách).
5. Lời khen chê chung cho cả khách sạn ("tuyệt vời", "sẽ quay lại") KHÔNG phải bằng chứng cho khía cạnh nào.
6. Không tìm được chỗ nào hợp lý cho một nhãn thì để danh sách rỗng `[]`. Không đoán, không lấy cụm không liên quan.
7. Chỉ trả lời đúng các khóa có trong `nhan`.

Đầu ra: mỗi review một dòng JSON, đúng thứ tự đầu vào:
`{"id": "<id>", "bang_chung": {"<nhãn>": ["<cụm 1>", "<cụm 2>"], ...}}`

Ví dụ (tự đặt):
- text "Ks gần biển, nv nhiệt tình nhưng phòng hơi nhỏ và wifi yếu. Bữa sáng tạm." ; nhan ["vi_tri_khen","nhan_vien_khen","phong_che","tien_nghi_che","an_uong_che"]
  → `{"id": "x1", "bang_chung": {"vi_tri_khen": ["gần biển"], "nhan_vien_khen": ["nv nhiệt tình"], "phong_che": ["phòng hơi nhỏ"], "tien_nghi_che": ["wifi yếu"], "an_uong_che": ["Bữa sáng tạm"]}}`
- text "phong sach se, view dep, gia hoi cao so voi chat luong" ; nhan ["sach_se_khen","phong_khen","gia_tri_che"]
  → `{"id": "x2", "bang_chung": {"sach_se_khen": ["phong sach se"], "phong_khen": ["view dep"], "gia_tri_che": ["gia hoi cao so voi chat luong"]}}`
- text "Mọi thứ đều ổn, lễ tân hỗ trợ check in sớm. Hồ bơi đẹp nhưng hơi đông, nên có thêm khăn." ; nhan ["nhan_vien_khen","tien_nghi_khen","tien_nghi_che"]
  → `{"id": "x3", "bang_chung": {"nhan_vien_khen": ["lễ tân hỗ trợ check in sớm"], "tien_nghi_khen": ["Hồ bơi đẹp"], "tien_nghi_che": ["hơi đông", "nên có thêm khăn"]}}`
