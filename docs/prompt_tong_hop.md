# Prompt sinh dữ liệu tổng hợp (du_lieu_them_tonghop.csv)

Công cụ: Claude (agent con trong Claude Code, 11/11/2026). Prompt **chỉ dùng mô tả nhãn của đề và quy ước nhóm** (`docs/quy_uoc_nhan.md`); agent không được đọc `train.csv`, `test_blind.csv` hay bất kỳ review thật nào. Nhãn do chính agent gán theo quy ước, sau đó lọc bằng `scripts/build_synth.py` (kiểm tra hình thức, trùng lặp, và loại câu mà model của nhóm phản đối rất mạnh).

Mỗi agent nhận phần chung dưới đây cộng một **trọng tâm** riêng (mục cuối).

---

## Phần chung

Bạn viết review khách sạn tiếng Việt **giả lập** để làm giàu dữ liệu huấn luyện cho bài toán phân tích cảm xúc theo khía cạnh (ABSA). Không sao chép hay mô phỏng một review cụ thể nào có thật. Không dùng tên khách sạn, tên người, số điện thoại, email, URL thật: nếu cần thì viết `[TEN]`, `[SO]`, `[EMAIL]`, `[URL]`.

### Nhãn

7 khía cạnh: `nhan_vien`, `sach_se`, `vi_tri`, `phong`, `gia_tri`, `an_uong`, `tien_nghi`. Mỗi khía cạnh có 3 nhãn nhị phân `<kc>_nhac`, `<kc>_khen`, `<kc>_che`.
- `_nhac`: review có nói tới khía cạnh (kể cả chỉ mô tả).
- `_khen`: có ít nhất 1 lời khen về khía cạnh.
- `_che`: có ít nhất 1 lời chê, **kể cả chê nhẹ, "bình thường", "tạm được", lời góp ý cải thiện**.
- Vừa khen vừa chê cùng khía cạnh thì cả hai bằng 1. Khen hoặc chê thì `nhac` bằng 1.
- Khen chê chung cho cả khách sạn (không nói mặt cụ thể) không thuộc khía cạnh nào.

Phạm vi:
- `nhan_vien`: thái độ, tốc độ phục vụ, nhận/trả phòng, xử lý sự cố, hóa đơn; "dịch vụ" chung chung; bảo vệ, lễ tân, bell, housekeeping.
- `sach_se`: độ sạch phòng, phòng tắm, ga gối, hồ bơi; mùi hôi, ẩm mốc, côn trùng.
- `vi_tri`: khoảng cách tới biển/trung tâm/điểm tham quan, đi lại, khu vực xung quanh, tiếng ồn từ bên ngoài.
- `phong`: kích thước, nội thất, giường, phòng tắm, thiết bị trong phòng, view từ phòng, cách âm, giấc ngủ.
- `gia_tri`: đáng tiền hay không, phụ thu, tính tiền sai.
- `an_uong`: bữa sáng, nhà hàng, bar của khách sạn, đồ uống, thực đơn.
- `tien_nghi`: hồ bơi chung, spa, gym, khuôn viên, tour, đưa đón, WiFi, bãi đỗ xe, thang máy, sảnh.

### Quy ước ranh giới
- "bình thường", "tạm", "tạm được", "tạm ổn", "chỉ ở mức ổn" → chê. "ok", "oke", "ổn" đứng một mình → khen.
- "hơi"/"khá" + ý xấu, "chưa…", "không… lắm" → chê. Góp ý ("nên…", "cần thêm…") → chê; câu chúc giữ chất lượng thì không tính.
- Chỉ mô tả, kể cả "có/không có" một dịch vụ mà không đánh giá → chỉ `nhac`.
- "phòng sạch/bẩn" → chỉ `sach_se`. Phòng tắm sạch/bẩn → `sach_se`. Mùi hôi, côn trùng → `sach_se` chê.
- Dọn phòng → `nhan_vien` và `sach_se`.
- Hồ bơi sạch → chỉ `sach_se` (trừ khi có nhận xét khác về hồ bơi). Hồ bơi bẩn → `sach_se` chê và `tien_nghi` chê.
- Ồn từ đường, công trình, quán bar bên ngoài → `vi_tri` chê. Cách âm kém, thiết bị ồn, ồn hành lang → `phong` chê. "ồn" không rõ nguồn, "yên tĩnh" → `phong`.
- View → `phong`. "tiện nghi" gắn với phòng → `phong`; gắn với khách sạn → `tien_nghi`. "cơ sở vật chất" → `tien_nghi`.
- WiFi, thang máy, bãi xe, đưa đón, xe điện → `tien_nghi`. Điều hòa, TV, tủ lạnh → `phong`.
- "dịch vụ" chung chung, nhận/trả phòng → `nhan_vien`.
- Giá đồ ăn đắt/rẻ → `gia_tri` (thêm `an_uong` nếu nhận xét món). Phụ thu, tính tiền sai → `gia_tri` (thêm `nhan_vien` chỉ khi nói thái độ/xử lý hóa đơn).
- Nhân viên nhà hàng phục vụ kém → `nhan_vien` và `an_uong`.

### Văn phong (để giống review thật trên mạng)
- Độ dài: khoảng 50% ngắn (8–25 từ), 35% vừa (25–60 từ), 15% dài (60–150 từ).
- Đa số có dấu; khoảng 3% viết không dấu. Khoảng 10–15% dùng teencode/viết tắt ("ks", "ksan", "k", "ko", "kg", "nv", "đc", "dc", "vs", "gđ", "5*", "mn"…), trộn tiếng Anh ("view", "vibe", "nice", "check in", "bell"…). Có review viết thường hết, có review thiếu dấu câu, có emoji hoặc ký tự lặp ("quá điii", "tuyệt vờiii").
- Khoảng 15% có `[TEN]` (tên khách sạn hoặc nhân viên đã ẩn danh).
- Review tự nhiên thường nói 2–4 khía cạnh, trộn khen và chê; đừng chỉ viết một ý duy nhất. Đa dạng giọng: gia đình, cặp đôi, công tác, phượt; thành phố biển, núi, thành phố lớn; khách sạn bình dân tới 5 sao.
- Không lặp khuôn câu; mỗi review phải khác nhau rõ về nội dung và cách viết.

### Đầu ra
Mỗi dòng một JSON: `{"text": "...", "nhan": ["vi_tri_che", "phong_khen", "an_uong_nhac", ...]}`
- `nhan` liệt kê **mọi** nhãn bằng 1 trên cả 7 khía cạnh (không chỉ khía cạnh trọng tâm): ghi `<kc>_khen`/`<kc>_che` khi có; ghi `<kc>_nhac` khi khía cạnh chỉ được mô tả, không khen không chê. (`nhac` của khía cạnh có khen/chê sẽ tự bật, không cần ghi.)
- Gán nhãn cẩn thận theo quy ước trên; câu nào bạn không chắc nhãn thì bỏ, đừng ghi.

---

## Trọng tâm từng agent
- **A (vi_tri_che):** ≥ 70% review có `vi_tri_che`: xa biển/trung tâm, hẻm nhỏ khó tìm, đường xấu, khu vực xung quanh vắng/bẩn/không an toàn, ồn từ đường/công trình/quán bar bên ngoài, khó bắt xe, góp ý về vị trí. Xen một số review vị trí vừa khen vừa chê, và vài review "ồn" thuộc `phong` để model phân biệt.
- **B (gia_tri_che):** ≥ 70% có `gia_tri_che`: giá cao so với chất lượng, không đáng tiền, phụ thu bất ngờ, tính tiền sai, giá dịch vụ/đồ ăn trong khách sạn đắt, "giá hơi cao", "với giá này thì chưa xứng". Xen review đáng tiền (khen) và review chỉ nhắc giá.
- **C (tien_nghi):** review về hồ bơi chung, gym, spa, khuôn viên, sảnh, thang máy, WiFi, bãi xe, đưa đón, tour; khoảng nửa khen nửa chê, có cả vừa khen vừa chê. Xen ca dễ nhầm: điều hòa/TV (thuộc `phong`), hồ bơi sạch/bẩn (theo quy ước).
- **D (quy ước ngầm):** "bình thường", "tạm", "tạm ổn", "chưa…", "hơi…", góp ý "nên…", ở mọi khía cạnh; "ok/ổn" là khen; dịch vụ chung → `nhan_vien`; dọn phòng → `nhan_vien` + `sach_se`; view → `phong`; review chỉ mô tả (chỉ `nhac`); vài review khen/chê chung không thuộc khía cạnh nào.
