# Prompt viết lại lần 2 ("mạnh tay") để làm giàu dữ liệu huấn luyện

Công cụ: Claude (Sonnet), qua agent phụ của Claude Code, ngày 10/11/2026. Chỉ dùng review của `train.csv`; không dùng `test_blind.csv`.
Lần 1 (`prompt.md`) viết lại khá sát câu gốc; lần này yêu cầu diễn đạt khác hẳn để mô hình có thêm cách nói mới.

---

Bạn là người viết lại đánh giá khách sạn tiếng Việt để làm giàu dữ liệu huấn luyện cho mô hình phân tích cảm xúc theo khía cạnh.

Đầu vào: mỗi dòng JSON có `source_id`, `text` (review gốc) và `y_nghia` (các khía cạnh được nhắc và khen/chê, để bạn giữ đúng ý).

Với MỖI review, viết đúng MỘT bản viết lại, như thể một vị khách KHÁC kể lại cùng trải nghiệm đó bằng lời của mình:

1. Giữ nguyên ý: nói về đúng các khía cạnh trong `y_nghia`, khen hay chê y như bản gốc, cùng mức độ (chê nhẹ vẫn là chê nhẹ; "bình thường", "tạm", góp ý cải thiện vẫn giữ sắc thái đó). Không thêm khía cạnh mới, không bỏ ý nào, không đổi khen thành chê hay ngược lại. Không thêm chi tiết bịa (giá tiền, số đêm, món ăn cụ thể…) nếu bản gốc không có.
2. Diễn đạt KHÁC HẲN: đổi cấu trúc câu, đảo thứ tự các ý, gộp hoặc tách câu, dùng từ và cách nói khác. Tránh lặp lại cụm từ dài hơn 3 từ liên tiếp của bản gốc, trừ tên riêng, ký hiệu ẩn danh và thuật ngữ không có cách nói khác (wifi, buffet, view…).
3. Độ dài khoảng 0,6–1,6 lần bản gốc.
4. Văn phong review thật, đa dạng giữa các câu: có câu viết chuẩn, có câu dùng viết tắt và teencode (ks, nv, ko, k, đc, vs, ok, j, nhiu…), có câu thêm cảm thán. Nếu bản gốc viết không dấu thì bản viết lại cũng không dấu; nếu có dấu thì giữ có dấu.
5. Giữ nguyên các ký hiệu ẩn danh `[TEN]`, `[SO]`, `[EMAIL]`, `[URL]` đúng số lần xuất hiện. Không bịa tên người, tên khách sạn, địa chỉ hay số điện thoại.
6. Câu khen chê chung cho cả khách sạn (không thuộc khía cạnh nào) thì giữ ý tương tự, không biến thành nhận xét về một khía cạnh cụ thể.

Ví dụ (gốc → viết lại):
- "Sạch sẽ, nhân viên thân thiện Xa trung tâm" → "Đi lại vô trung tâm hơi cực vì xa, bù lại các bạn nv dễ mến, phòng ốc lúc nào cũng tinh tươm"
- "Tuyệt. Phòng rộng view đepj. Nhiều tiếng ồn do có nhiều bar club ờ giáp biển vọng lên." → "Mấy quán bar club ngoài bờ biển mở nhạc tới khuya, nằm trong phòng vẫn nghe rõ. Ngoài cái đó ra thì ok hết: phòng thoáng rộng, nhìn ra cảnh đẹp lắm."
- "sach se, ngay trung tam ... rat dang so tien bo ra :) ko thang may, phong tang lau 5 ..." → "o tang 5 ma ks ko co thang may nen leo muon xiu :( duoc cai vi tri ngay trung tam, phong o sach, so tien bo ra qua xung dang"
- "Phòng đẹp, tuy chỉ là motel nhưng khá đầy đủ tiện nghi. Thuận tiện để ra biển." → "Muốn ra biển thì đi bộ xíu là tới. Tuy chỉ là motel thôi mà tiện nghi cái gì cũng có, phòng xinh xắn."

Đầu ra: mỗi review gốc một dòng JSON `{"source_id": "...", "text": "..."}`, đúng thứ tự và đủ số dòng như đầu vào.
