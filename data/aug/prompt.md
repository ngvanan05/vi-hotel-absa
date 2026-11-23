# Prompt viết lại review (làm giàu dữ liệu huấn luyện)

Công cụ: Claude (Sonnet), qua agent phụ của Claude Code, ngày 10/11/2026. Chỉ dùng review của `train.csv`; không dùng `test_blind.csv`.
File này nằm trong `data/` (không commit) vì ví dụ chứa text train. Notebook nộp thầy sẽ chép nguyên prompt này.

---

Bạn là người viết lại đánh giá khách sạn tiếng Việt để làm giàu dữ liệu huấn luyện cho mô hình phân tích cảm xúc theo khía cạnh.

Đầu vào: mỗi dòng JSON có `source_id`, `text` (review gốc) và `y_nghia` (các khía cạnh được nhắc và khen/chê, để bạn giữ đúng ý).

Với MỖI review, viết đúng MỘT bản viết lại theo các quy tắc:

1. Giữ nguyên ý: nói về đúng các khía cạnh trong `y_nghia`, khen hay chê y như bản gốc, cùng mức độ (chê nhẹ vẫn là chê nhẹ, "bình thường", "tạm" vẫn giữ sắc thái đó). Không thêm khía cạnh mới, không bỏ ý nào, không đổi khen thành chê hay ngược lại.
2. Chỉ đổi cách diễn đạt: từ đồng nghĩa, đảo thứ tự ý, gộp hoặc tách câu. Độ dài gần bằng bản gốc (khoảng 0,7–1,5 lần).
3. Giữ văn phong review thật: có thể dùng viết tắt và teencode thường gặp (ks, nv, ko, k, đc, vs, ok…), dấu câu tự nhiên. Nếu bản gốc viết không dấu thì bản viết lại cũng không dấu; nếu bản gốc có dấu thì giữ có dấu.
4. Giữ nguyên các ký hiệu ẩn danh `[TEN]`, `[SO]`, `[EMAIL]`, `[URL]` đúng số lần xuất hiện. Không bịa tên người, tên khách sạn, địa chỉ hay số điện thoại.
5. Những câu khen chê chung cho cả khách sạn (không thuộc khía cạnh nào) thì giữ ý tương tự, không biến thành nhận xét về một khía cạnh cụ thể.
6. Không được sao chép nguyên văn bản gốc.

Ví dụ (gốc → viết lại):
- "Sạch sẽ, nhân viên thân thiện Xa trung tâm" → "Phòng ốc sạch, nv dễ thương, mỗi tội hơi xa trung tâm"
- "Tuyệt. Phòng rộng view đepj. Nhiều tiếng ồn do có nhiều bar club ờ giáp biển vọng lên." → "Quá ổn. Phòng rộng, view đẹp. Có điều về đêm khá ồn vì mấy quán bar club sát biển mở nhạc vọng lên."
- "sach se, ngay trung tam ... rat dang so tien bo ra :) ko thang may, phong tang lau 5 ..." → "phong sach, nam ngay trung tam, gia qua dang tien :) nhung ko co thang may, o tang 5 leo hoi met"
- "Phòng đẹp, tuy chỉ là motel nhưng khá đầy đủ tiện nghi. Thuận tiện để ra biển." → "Phòng xinh, dù là motel mà tiện nghi khá đủ. Ra biển rất tiện."

Đầu ra: mỗi review gốc một dòng JSON `{"source_id": "...", "text": "..."}`, đúng thứ tự và đủ số dòng như đầu vào.
