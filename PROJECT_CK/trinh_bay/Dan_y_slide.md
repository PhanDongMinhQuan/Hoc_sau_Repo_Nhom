# Nhóm 20 · Dàn ý thuyết trình 23 trang

Mỗi trang PowerPoint có ghi chú thuyết trình. Thời lượng gợi ý 12–15 phút. Mở Slide_Nhom20.pptx và nhấn F5, sau đó dùng phím mũi tên phải để lần lượt hiện các nhận xét. Bản PDF chứa toàn bộ nội dung để in.

| Trang | Người trình bày gợi ý | Ý chính |
| --- | --- | --- |
| 1–3 | Quân | Mở đầu bằng hai mẫu đứng ở dòng 305 và dòng 1. Giới thiệu cửa sổ 2,56 giây và sáu hoạt động. |
| 4–7 | Quân | Nêu hai RQ, ngưỡng 0,01, chia 16/5/9 người, đối chứng M1, 12 lượt dò. |
| 8–10 | Tiến | Đường học, 15 lượt chính và sự đảo hạng giữa M0 và F. |
| 11–14 | Tiến | Tác động khi bỏ kênh, lỗi theo lớp, người 9 và 10 chiếm 448/715 lỗi. |
| 15–16 | Tiến | Độ trễ p50, đợt GPU chạy lại, kiểm chứng checkpoint. |
| 17–18 | Quân | 25 lượt CPU, 5 lượt A3 và demo dòng 4838. Nếu cần, mở [video](../demo/Demo_Nhom20.mp4). |
| 19–20 | Quân | So sánh SVM trên 561 đặc trưng và diễn giải saliency theo nhóm kênh. |
| 21–23 | Cả nhóm | Trả lời RQ, nêu giới hạn và tiếp nhận câu hỏi. |

## Câu hỏi phản biện

**Vì sao F đứng đầu mà RQ1 chưa đạt?** F chỉ hơn M1 trung bình 0,0083, dưới ngưỡng 0,01 và chỉ dương ở 2/3 seed. Khoảng bootstrap chứa 0.

**Vì sao bootstrap theo người?** Các cửa sổ cùng người có liên hệ và chồng lấp. Mỗi lần lấy mẫu lại cùng các mã người cho hai mô hình để giữ cấu trúc ghép cặp.

**Vì sao vẫn dùng M0 trong demo?** M0 seed 91 đứng đầu trên xác thực trước khi mở test. F seed 38 cho phép đối chiếu hai cách tổng hợp chuỗi trên cùng tín hiệu.

**A3 trả lời câu hỏi nào?** A3 đo phần thông tin bổ sung của gia tốc cơ thể khi còn sáu kênh khác. F hơn A3 trung bình 0,0136 trên CPU. Phân tích này được bổ sung sau khi xem test.

**SVM có nhanh hơn toàn bộ quy trình CNN-GRU?** Thời gian SVM chỉ gồm bước phân loại 561 đặc trưng đã tính sẵn. Muốn so sánh toàn quy trình cần đo thêm chi phí trích đặc trưng.
