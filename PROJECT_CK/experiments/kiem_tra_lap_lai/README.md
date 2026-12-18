# Kiểm tra lại các giai đoạn 1–3

Ngày 04/12/2026, kiểm tra riêng hai tình huống trên cùng máy.

1. **Nạp lại trọng số đã nộp trong repo.** Chia tập theo mã người và thống kê chuẩn hóa được đối chiếu với dữ liệu UCI. Cả 27 checkpoint có điểm xác thực khớp log và epoch đầu tiên đạt điểm tốt nhất. Nạp 15 checkpoint chính trên CPU và so sánh từng nhãn cho kết quả khớp đủ 44.205 dự đoán test. Tạo lại mẫu bootstrap bằng cách ghép các dòng gốc của người được lấy mẫu, rồi tính lại Macro-F1 cho từng seed. Các cận của cả bốn khoảng khớp trong dung sai tuyệt đối 1e-12.
2. **Huấn luyện lại từ đầu.** Thư mục mới, cùng nguồn dữ liệu, manifest, seed 17 cho pilot và ba seed 38, 53, 91 cho đợt chính. SHA-256 của manifest chia tập trùng nhau. Hai đợt đều chọn lr 0,001 và dropout 0,3. Môi trường GPU của nghiên cứu không ép PyTorch dùng thuật toán tất định. Chưa cô lập được nguyên nhân cụ thể của từng sai khác. Các CSV trong thư mục này thuộc đợt lặp bổ sung.

| Macro-F1 test | Đợt chính | Đợt lặp |
| --- | ---: | ---: |
| M0 | 0,9051 | 0,9052 |
| M1 | 0,9111 | 0,9111 |
| F | 0,9194 | 0,9092 |
| A1 | 0,8989 | 0,9044 |
| A2 | 0,8395 | 0,8206 |

**Kết luận sau rà soát.** F chưa đạt tiêu chí ưu thế thực tiễn trước cả hai đối chứng ở cả hai đợt. F−A2 đạt 0,0799 và 0,0887, cùng dấu dương ở cả ba seed trong từng đợt. F−A1 đạt 0,0205 ở đợt chính nhưng chỉ 0,0049 ở đợt lặp; khoảng bootstrap thứ hai bao gồm 0. Vì vậy bằng chứng cho đóng góp của con quay yếu hơn bằng chứng cho gia tốc toàn phần. Hai đợt dùng cùng chín người test; không gộp thành sáu seed hoặc coi là hai tập test độc lập.

## Phạm vi lưu trữ

Đợt lặp GPU được lưu dưới dạng bảng kết quả. [Danh mục mã băm](main_checkpoints.csv) ghi tên các tệp trọng số ở lần chạy gốc. Các đường dẫn `main/...` trong danh mục này thuộc máy chạy lần hai. Bài nộp lưu [nhãn dự đoán từng cửa sổ](test_predictions.csv), [các lượt huấn luyện](main_runs.csv) và [kết quả bootstrap](paired_bootstrap.csv) để tính lại điểm và chênh lệch của đợt lặp.

Các trọng số dùng để chấm **kết quả chính** nằm trong [phase2/main](../phase2/main/). Để tự chạy một đợt lặp từ đầu, thực hiện lại ba giai đoạn trong [hướng dẫn tái lập](../../README.md#7-hướng-dẫn-chạy-lại) với thư mục đầu ra mới. Hai đợt dùng cùng thiết kế, còn trọng số GPU có thể dao động giữa các lần huấn luyện.
