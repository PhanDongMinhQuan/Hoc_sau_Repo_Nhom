# Kết quả giai đoạn 2

Tiêu chí lựa chọn chung là trung bình của Macro-F1 xác thực tốt nhất của M0, M1 và F. Trong 12 lượt pilot, tổ hợp lr 0,001 và dropout 0,3 đạt 0,96950. Cùng tổ hợp này được dùng cho cả 15 lượt chính, với tối đa 60 epoch và dừng sớm sau 8 epoch không cải thiện.

| Cấu hình | Số tham số | Macro-F1 xác thực trung bình | Độ lệch chuẩn mẫu |
| --- | ---: | ---: | ---: |
| M0 · CNN-GAP | 12.358 | 0,9821 | 0,0084 |
| M1 · CNN-MLP-GAP | 37.190 | 0,9770 | 0,0082 |
| F · CNN-GRU | 37.318 | 0,9545 | 0,0084 |
| A1 · CNN-GRU che con quay | 37.318 | 0,9538 | 0,0052 |
| A2 · CNN-GRU che gia tốc toàn phần | 37.318 | 0,8280 | 0,0340 |

CNN-GRU đạt điểm thấp hơn cả hai đối chứng ở cả ba seed. Khi bỏ con quay, chênh lệch trung bình F−A1 là 0,0007 và đổi dấu giữa các seed. Khi bỏ gia tốc toàn phần, F−A2 là 0,1265 và dương ở cả ba seed. Đây là đánh giá trên năm người xác thực đã dùng để chọn epoch. [Giai đoạn 3](../phase3/README.md) trình bày kết quả trên chín người kiểm tra sau khi khóa checkpoint.

## Tệp đối chiếu

- pilot_selection.csv, pilot_runs.csv và selected_config.json ghi cách chọn cấu hình.
- main_runs.csv ghi thời điểm, số epoch, epoch tốt nhất, số tham số và thời gian từng lượt chính.
- validation_summary.csv và validation_deltas.csv ghi kết quả tổng hợp và chênh lệch ghép cặp theo seed.
- main_curves.png biểu diễn đường học của 15 lượt. Mỗi thư mục lượt chạy chứa config.json, epochs.csv, result.json và best.pt.
- checkpoint_audit.csv đối chiếu Macro-F1 sau khi nạp lại toàn bộ checkpoint chính trên CPU. main_checkpoints.csv ghi kích thước và SHA-256 của từng checkpoint đã khóa cho đợt đánh giá tiếp theo.

Lệnh chạy lại có trong README tại thư mục PROJECT_CK. Dữ liệu giai đoạn này chỉ đọc từ phần train chính thức của UCI. Mã nguồn và bản tổng hợp có sử dụng Codex.
