# Giai đoạn 3 · Đánh giá theo người

Đánh giá 15 checkpoint đã khóa trên 2.947 cửa sổ từ chín người trong tập test chính thức. Trước đợt đánh giá, nhóm chọn M0 seed 91 làm checkpoint minh họa bằng Macro-F1 xác thực. Mã băm của từng checkpoint khớp danh mục giai đoạn 2.

| Mô hình | Macro-F1 trung bình ± độ lệch chuẩn | Accuracy | Trung vị CPU, ms | p95 CPU, ms |
| --- | ---: | ---: | ---: | ---: |
| M0 · CNN-GAP | 0,9051 ± 0,0052 | 0,9042 | 0,423 | 0,584 |
| M1 · CNN-MLP-GAP | 0,9111 ± 0,0040 | 0,9109 | 0,542 | 0,889 |
| F · CNN-GRU | 0,9194 ± 0,0182 | 0,9191 | 2,136 | 3,745 |
| A1 · bỏ con quay | 0,8989 ± 0,0284 | 0,8996 | 1,964 | 2,587 |
| A2 · bỏ gia tốc toàn phần | 0,8395 ± 0,0366 | 0,8384 | 1,973 | 2,490 |

## Câu hỏi nghiên cứu

| Chênh lệch Macro-F1 | Trung bình | Khoảng bootstrap 95% | Số seed có chênh lệch dương |
| --- | ---: | ---: | ---: |
| F − M0 | 0,0143 | [0,0051; 0,0261] | 2/3 |
| F − M1 | 0,0083 | [−0,0028; 0,0207] | 2/3 |
| F − A1 | 0,0205 | [0,0003; 0,0468] | 3/3 |
| F − A2 | 0,0799 | [0,0425; 0,1169] | 3/3 |

**RQ1.** CNN-GRU có điểm trung bình cao nhất nhưng chênh lệch với cả hai đối chứng đều âm ở seed 53. Giả thuyết về ưu thế thực tiễn trước cả hai đối chứng chưa đạt quy ước đã đăng ký. Độ trễ trung vị của F gấp 5,05 lần M0 và 3,94 lần M1.

**RQ2.** Cả hai ablation đều vượt ngưỡng chênh lệch 0,01 và cùng dấu ở cả ba seed. Đóng góp của con quay còn bất định do cận dưới gần 0. Mất gia tốc toàn phần ảnh hưởng mạnh đến tư thế ngồi và đứng. Trong cấu hình F seed 38, nhầm đứng thành ngồi xuất hiện 74 lần. Hai hình PNG minh họa ma trận nhầm lẫn và hai cửa sổ có cùng nhãn thật.

Các khoảng được tính bằng 2.000 lần lấy mẫu lại chín người có hoàn lại, seed 38. Cùng một bộ trọng số theo người được áp dụng cho cả hai mô hình và ba seed. Mỗi lần tính lại Macro-F1 trên toàn bộ cửa sổ đã lấy mẫu, rồi lấy chênh lệch trung bình qua seed. Độ trễ dùng một luồng CPU, batch 1, làm nóng 50 lần và đo 1.000 cửa sổ cho mỗi checkpoint. Bảng gộp độ trễ của ba seed.

## Tái lập

Từ PROJECT_CK, dùng lệnh sau để ghi kết quả vào thư mục mới.

```bash
python scripts/evaluate_test.py "data/UCI HAR Dataset" experiments/reproduction/test
```

test_predictions.csv lưu mã người, dòng gốc, nhãn thật và 15 dự đoán theo hệ nhãn UCI từ 1 đến 6. test_classes.csv và test_subjects.csv cho phép tra kết quả từng lớp và từng người. test_runs.csv chứa từng seed. test_summary.csv tổng hợp cả balanced accuracy, số tham số và tổng thời gian các epoch huấn luyện trung bình. paired_bootstrap.csv ghi chênh lệch theo seed. Thời gian đo thực tế có thể thay đổi theo tải máy.

## Kiểm tra khi huấn luyện lại

[Đợt kiểm tra bổ sung](../kiem_tra_lap_lai/README.md) cho thấy kết quả về gia tốc toàn phần lặp lại, còn chênh lệch khi bỏ con quay nhỏ hơn và đổi dấu theo seed. Các con số phía trên thuộc đợt chính đã khóa.
