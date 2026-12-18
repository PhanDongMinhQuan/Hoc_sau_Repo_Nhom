# So sánh CNN-GAP và CNN-GRU

Mở terminal ở thư mục gốc của bài nộp. [Video thao tác 75 giây](Demo_Nhom20.mp4)

```bash
python -m pip install -r requirements.txt
python -m streamlit run demo/app.py
```

Ứng dụng nạp M0 seed 91 đã chọn trước khi mở test và F seed 38 có Macro-F1 xác thực cao nhất trong ba lượt F chính. Tám mẫu của người 23 nằm trong [samples](samples/) và có thể dùng ngay. Số dòng tính từ 1 trong tập train chính thức UCI HAR. Nhóm tách người này vào tập xác thực.

- Dòng 4838 có nhãn lên cầu thang. M0 dự đoán đúng với điểm 49,7%, F chọn đi bộ với điểm 99,6%.
- Dòng 4695 có nhãn đứng. Cả hai mô hình đều dự đoán ngồi.
- Sáu mẫu còn lại minh họa dự đoán đúng cho sáu hoạt động. Các điểm softmax chưa hiệu chuẩn.

CSV UTF-8 dùng dấu phẩy, một dòng tiêu đề và 128 dòng số đo ở 50 Hz theo [mẫu](samples/uci_4838.csv). Thứ tự là body_acc, total_acc và body_gyro, mỗi nhóm gồm x, y, z. Gia tốc tính bằng g, vận tốc góc tính bằng rad/s. Dùng tín hiệu đã xử lý theo UCI HAR trước chuẩn hóa. Ứng dụng chuẩn hóa theo tập train. Tệp tải lên tối đa 1 MB. Với CSV riêng, ứng dụng hiển thị dự đoán và điểm softmax vì tệp chỉ chứa tín hiệu.

## Kiểm tra kết quả từ terminal

```bash
python scripts/predict.py demo/samples/uci_4838.csv --run M0_91
python scripts/predict.py demo/samples/uci_4838.csv --run F_38
```

Tham số `--run` nhận một mã trong [danh sách 15 checkpoint chính](../experiments/phase2/main_checkpoints.csv). Mặc định là `F_38`. Cả cửa sổ mẫu và CSV tự tải đều qua cùng bộ đọc, bước chuẩn hóa và mô hình PyTorch.

Mẫu nằm trong tập xác thực của [UCI HAR](https://doi.org/10.24432/C54S4K), Reyes-Ortiz và cộng sự (2013), CC BY 4.0. Nhóm ghép chín tệp tín hiệu gốc thành một CSV cho mỗi cửa sổ bằng [demo_samples.py](../scripts/demo_samples.py).
