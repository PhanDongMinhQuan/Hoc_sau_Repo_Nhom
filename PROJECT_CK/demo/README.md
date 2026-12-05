# Demo nhận dạng hoạt động

Từ thư mục chứa README chính, sau khi kích hoạt môi trường Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m streamlit run demo/app.py
```

Ứng dụng dùng checkpoint CNN-GAP seed 91 đã chọn bằng validation trước khi mở test. Mở ứng dụng để thử mẫu có sẵn hoặc tải lên CSV 128 dòng theo thứ tự cột của tệp ví dụ trong experiments/phase1. Dữ liệu đầu vào ở đơn vị g cho gia tốc và rad/s cho con quay, đã qua tiền xử lý theo UCI HAR. Ứng dụng chuẩn hóa theo train trước khi suy luận. Video Demo_Nhom20.mp4 minh họa các thao tác trên ứng dụng chạy thật.
Mở mục “Đối chiếu dự đoán và nguồn minh chứng” để kiểm tra nhãn của ví dụ xác thực. CSV tự tải lên chỉ có tín hiệu nên nhóm không suy ra nhãn thật cho dữ liệu này.
