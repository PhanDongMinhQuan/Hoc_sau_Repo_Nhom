# Đọc trước khi chạy, Nhóm 20

| Nội dung | Vị trí |
| --- | --- |
| Hướng dẫn tổng quát, kết quả, lệnh chạy | README.md |
| Đề cương | proposal/Nhom20_NhanDangHoatDong_CNN_GRU_Proposal.pdf |
| Báo cáo in A4 và bản chỉnh sửa | bao_cao/Bao_cao_Nhom20.pdf và .docx |
| Slide thuyết trình và bản xem PDF | trinh_bay/Slide_Nhom20.pptx và .pdf |
| Poster để in | trinh_bay/Poster_Nhom20.pdf, bản nháp đầu, chưa cập nhật theo slide mới |
| Thành viên và phân công | THANH_VIEN.md |
| Ghi nhận AI và nguồn bên ngoài | AI_USAGE.md |
| Mã PyTorch, notebook, unit test | scripts/, notebooks/, tests/ |
| Trọng số và cấu hình | experiments/phase2/main/ |
| Dự đoán, bảng so sánh và ablation | experiments/phase3/ |
| Kết quả huấn luyện lại | experiments/kiem_tra_lap_lai/ |
| Kiểm chứng độc lập 15 checkpoint | experiments/kiem_chung_doc_lap/ |
| Demo và video | demo/app.py và demo/Demo_Nhom20.mp4 |
| Nhật ký thực nghiệm | NHAT_KY_THUC_NGHIEM.md và NhatKy_ThucNghiem_Nhom20.xlsx |

## Chạy lại

Mở terminal tại thư mục chứa tệp này (PROJECT_CK).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py # tải UCI HAR vào data/UCI HAR Dataset
```

Nếu đã có sẵn tệp ZIP của UCI HAR, dùng `python scripts/download_data.py --zip <đường dẫn ZIP>` thay cho bước tải. Sau đó kiểm tra nhanh:

```bash
python -m pytest -q tests
python scripts/verify_checkpoints.py "data/UCI HAR Dataset" experiments/kiem_chung_doc_lap
python scripts/predict_baseline.py experiments/phase1/validation_example_4695.csv experiments/phase1
```

Lệnh thứ hai nạp 15 checkpoint và chấm lại test trên CPU, mất dưới một phút. Lệnh thứ ba dùng checkpoint thử M0 của giai đoạn 1. Lệnh huấn luyện lại từng giai đoạn nằm trong README.md. Ứng dụng Streamlit dùng checkpoint chính M0 seed 91; lệnh chạy nằm trong demo/README.md. Các tệp CSV kết quả dùng dấu chấm thập phân.
