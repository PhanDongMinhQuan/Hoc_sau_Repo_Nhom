# Đọc trước khi chạy, Nhóm 20

Đề tài: Nhận dạng hoạt động người từ cảm biến điện thoại bằng CNN-GRU. Nhóm trưởng: Phan Đồng Minh Quân, 3123580038. Thành viên: Võ Minh Tiến, 3123580053.

Repository GitHub: https://github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom, thư mục `PROJECT_CK/`. Lịch sử commit ghi từng giai đoạn và người thực hiện.

## Sản phẩm theo yêu cầu nộp bài

| Yêu cầu | Vị trí trong bài nộp |
| --- | --- |
| Báo cáo | `bao_cao/Bao_cao_Nhom20.pdf` để đọc và in, `bao_cao/Bao_cao_Nhom20.docx` bản chỉnh sửa |
| Slide và poster | `trinh_bay/Slide_Nhom20.pptx`, `trinh_bay/Slide_Nhom20.pdf`; poster A1 dọc `trinh_bay/Poster_Nhom20.pdf` để in, `trinh_bay/Poster_Nhom20.pptx` bản chỉnh sửa |
| Mã nguồn PyTorch | Tiền xử lý `scripts/har_data.py`, `scripts/phase1.py`; mô hình và huấn luyện `scripts/phase2.py`; đánh giá `scripts/evaluate_test.py`; suy luận `scripts/predict_baseline.py`, `demo/app.py`; kiểm chứng `scripts/verify_checkpoints.py`; vẽ hình `scripts/make_figures.py` |
| Cấu hình | `experiments/phase2/selected_config.json` và `config.json` trong từng thư mục lượt chạy |
| Dataset | Không kèm trong bài nộp vì là dữ liệu công khai. Nguồn: https://doi.org/10.24432/C54S4K, giấy phép CC BY 4.0. Tải bằng `python scripts/download_data.py`. Cách tổ chức và chia dữ liệu: README.md mục 2 và `experiments/phase1/split_manifest.json` |
| Bảng so sánh và ablation | `experiments/phase3/test_summary.csv`, `experiments/phase3/paired_bootstrap.csv`, sheet Ket_qua trong `NhatKy_ThucNghiem_Nhom20.xlsx` |
| Biểu đồ huấn luyện | `epochs.csv` trong từng lượt chạy, `experiments/phase2/main_curves.png`, `bao_cao/hinh/f06_duong_hoc.png` |
| Hình minh họa và phân tích lỗi | `bao_cao/hinh/`, `experiments/phase3/test_predictions.csv`, `test_classes.csv`, `test_subjects.csv` |
| Checkpoint | 12 lượt dò trong `experiments/phase2/pilots/`, 15 lượt chính trong `experiments/phase2/main/`, mỗi tệp `best.pt` dưới 200 KB, có SHA-256 trong `main_checkpoints.csv` |
| Minh chứng tái lập | `experiments/kiem_tra_lap_lai/` cho đợt huấn luyện lại, `experiments/kiem_chung_doc_lap/` cho kiểm chứng độc lập |
| Notebook | `notebooks/phase1_eda.ipynb` |
| README, requirements | `README.md`, `requirements.txt`, `demo/requirements.txt` |
| Tài liệu tham khảo | `references/README.md`, `references/references.bib` |
| Demo và video | `demo/app.py`, `demo/README.md`, `demo/Demo_Nhom20.mp4` |
| Thành viên và phân công | `THANH_VIEN.md`; tỷ lệ phần trăm đóng góp chốt ở bản nộp cuối kỳ |
| Công cụ AI và nguồn bên ngoài | `AI_USAGE.md` |
| Nhật ký thực nghiệm | `NHAT_KY_THUC_NGHIEM.md`, `NhatKy_ThucNghiem_Nhom20.xlsx` |
| Đề cương | `proposal/Nhom20_NhanDangHoatDong_CNN_GRU_Proposal.pdf` |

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
