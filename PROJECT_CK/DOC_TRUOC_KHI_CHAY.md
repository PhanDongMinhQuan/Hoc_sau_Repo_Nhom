# Đọc trước khi chạy, Nhóm 20

Đề tài: Nhận dạng hoạt động người từ cảm biến điện thoại bằng CNN-GRU. Nhóm trưởng: Phan Đồng Minh Quân, 3123580038. Thành viên: Võ Minh Tiến, 3123580053.

[Thư mục đồ án trên GitHub](https://github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom/tree/main/PROJECT_CK) · [Các bước tái lập](README.md#7-hướng-dẫn-chạy-lại) · [Phân công](THANH_VIEN.md)

Mở thư mục có `requirements.txt` sau khi giải nén. Có thể thử ngay ứng dụng và hai mô hình bằng tám mẫu đi kèm. Để kiểm tra toàn bộ tập dữ liệu, dùng bước tải UCI ở cuối trang.

## Sản phẩm theo yêu cầu nộp bài

| Yêu cầu | Vị trí trong bài nộp |
| --- | --- |
| Báo cáo | `bao_cao/Bao_cao_Nhom20.pdf` để đọc và in, `bao_cao/Bao_cao_Nhom20.docx` bản chỉnh sửa |
| Slide và poster | `trinh_bay/Slide_Nhom20.pptx`, `trinh_bay/Slide_Nhom20.pdf`; poster A1 dọc `trinh_bay/Poster_Nhom20.pdf` để in, `trinh_bay/Poster_Nhom20.pptx` bản chỉnh sửa |
| Mã nguồn PyTorch | [Đọc và chuẩn hóa dữ liệu](scripts/har_data.py), [mô hình](scripts/models.py), [huấn luyện](scripts/phase2.py), [đánh giá](scripts/evaluate_test.py), [suy luận](scripts/predict.py), [kiểm chứng](scripts/verify_checkpoints.py) |
| Cấu hình | `experiments/phase2/selected_config.json` và `config.json` trong từng thư mục lượt chạy |
| Dataset | Tải riêng bằng script bên dưới. Nguồn: https://doi.org/10.24432/C54S4K, giấy phép CC BY 4.0. Tải bằng `python scripts/download_data.py`. Cách tổ chức và chia dữ liệu: README.md mục 2 và `experiments/phase1/split_manifest.json` |
| Bảng so sánh và ablation | `experiments/phase3/test_summary.csv`, `experiments/phase3/paired_bootstrap.csv`, sheet Ket_qua trong `NhatKy_ThucNghiem_Nhom20.xlsx` |
| Biểu đồ huấn luyện | `epochs.csv` trong từng lượt chạy, `experiments/phase2/main_curves.png`, `bao_cao/hinh/f06_duong_hoc.png` |
| Hình minh họa và phân tích lỗi | `bao_cao/hinh/`, `experiments/phase3/test_predictions.csv`, `test_classes.csv`, `test_subjects.csv` |
| Trọng số | [12 lượt dò](experiments/phase2/pilots/), [15 lượt chính](experiments/phase2/main/), [25 lượt CPU](experiments/bo_sung_cpu/main/) và [5 lượt A3](experiments/ablation_a3/main/). Mỗi `best.pt` dưới 200 KB. Danh mục SHA-256 của 45 lượt chấm test nằm trong `main_checkpoints.csv` của từng đợt. |
| Bổ sung | `experiments/bo_sung_cpu/` (25 lượt), `experiments/ablation_a3/` (5 lượt), `experiments/phan_tich_bo_sung/`, `experiments/saliency/`, `experiments/baseline_co_dien/` |
| Minh chứng tái lập | `experiments/kiem_tra_lap_lai/` cho đợt huấn luyện lại, `experiments/kiem_chung_doc_lap/` cho kiểm chứng độc lập |
| Notebook | [Phân bố lớp và truy nguyên một lỗi xác thực](notebooks/phase1_eda.ipynb) |
| README, requirements | `README.md`, `requirements.txt`, `demo/requirements.txt` |
| Tài liệu tham khảo | `references/README.md`, `references/references.bib` |
| Demo và video | `demo/app.py`, `demo/README.md`, `demo/Demo_Nhom20.mp4` |
| Thành viên và phân công | `THANH_VIEN.md`, đóng góp Quân 50%, Tiến 50% |
| Công cụ AI và nguồn bên ngoài | `AI_USAGE.md` |
| Nhật ký thực nghiệm | `NHAT_KY_THUC_NGHIEM.md`, `NhatKy_ThucNghiem_Nhom20.xlsx` |
| Đề cương | `proposal/Nhom20_NhanDangHoatDong_CNN_GRU_Proposal.pdf` |

## Cài đặt

Dùng Python 3.12 hoặc 3.14 với môi trường ảo riêng. Tại thư mục gốc của bài nộp, chạy `python -m venv .venv`. Kích hoạt môi trường theo terminal đang dùng.

| Terminal | Lệnh kích hoạt |
| --- | --- |
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Command Prompt | `.venv\Scripts\activate.bat` |
| Linux hoặc macOS | `source .venv/bin/activate` |

Sau khi kích hoạt, chạy `python -m pip install -r requirements.txt`. Mô hình đã lưu chạy được trên CPU.

## Thử một cửa sổ

```bash
python scripts/predict.py demo/samples/uci_4838.csv --run M0_91
python scripts/predict.py demo/samples/uci_4838.csv --run F_38
python -m streamlit run demo/app.py
```

Nhãn gốc là lên cầu thang. M0 trả về `Upstairs`, F trả về `Walking`. [Video 75 giây](demo/Demo_Nhom20.mp4) · [Định dạng CSV](demo/README.md)

## Kiểm tra số liệu báo cáo

Mở terminal thứ hai trong cùng môi trường hoặc bấm Ctrl+C để dừng Streamlit.

```bash
python scripts/download_data.py
python -m pytest -q tests
python scripts/verify_checkpoints.py "data/UCI HAR Dataset" experiments/reproduction/verify
```

Nếu đã [tải ZIP của UCI](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip), thay lệnh đầu bằng `python scripts/download_data.py --zip "duong_dan_den_tep.zip"`. Lệnh chấp nhận cả gói ngoài và tệp `UCI HAR Dataset.zip` bên trong.

Kết quả đối chiếu nằm ở [bảng kiểm chứng gốc](experiments/kiem_chung_doc_lap/kiem_chung_checkpoint.csv) và thư mục vừa tạo `experiments/reproduction/verify/`. Với 45 checkpoint và 2.947 cửa sổ, tệp `tom_tat.json` cần ghi 132.615 dự đoán, 0 nhãn sai khác và sai lệch Macro-F1 lớn nhất bằng 0 trên môi trường nhóm đã dùng.

[README mục 7](README.md#7-hướng-dẫn-chạy-lại) có lệnh huấn luyện từ đầu, kiểm tra lại từng đợt, chạy mô hình cổ điển và vẽ hình.
