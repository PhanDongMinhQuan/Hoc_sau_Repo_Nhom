# Bảng thành viên và công việc, Nhóm 20

Cập nhật: 18/12/2026.

| Họ tên | MSSV | Vai trò | Đóng góp |
| --- | --- | --- | ---: |
| Phan Đồng Minh Quân | 3123580038 | Nhóm trưởng | 50% |
| Võ Minh Tiến | 3123580053 | Thành viên | 50% |
| **Tổng** | | | **100%** |

## Công việc đã thực hiện đến 18/12/2026

| Hạng mục | Người thực hiện | Minh chứng |
| --- | --- | --- |
| Đề cương: bài toán, RQ, thiết kế đối chứng, kế hoạch | Quân | `proposal/`, commit 052be08 (21/11/2026) |
| Giai đoạn 1: đọc dữ liệu, kiểm tra, chia theo người, chuẩn hóa, EDA, chạy thử CNN-GAP | Tiến | `scripts/har_data.py`, `scripts/phase1.py`, `experiments/phase1/`, `notebooks/` |
| Giai đoạn 2: cài đặt M0/M1/F/A1/A2, 12 lượt pilot, 15 lượt chính, khóa checkpoint | Tiến | `scripts/phase2.py`, `scripts/models.py`, `experiments/phase2/` |
| Giai đoạn 3: đánh giá test, bootstrap, độ trễ, phân tích lỗi, đợt huấn luyện lại | Tiến | `scripts/evaluate_test.py`, `experiments/phase3/`, `experiments/kiem_tra_lap_lai/` |
| Demo Streamlit ban đầu, bản thảo đầu tiên của báo cáo, slide, poster | Tiến | `demo/`, `bao_cao/`, `trinh_bay/` |
| Kiểm chứng độc lập 45 checkpoint bằng mô hình viết lại theo đề cương | Quân | `scripts/verify_checkpoints.py`, `experiments/kiem_chung_doc_lap/` |
| Kiểm thử mô hình, ablation, dữ liệu, suy luận và khôi phục huấn luyện | Quân | [Bộ kiểm thử](tests/) |
| Rà soát gói nộp: sửa số nhóm, đường dẫn, script tải dữ liệu, requirements, README | Quân | `README.md`, `scripts/download_data.py`, `requirements.txt` |
| Nhật ký Excel: kế hoạch, tiến độ, lượt chạy, kết quả | Quân | `NhatKy_ThucNghiem_Nhom20.xlsx` |
| Ghi nhận AI và nguồn bên ngoài | Quân | `AI_USAGE.md` |
| Báo cáo, slide, poster A1, tổng hợp 18 hình từ dữ liệu | Quân | `bao_cao/`, `trinh_bay/`, `scripts/make_figures.py` |
| Huấn luyện CPU 25 lượt và 5 lượt A3, tái lập, phân tích theo lớp, người và trần epoch | Quân | `experiments/bo_sung_cpu/`, `experiments/ablation_a3/`, `experiments/phan_tich_bo_sung/` |
| So sánh ba mô hình cổ điển và phân tích saliency | Quân | `experiments/baseline_co_dien/`, `experiments/saliency/` |
| Nâng cấp demo so sánh hai mô hình, tám cửa sổ xác thực và video | Quân | `demo/app.py`, `demo/samples/`, `demo/Demo_Nhom20.mp4` |

## Đối chiếu với lịch sử nhóm

Tiến bàn giao mã ban đầu và các kết quả ngày 04–05/12 cho Quân tích hợp vào kho chung. Các mốc sau ghi nhận từng phần trong lịch sử GitHub.

| Phần bàn giao | Mốc tích hợp |
| --- | --- |
| Dữ liệu, notebook và CNN-GAP thử nghiệm | [c71a10d](https://github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom/commit/c71a10d59f5a825aa2ee4e06d9de7a0b1e7408c0) |
| Mô hình, dò cấu hình và 15 lượt chính | [55266bb](https://github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom/commit/55266bb432bda4a4cb7ac2194fb641e8007437d3) |
| Đánh giá trên chín người kiểm tra | [0c4ac0d](https://github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom/commit/0c4ac0dfa94436efcffb83af3b81360c0b403882) |
| Đợt huấn luyện lại trên GPU | [da7a569](https://github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom/commit/da7a56908e59792801f9dc7f93c3b1c202b21f06) |
| Bản ứng dụng đầu tiên | [a9ee0d5](https://github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom/commit/a9ee0d5dba06f9b16f6ae4568a1cd29f0fe66637) |

Quân tích hợp bản cuối, tách mã kiến trúc và suy luận, sửa đường dẫn notebook, kiểm tra dữ liệu đầu vào và chạy lại các bước đối chiếu. [Nhật ký thực nghiệm](NHAT_KY_THUC_NGHIEM.md) · [Công cụ hỗ trợ](AI_USAGE.md)
