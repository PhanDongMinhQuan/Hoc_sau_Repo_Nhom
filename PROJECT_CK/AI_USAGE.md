# Ghi nhận công cụ AI và nguồn bên ngoài, Nhóm 20

## 1. Công cụ AI

| Thành viên | Công cụ | Dùng để |
| --- | --- | --- |
| Võ Minh Tiến | Codex (OpenAI) | Hỗ trợ viết mã, sửa lỗi, viết script chạy hàng loạt các lượt huấn luyện |
| Phan Đồng Minh Quân | ChatGPT (OpenAI) | Tra cứu và góp ý câu chữ khi soạn đề cương |
| Phan Đồng Minh Quân | Claude (Anthropic) | Hỗ trợ viết script kiểm tra và chạy thực nghiệm bổ sung, vẽ hình, định dạng báo cáo, slide, poster |
| Phan Đồng Minh Quân | Codex (OpenAI) | Rà soát mã và tài liệu, huấn luyện A3 và tái lập CPU, đối chiếu dự đoán, phân tích lỗi, chỉnh báo cáo, slide, poster, Excel, ứng dụng và video. Hỗ trợ tổ chức mã nguồn, chạy kiểm thử, đối chiếu nhật ký và chuẩn bị commit, gói nộp |

Bộ kiểm chứng đối chiếu 45 checkpoint học sâu và 132.615 dự đoán. Baseline cổ điển và saliency có mã nguồn và kết quả riêng. Các phân tích sau khi mở test được ghi rõ trong mục 4.11 của báo cáo.

## 2. Dữ liệu, thư viện và tài liệu

| Tên | Dùng làm gì | Nguồn | Giấy phép |
| --- | --- | --- | --- |
| UCI HAR Smartphones | Dữ liệu huấn luyện và đánh giá | https://doi.org/10.24432/C54S4K | CC BY 4.0 |
| PyTorch | Định nghĩa, huấn luyện, suy luận mô hình | https://pytorch.org | BSD-3 |
| scikit-learn | Chia tập theo người, Macro-F1 | https://scikit-learn.org | BSD-3 |
| NumPy, Matplotlib, pandas | Xử lý số liệu, vẽ hình | numpy.org, matplotlib.org, pandas.pydata.org | BSD / PSF |
| Streamlit | Ứng dụng demo | https://streamlit.io | Apache-2.0 |
| Logo Trường Đại học Sài Gòn | Bìa báo cáo, slide, poster | Trang thông tin của trường | Dùng cho mục đích học tập |

## 3. Mã nguồn và trọng số

Nhóm khởi tạo và huấn luyện các mạng từ đầu bằng PyTorch. Các tệp trọng số trong bài nộp là kết quả của từng lượt chạy. Cột `sha256` trong danh mục [đợt chính](experiments/phase2/main_checkpoints.csv), [CPU](experiments/bo_sung_cpu/main_checkpoints.csv) và [A3](experiments/ablation_a3/main_checkpoints.csv) xác định đúng checkpoint dùng để chấm điểm.

Nhóm tham khảo [tài liệu GRU của PyTorch](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html), [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) và [các công trình trong báo cáo](references/README.md). Mã kiến trúc nằm ở [models.py](scripts/models.py). [Bộ kiểm chứng riêng](scripts/verify_checkpoints.py) dựng lại kiến trúc theo đề cương để đối chiếu dự đoán.

Tám tệp tín hiệu minh họa được trích từ UCI HAR theo số dòng và mã người ghi trong [danh mục mẫu](demo/samples/index.json). Các biểu đồ kết quả lấy từ log, bảng dự đoán và dữ liệu đầu vào. Hình giao diện là ảnh chụp ứng dụng.
