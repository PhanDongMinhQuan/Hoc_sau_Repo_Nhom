# BTL02 · Nhận diện biểu cảm khuôn mặt trên FER2013

Lớp DDU1231 · Khoa Toán Ứng Dụng, Trường Đại học Sài Gòn. Giảng viên hướng dẫn: TS. Đỗ Như Tài.

Bài khảo sát **11 cấu hình, 23 lượt huấn luyện và 366 epoch**. Mô hình J_38 đã khóa cho giao thức FER2013 chính thức dự đoán đúng **1.936/3.589 ảnh PrivateTest**, đạt **53,94% accuracy và 50,33% macro-F1**. Ngoài xác nhận năm seed và huấn luyện lại trên phân vùng tách nhóm, nhóm so trực tiếp với kiến trúc MEDIUM ¼ trên PublicTest.

## Sản phẩm và demo tại lớp

| Thành phần | Mở tệp |
|---|---|
| Báo cáo | [Bản PDF](report/BTL02_Bao_cao.pdf) · [Bản Word](report/BTL02_Bao_cao.docx) |
| Thuyết trình | [PowerPoint có ghi chú](slides/BTL02_Thuyet_trinh.pptx) · [PDF](slides/BTL02_Thuyet_trinh.pdf) |
| Nhật ký | [Excel · Phân công và Nhật ký thực nghiệm](logs/Nhat_ky_thuc_nghiem.xlsx) |
| Demo trực tiếp | [Notebook chạy trong VS Code/Jupyter](demo/BTL02_Demo.ipynb), gồm 14 ảnh thực và ví dụ thử ảnh tùy chọn |
| Bộ lọc tích chập cuối | [Toàn bộ 1.536 lát 3×3 của J_38](extended/figures/filters_full_tensor.png), 48 hàng kênh ra và 32 cột kênh vào |
| Kết quả có thể đối chiếu | [Mã nguồn](src/) · [Điểm chính thức](extended/results/test.json) · [Năm seed](confirmation/results/decision.json) · [Holdout nội bộ](confirmation/grouped/results/scores.json) |

Mở thư mục `BTL02` bằng VS Code. Trong notebook, chọn Python có PyTorch và ipykernel, sau đó chọn **Run All**. Notebook chạy cục bộ trên CPU, nạp checkpoint từ ZIP và có sẵn đầu ra của lần chạy kiểm chứng. Ô thứ nhất tìm thư mục gốc, ô cuối nhận đường dẫn ảnh khuôn mặt đã cắt. Nếu trình bày bằng terminal:

~~~sh
python src/predict.py examples/private_0012.png
python src/verify_confirmation.py
~~~

Lệnh đầu in xác suất bảy nhãn. Lệnh sau kiểm tra log từng epoch, quy tắc chọn cấu hình, các dự đoán, confusion matrix và mã nhóm ảnh. Chạy thêm `--cache work/fer.npz` để đối chiếu từ dữ liệu gốc và nạp lại checkpoint.

## Đối chứng với mã mẫu

M_38 chuyển hàm MEDIUM_CNN của giảng viên sang PyTorch và thu nhỏ các kênh tích chập còn ¼. Giữ tám Conv theo bố cục 2–3–3, ba MaxPool và lớp ẩn 1.024 nút. M và C cùng dùng 28.709 ảnh Training, batch 256, AdamW, seed 38, lịch cosine 12 epoch và 3.589 ảnh PublicTest. M đạt **53,86% accuracy, 46,01% macro-F1** ở epoch 11. C đạt **53,41%, 47,79%** ở epoch 9. Thời gian trung vị mỗi epoch của M và C lần lượt là **55.61 s** và **3.63 s**. Xem [bảng so sánh](medium/results/comparison.json), [dự đoán từng ảnh](medium/results/public_predictions.csv) và mục 3.12 của báo cáo.

## Ba kết quả cần đọc cùng điều kiện đo

- Ở seed 38 khi tắt lật, thêm khối CNN thứ ba đưa macro-F1 PublicTest từ 41,16% lên 47,79%.
- So với CNN C, F dùng loss theo tần suất lớp và đưa recall của Disgust trên PublicTest từ 17,86% lên 41,07% ở seed 38.
- PublicTest được dùng chọn checkpoint chính thức. Kiểm tra năm seed báo cáo macro-F1 trung bình F **50,19%**, J **50,05%**. Hai seed 38/53 đã tham gia sàng lọc. Ba seed 71/89/107 được khóa trước khi chạy bổ sung. Theo quy tắc trung bình, **F** được chọn để thử lại trên phân vùng tách nhóm.

Ở giao thức chính thức, loại 314 ảnh test trùng pixel với hai tập trước cho accuracy 51,66% trên 3.275 ảnh còn lại. Thí nghiệm nội bộ dùng một quy trình riêng: khử cả bản sao lật ngang, phân tầng, huấn luyện từ đầu, khóa hai checkpoint bằng validation nội bộ và chấm đúng 2.692 ảnh holdout. Macro-F1 nội bộ của C là **42,23%**, của F là **44,71%**. Hai giao thức dùng các phân vùng, trọng số và mẫu số khác nhau.

## Số liệu dùng trong bài thuyết trình

| Nội dung | Tệp trong thư mục BTL02 |
|---|---|
| Phân bố lớp và ảnh trùng | [Thống kê FER2013](extended/results/data_profile.json) |
| Các cấu hình CNN và quá trình chọn mô hình | [Các lượt cơ sở](results/runs.json), [các lượt mở rộng](extended/results/runs.json), [kết quả chọn J](extended/results/selection.json), [nhật ký J_38](extended/logs/J_38.csv) |
| Đối chứng với mô hình mẫu | [Kết quả MEDIUM ¼ và CNN ba khối](medium/results/comparison.json) |
| Kết quả theo lớp, ma trận nhầm lẫn và ảnh minh họa | [Chỉ số PrivateTest](extended/results/test.json), [dự đoán từng ảnh](extended/results/test_predictions.csv), [phân tích theo lớp](extended/results/diagnostics.json) |
| Bộ lọc tích chập và demo | [Notebook](demo/BTL02_Demo.ipynb), [toàn bộ các lát lọc](extended/figures/filters_full_tensor.png) |
| Kết quả các thí nghiệm bổ sung | [So sánh năm seed](confirmation/results/decision.json), [phân vùng tách nhóm](confirmation/grouped/results/split_summary.json), [kết quả hai mô hình huấn luyện lại](confirmation/grouped/results/scores.json) |

Trong phần bộ lọc của notebook, đặt `input_channel` từ 0 đến 31 để xem 48 lát trọng số ứng với một kênh đầu vào. Để kiểm chứng kết quả từ nhật ký và các dự đoán đã lưu, chạy `python src/verify_confirmation.py` tại thư mục BTL02.

## Phân công nhiệm vụ

| Thành viên | MSSV | Tỷ lệ đóng góp | Phần việc được giao |
|---|---|---:|---|
| Phan Đồng Minh Quân (nhóm trưởng) | 3123580038 | 60% | Thiết kế, huấn luyện, đối chứng và đánh giá mô hình. Phụ trách báo cáo và thuyết trình. |
| Võ Minh Tiến | 3123580053 | 40% | Khảo sát và tiền xử lý dữ liệu, kiểm định độ ổn định, trực quan hóa bộ lọc và bản đồ kích hoạt. Xây dựng notebook demo. |

## Dữ liệu, môi trường và tái lập

Các lần chạy dùng Windows, Python 3.14.6, PyTorch 2.14.0 CPU, 6 luồng. Cài các gói trong [requirements.txt](requirements.txt) vào môi trường Python; nếu cần chạy notebook, cài thêm ipykernel và mở bằng VS Code có Jupyter hoặc JupyterLab. Bản ZIP không yêu cầu kết nối mạng để demo khi môi trường đã có các gói này.

Tải [FER2013 CSV có cột Usage](https://www.kaggle.com/datasets/deadskull7/fer2013) và đặt thành `fer2013.zip`. SHA-256 của bản đã dùng là `0053fdef247c8db3c1967c7a81898485eaa1d75489f43493fb4d8fa727f14698`. Chạy lệnh từ thư mục bài:

~~~sh
python -m pip install -r requirements.txt
python src/data.py fer2013.zip work/fer.npz
python src/verify_confirmation.py --cache work/fer.npz
~~~

Để huấn luyện lại toàn bộ, dùng thư mục mới `rerun`:

~~~sh
python src/train.py work/fer.npz --out rerun --epochs 12 --threads 6
python src/extended.py work/fer.npz rerun rerun/extended
python src/profile_data.py work/fer.npz rerun/extended/results/data_profile.json
python src/study_metrics.py work/fer.npz rerun work/layers.npz
python src/figures.py rerun work/fer.npz
python src/study_plots.py work/fer.npz rerun --scratch work/layers.npz
python src/confirmation.py work/fer.npz rerun rerun/confirmation
python src/confirmation_summary.py rerun/confirmation
python src/medium.py work/fer.npz rerun
python src/verify_confirmation.py --root rerun --cache work/fer.npz
~~~

| Phạm vi | Sản phẩm |
|---|---|
| Cơ sở A–D | `logs/`, `checkpoints/`, `results/` |
| E–J và mô hình chính thức | `extended/logs/`, `extended/checkpoints/`, `extended/results/`, `extended/figures/` |
| Ba cặp seed mới trên Usage chính thức | `confirmation/logs/`, `confirmation/checkpoints/`, `confirmation/results/` |
| Huấn luyện lại trên phân vùng mới | `confirmation/grouped/`; bảng folds.csv lưu Training index, nhãn, mã nhóm và phân vùng của từng mẫu |
| Hình xác nhận và notebook | `confirmation/figures/`, `demo/` |

Các lượt `GR_…` trong Excel chỉ hai mạng huấn luyện trên 21.528 mẫu nội bộ. Chỉ số validation của những lượt này thuộc 2.692 ảnh nội bộ. Các lượt còn lại dùng 28.709 Training và 3.589 PublicTest. Thời gian tính bằng đồng hồ thực; ở J_38, epoch 29 có thời gian bất thường và số đo gốc vẫn được lưu.

Nguồn học phần: Đỗ Như Tài, *Homework – CNN for FER*, demo code và demo report. Nguồn dữ liệu: [Goodfellow và cộng sự, 2013](https://arxiv.org/abs/1307.0414).
