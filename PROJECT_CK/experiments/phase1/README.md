# Giai đoạn 1 · UCI HAR

Dữ liệu từ [UCI HAR Using Smartphones](https://doi.org/10.24432/C54S4K), giấy phép CC BY 4.0. SHA-256 của gói ZIP tải từ UCI là `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`. Giải nén cả gói ZIP bên trong để có thư mục `UCI HAR Dataset`.

## Chạy lại

Từ PROJECT_CK, sau khi cài `requirements.txt` và chạy `python scripts/download_data.py`, chạy lệnh dưới đây. Thư mục đầu ra có thể đổi tên để lưu riêng mỗi lượt chạy.

```bash
python scripts/phase1.py "data/UCI HAR Dataset" experiments/reproduction
```

Script đọc chín tín hiệu theo thứ tự trong manifest, đối chiếu số hàng với nhãn và mã người, kiểm tra giá trị hữu hạn, chia theo người và chuẩn hóa từng kênh bằng tập huấn luyện. Các cửa sổ có 128 thời điểm ở tần số 50 Hz. Dữ liệu đưa vào Conv1d theo thứ tự [mẫu, kênh, thời điểm].

## Minh chứng

- `split_manifest.json` ghi mã người, số mẫu trước và sau kiểm tra trùng, thứ tự kênh và tham số chuẩn hóa.
- `class_counts.csv` ghi số cửa sổ của từng hoạt động theo tập. `train_examples.png` hiển thị ba trục gia tốc cơ thể cho một ví dụ mỗi lớp từ tập huấn luyện.
- `smoke_epochs.csv` ghi loss, Macro-F1 xác thực và thời gian từng epoch. `run.json` ghi môi trường, tham số, thời điểm chạy và kết quả kiểm tra checkpoint.
- `M0_smoke.pt` lưu checkpoint CNN-GAP tốt nhất trong lượt thử ba epoch. Lượt thử dùng seed 17 để kiểm tra quy trình. Thực nghiệm đối chứng và đánh giá test thuộc các giai đoạn sau.

Mã xử lý và tài liệu giai đoạn này được soạn với hỗ trợ của Codex.

## Kiểm chứng độc lập trên CPU

Sau khi chạy lượt thử, dùng lệnh sau từ PROJECT_CK. Tệp dữ liệu duy nhất được đọc là phần train chính thức của UCI, bao gồm cả năm người đã dành cho validation.

```bash
python scripts/inspect_baseline.py "data/UCI HAR Dataset" experiments/reproduction
```

Script đối chiếu thứ tự chín kênh, kiểm tra trung bình và độ lệch chuẩn trên train sau chuẩn hóa, rồi nạp checkpoint của lượt vừa chạy trên CPU. Khi dùng lệnh trên, các bảng mới nằm trong `experiments/reproduction/`. Số liệu dưới đây thuộc checkpoint GPU gốc trong thư mục `experiments/phase1/`. Xem validation_errors.csv để tìm đúng dòng của mỗi cửa sổ dự đoán sai trong các tệp UCI gốc. development_subject_counts.csv cho biết số cửa sổ theo người và lớp. Các lượt chạy lại cùng seed phục vụ kiểm chứng khả năng tái lập; chúng không phải các seed độc lập.

Lượt chạy lại trong replay/ cho cùng Macro-F1 ở cả ba epoch. Loss dao động nhẹ giữa hai lượt trên GPU. Suy luận toàn bộ 1.746 cửa sổ validation trên CPU cho Macro-F1 0,97289. Trong 48 lỗi, người 23 chiếm 25 và người 25 chiếm 23. Có 35 cửa sổ đứng bị nhận thành ngồi. Đây là số liệu mô tả năm người xác thực từ một checkpoint; nguyên nhân nhầm lẫn cần thêm bằng chứng.

Notebook notebooks/phase1_eda.ipynb minh họa phân bố lớp và truy ngược một lỗi đứng thành ngồi đến dòng tương ứng trong dữ liệu cảm biến. Chạy với kernel Python đã cài `requirements.txt` của dự án. Các tệp tín hiệu gốc nằm ở `data/UCI HAR Dataset/`. Tệp training_channel_ranges.csv cung cấp các phân vị biên độ của chín kênh trên train.

Mục cross_split_exact_64_step_overlaps trong split_manifest.json so sánh phần cuối 64 thời điểm với phần đầu 64 thời điểm của cửa sổ thuộc tập khác trên toàn bộ chín kênh, theo cả hai hướng. Cả sáu phép so sánh cho 0 cặp khớp chính xác. Việc tách theo mã người vẫn là cơ sở của thiết kế đánh giá.

## Thử một cửa sổ trên CPU

```bash
python scripts/predict_baseline.py experiments/phase1/validation_example_4695.csv experiments/phase1
```

Ví dụ là dòng 4695 của train chính thức UCI HAR, người 23, nhãn gốc đứng. Tệp lưu 128 hàng × 9 kênh theo thứ tự trong manifest, trước chuẩn hóa. Đây là một lỗi đã ghi trong validation_errors.csv. Checkpoint M0 trả về ngồi với điểm softmax 0,6343 và đứng với điểm 0,3276. Các điểm này chưa được hiệu chuẩn. Kịch bản sử dụng tín hiệu đã qua tiền xử lý như bộ UCI HAR. Nguồn dữ liệu ví dụ và giấy phép nêu ở đầu tài liệu.
Biểu đồ training_curves.png được tạo từ smoke_epochs.csv bằng scripts/inspect_baseline.py, gồm loss huấn luyện, loss xác thực và Macro-F1 xác thực qua ba epoch.
