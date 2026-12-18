# Nhận dạng hoạt động người từ cảm biến điện thoại bằng CNN-GRU

**Đánh giá trên người dùng mới và vai trò của từng nhóm tín hiệu**

Đồ án cuối kỳ môn Học sâu, Lớp DDU1231, **Nhóm 20**, Trường Đại học Sài Gòn

Giảng viên hướng dẫn: TS. Đỗ Như Tài

| Thành viên | MSSV | Vai trò |
| --- | --- | --- |
| Phan Đồng Minh Quân | 3123580038 | Nhóm trưởng |
| Võ Minh Tiến | 3123580053 | Thành viên |

**Bản cuối kỳ 18/12/2026** · [Báo cáo](bao_cao/Bao_cao_Nhom20.pdf) · [Slide](trinh_bay/Slide_Nhom20.pdf) · [Poster A1](trinh_bay/Poster_Nhom20.pdf) · [Video demo](demo/Demo_Nhom20.mp4) · [Nhật ký 84 lượt](NhatKy_ThucNghiem_Nhom20.xlsx)

[Danh mục tệp nộp](DOC_TRUOC_KHI_CHAY.md) · [Chạy lại thực nghiệm](#7-hướng-dẫn-chạy-lại) · [Phân công](THANH_VIEN.md) · [Công cụ AI](AI_USAGE.md)

### Chạy thử với mẫu có sẵn

Mở terminal tại thư mục chứa README này. Ví dụ dưới đây dùng chính cửa sổ dòng 4838 trong demo. M0 nhận đúng **lên cầu thang**, còn F dự đoán **đi bộ**. Mẫu và trọng số đã có sẵn.

```bash
python -m pip install -r requirements.txt
python scripts/predict.py demo/samples/uci_4838.csv --run M0_91
python scripts/predict.py demo/samples/uci_4838.csv --run F_38
python -m streamlit run demo/app.py
```

## 1. Bài toán và câu hỏi nghiên cứu

Từ một cửa sổ tín hiệu dài 2,56 giây (128 thời điểm × 9 kênh gia tốc và con quay của điện thoại đặt ở hông), mô hình dự đoán một trong sáu hoạt động: đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm. Toàn bộ đánh giá được thực hiện trên **những người chưa xuất hiện khi huấn luyện**.

| RQ | Câu hỏi | Đối chứng | Tiêu chí đã đăng ký trong đề cương |
| --- | --- | --- | --- |
| RQ1 | CNN-GRU có cải thiện Macro-F1 so với CNN-GAP và một CNN gần cùng số tham số không? | F − M0, F − M1 | Δ trung bình ≥ 0,01 và dương ở cả 3 seed |
| RQ2a | Ba kênh con quay đóng góp bao nhiêu? | F − A1 | như trên |
| RQ2b | Ba kênh gia tốc toàn phần đóng góp bao nhiêu? | F − A2 | như trên |

## 2. Dữ liệu

- **Nguồn** · [UCI HAR Using Smartphones](https://doi.org/10.24432/C54S4K) · [Tải ZIP từ UCI](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip), giấy phép CC BY 4.0. Gồm 10.299 cửa sổ của 30 người, 50 Hz, các cửa sổ chồng lấp 50%.
- **Đầu vào:** 9 kênh trong thư mục `Inertial Signals` theo thứ tự `body_acc xyz, total_acc xyz, body_gyro xyz`. Ba mô hình cổ điển bổ sung dùng riêng bảng 561 đặc trưng thủ công.
- **Chia theo người:** giữ nguyên 9 người test chính thức. 21 người còn lại chia 16 train và 5 validation bằng `GroupShuffleSplit(test_size=5, random_state=38)`. Kết quả chia lưu ở [`split_manifest.json`](experiments/phase1/split_manifest.json).

| Tập | Số người | Số cửa sổ | Dùng để |
| --- | ---: | ---: | --- |
| Train | 16 | 5.606 | Học trọng số, tính mean/std chuẩn hóa |
| Validation | 5 | 1.746 | Chọn cấu hình và epoch |
| Test | 9 | 2.947 | Chỉ đánh giá sau khi đã khóa checkpoint |

Mỗi người chỉ xuất hiện ở một tập. Sáu phép so sánh đầu và cuối cửa sổ giữa các tập đều có 0 đoạn khớp chính xác trên 64 thời điểm. Nhóm tính trung bình và độ lệch chuẩn từng kênh từ 5.606 cửa sổ huấn luyện.

Sau khi tải, thư mục `data/UCI HAR Dataset/` gồm `train/` và `test/`. Trong mỗi phần, `subject_*.txt` chứa mã người, `y_*.txt` chứa nhãn 1–6 và `Inertial Signals/` chứa chín tệp tín hiệu. Dòng thứ i của các tệp cùng phần thuộc về cùng một cửa sổ. Mô hình nhận tensor float32 dạng `[batch, 9, 128]` và nhãn 0–5. Bảng `X_*.txt` gồm 561 đặc trưng dành cho các mô hình cổ điển.

## 3. Mô hình (PyTorch, huấn luyện từ đầu)

```
UCI HAR, Inertial Signals: 10.299 cửa sổ × 9 kênh × 128 thời điểm, 30 người
   │
   ▼  Chia theo người (GroupShuffleSplit, seed 38)
   │  Train 16 người, Validation 5 người, Test 9 người (khóa đến khi chốt checkpoint)
   ▼  Chuẩn hóa từng kênh, mean/std chỉ tính trên train
   │  A1/A2: đặt 0 cho 3 kênh bị che, sau chuẩn hóa
   ▼
CNN 1D chung: B×9×128 → B×64×64
   │  Conv1d(9,32,5) – BN – ReLU – Conv1d(32,64,5) – BN – ReLU – MaxPool(2) – Dropout
   │
   ├─ M0       trung bình theo thời gian (GAP)
   ├─ M1       Conv1d 1×1 (64→192→64) rồi GAP
   └─ F/A1/A2  GRU 64 đơn vị, lấy trạng thái cuối
   │
   ▼  Linear(64→6) → 6 logits
   │
   ▼  12 pilot (seed 17) → khóa lr, dropout → 15 lượt chính (5 cấu hình × seed 38/53/91)
   ▼  Chọn epoch theo Macro-F1 validation → khóa checkpoint bằng SHA-256
   ▼  Mở test một lần: Macro-F1, F1 theo lớp và theo người, độ trễ CPU
   ▼  Bootstrap ghép cặp theo người (2.000 lần) → kết luận RQ theo tiêu chí đã đăng ký
```

| Mã | Khối tổng hợp sau CNN | Số tham số | Vai trò |
| --- | --- | ---: | --- |
| M0 | Trung bình theo thời gian (GAP) | 12.358 | Baseline |
| M1 | Conv1d(64→192→64, k=1) rồi GAP | 37.190 | Đối chứng cùng quy mô với F, không hồi tiếp |
| F | GRU 1 tầng, 64 đơn vị, lấy trạng thái cuối | 37.318 | Mô hình đầy đủ |
| A1 | F, che 3 kênh con quay (đặt 0 sau chuẩn hóa) | 37.318 | Ablation RQ2a |
| A2 | F, che 3 kênh gia tốc toàn phần | 37.318 | Ablation RQ2b |

**Huấn luyện chung:** CrossEntropy, AdamW (weight decay 1e-4), batch 128, gradient clipping 1, ReduceLROnPlateau theo Macro-F1 validation (factor 0,5, patience 3), early stopping 8 epoch, tối đa 60 epoch. 12 lượt pilot (seed 17) chọn chung **lr = 0,001, dropout = 0,3**. Sau đó 15 lượt chính = 5 cấu hình × 3 seed (38, 53, 91).

## 4. Kết quả trên 9 người test

Macro-F1 trung bình ± độ lệch chuẩn qua 3 seed. Độ trễ đo trên CPU một luồng, batch 1.

| Mô hình | Macro-F1 | Accuracy | Độ trễ trung vị (ms) |
| --- | ---: | ---: | ---: |
| M0 CNN-GAP | 0,9051 ± 0,0052 | 0,9042 | 0,42 |
| M1 CNN-MLP-GAP | 0,9111 ± 0,0040 | 0,9109 | 0,54 |
| **F CNN-GRU** | **0,9194 ± 0,0182** | 0,9191 | 2,14 |
| A1 bỏ con quay | 0,8989 ± 0,0284 | 0,8996 | 1,96 |
| A2 bỏ gia tốc toàn phần | 0,8395 ± 0,0366 | 0,8384 | 1,97 |

| Chênh lệch | Δ trung bình | Khoảng bootstrap 95% (theo người) | Seed dương | Đạt tiêu chí |
| --- | ---: | ---: | :---: | :---: |
| F − M0 | +0,0143 | [0,0051; 0,0261] | 2/3 | Chưa |
| F − M1 | +0,0083 | [−0,0028; 0,0207] | 2/3 | Chưa |
| F − A1 | +0,0205 | [0,0003; 0,0468] | 3/3 | Đạt |
| F − A2 | +0,0799 | [0,0425; 0,1169] | 3/3 | Đạt |

**Kết luận theo tiêu chí đã đăng ký**

- **RQ1 chưa được ủng hộ.** CNN-GRU có điểm trung bình cao nhất nhưng thua cả hai đối chứng ở seed 53, và chậm hơn CNN-GAP khoảng 5 lần.
- **RQ2b được ủng hộ rõ.** Bỏ gia tốc toàn phần làm Macro-F1 giảm ở cả ba seed của mỗi đợt GPU, chủ yếu ở hai tư thế ngồi và đứng.
- **RQ2a còn bất định.** Khi huấn luyện lại từ đầu trên GPU, F − A1 chỉ còn +0,0049 và khoảng bootstrap chứa 0 ([chi tiết](experiments/kiem_tra_lap_lai/README.md)).

Chi tiết theo lớp, theo người, ma trận nhầm lẫn và độ trễ: [experiments/phase3](experiments/phase3/README.md).

### Thực nghiệm bổ sung sau khi mở tập kiểm tra

| Phần | Kết quả |
| --- | --- |
| 25 lượt tất định trên CPU, 5 seed, trần 100 epoch | F 0,9112, M1 0,9117, M0 0,9042. F − M1 bằng −0,0006. F − A1 đạt +0,0203 [0,0084 đến 0,0360]. F − A2 đạt +0,0637 [0,0278 đến 0,1008]. Cả hai ablation có một seed âm. Chạy lại 25 lượt đều khớp trọng số |
| Baseline cổ điển trên 561 đặc trưng | SVM tuyến tính 0,9566, SVM RBF 0,9492, LogReg 0,9434, đều cao hơn F |
| Saliency của F | Gia tốc toàn phần chiếm 87%, 87%, 97% tổng saliency khi ngồi, đứng, nằm. Riêng nhóm kênh này, 0,5 giây cuối chiếm 54% khi ngồi và 53% khi đứng |

A3 che ba kênh gia tốc cơ thể sau chuẩn hóa. Với 5 seed CPU, A3 đạt 0,8976 ± 0,0209. F − A3 đạt **+0,0136** và dương ở cả 5 seed, khoảng bootstrap 95% từ +0,0020 đến +0,0262. Đây là phân tích khám phá sau khi mở test. [Bảng A3](experiments/ablation_a3/test/paired_bootstrap.csv) · [F1 theo lớp](experiments/phan_tich_bo_sung/f1_theo_hoat_dong_cpu.csv)

Gộp ba seed chính của F, người 9 và 10 chiếm 448/715 lỗi trên 582/2.947 cửa sổ. Riêng người 10 có 65 lượt nhầm lên thành xuống cầu thang. [Lỗi theo người](experiments/phan_tich_bo_sung/loi_theo_nguoi.csv)

## 5. Khác biệt so với đề cương

Câu hỏi nghiên cứu, cách chia tập, kiến trúc, số tham số, siêu tham số, số seed và tiêu chí kết luận giữ đúng [đề cương](proposal/). Các điểm khác:

| Hạng mục | Đề cương | Thực tế | Lý do và ảnh hưởng |
| --- | --- | --- | --- |
| Phần cứng huấn luyện | Colab miễn phí hoặc CPU | GPU RTX 3050 6 GB trên laptop của nhóm; độ trễ vẫn đo trên CPU một luồng như đã đăng ký | Có sẵn GPU nên chạy nhanh hơn. Hệ quả là kết quả huấn luyện không tất định, xem dòng dưới. |
| Tái lập | Lưu seed, trạng thái RNG, log mỗi epoch | Trong lúc chạy, `resume.pt` lưu cả optimizer, scheduler và trạng thái RNG. Khi kết thúc, nhóm giữ `best.pt`, cấu hình và log từng epoch. PyTorch trên GPU chạy ở chế độ mặc định. Huấn luyện lại cho F: 0,9194 → 0,9092 | Số trong bảng kết quả lấy từ 15 checkpoint đã khóa và kiểm chứng được. Đợt bổ sung 25 lượt tất định trên CPU cho trọng số tái lập được từng giá trị, xem mục 4. |
| Đợt huấn luyện lại (27 lượt) | Không có | Thêm sau khi đã mở test, lưu riêng ở `experiments/kiem_tra_lap_lai/` | Chỉ dùng để đo độ dao động giữa các lần huấn luyện; không dùng để chọn mô hình hay thay kết quả chính. |
| Trần 60 epoch | Dùng cho đợt chính | Bổ sung trần 100 epoch trên CPU | Hai seed A2 đạt đỉnh xác thực ở epoch 88 và 78. Thay đổi môi trường và seed cũng có thể ảnh hưởng đến điểm test. |
| Demo | M0 seed 91 đã chốt theo xác thực | Thêm F seed 38 để đối chiếu | So sánh trên cùng cửa sổ, gồm tám mẫu xác thực và CSV tự tải lên. |
| Phân công | Theo đề cương | Cập nhật theo sản phẩm | [Bảng thành viên](THANH_VIEN.md) và [ghi nhận AI](AI_USAGE.md). |

## 6. Cấu trúc thư mục

| Thư mục | Nội dung |
| --- | --- |
| [proposal](proposal/) | Đề cương, câu hỏi nghiên cứu và quy tắc so sánh |
| [scripts](scripts/) | Tiền xử lý, mô hình, huấn luyện, chấm điểm và suy luận |
| [notebooks](notebooks/) | Phân bố sáu hoạt động và tín hiệu gốc tại dòng 4695 |
| [experiments](experiments/) | Thống kê chia tập, cấu hình, log, trọng số, dự đoán và kết quả từng đợt |
| [tests](tests/) | Kiểm thử dữ liệu, kiến trúc, ablation, khôi phục và suy luận |
| [demo](demo/) | Ứng dụng Streamlit, tám CSV mẫu và video 75 giây |
| [bao_cao](bao_cao/) | Báo cáo PDF, Word và 18 hình minh họa |
| [trinh_bay](trinh_bay/) | Slide 23 trang và poster A1, mỗi loại có PDF và PowerPoint |
| [references](references/) | 12 nguồn theo số thứ tự trong báo cáo và BibTeX |

### Từ dữ liệu đến dự đoán

| Bước | Mã xử lý | Kết quả để đối chiếu |
| --- | --- | --- |
| Đọc tín hiệu và chia theo người | [download_data.py](scripts/download_data.py), [har_data.py](scripts/har_data.py) | [Manifest](experiments/phase1/split_manifest.json), [số mẫu theo lớp](experiments/phase1/class_counts.csv) |
| Chạy thử CNN-GAP | [phase1.py](scripts/phase1.py), [inspect_baseline.py](scripts/inspect_baseline.py) | [Lỗi xác thực](experiments/phase1/validation_errors.csv), [notebook](notebooks/phase1_eda.ipynb) |
| Tạo mô hình và huấn luyện | [models.py](scripts/models.py), [phase2.py](scripts/phase2.py) | [12 lượt dò](experiments/phase2/pilot_runs.csv), [15 lượt chính](experiments/phase2/main_runs.csv) |
| Khóa và nạp trọng số | [checkpoints.py](scripts/checkpoints.py), [check_phase2.py](scripts/check_phase2.py) | [Danh mục SHA-256](experiments/phase2/main_checkpoints.csv), [đường học](experiments/phase2/main_curves.png) |
| Kiểm tra RQ1 và RQ2 | [evaluate_test.py](scripts/evaluate_test.py) | [Điểm trung bình](experiments/phase3/test_summary.csv), [chênh lệch ghép cặp](experiments/phase3/paired_bootstrap.csv), [đợt lặp GPU](experiments/kiem_tra_lap_lai/README.md) |
| Thử thêm hai seed và A3 | [phase4_bo_sung.py](scripts/phase4_bo_sung.py), [ablation_a3.py](scripts/ablation_a3.py) | [25 lượt CPU](experiments/bo_sung_cpu/main_runs.csv), [5 lượt A3](experiments/ablation_a3/main_runs.csv) |
| Phân tích bổ sung | [baseline_co_dien.py](scripts/baseline_co_dien.py), [saliency.py](scripts/saliency.py), [phan_tich_bo_sung.py](scripts/phan_tich_bo_sung.py) | [Mô hình cổ điển](experiments/baseline_co_dien/ket_qua_test.csv), [tỷ lệ theo kênh](experiments/saliency/ty_le_theo_kenh.csv), [lỗi theo người](experiments/phan_tich_bo_sung/loi_theo_nguoi.csv) |
| Suy luận | [predict.py](scripts/predict.py), [predict_baseline.py](scripts/predict_baseline.py), [app.py](demo/app.py) | [Tám mẫu xác thực](demo/samples/), [hướng dẫn](demo/README.md) |
| Kiểm chứng | [verify_checkpoints.py](scripts/verify_checkpoints.py), [compare_cpu.py](scripts/compare_cpu.py) | [Đối chiếu từng checkpoint](experiments/kiem_chung_doc_lap/kiem_chung_checkpoint.csv) |

Ví dụ, [F_38](experiments/phase2/main/F_38/) chứa `config.json`, `epochs.csv`, `result.json` và `best.pt`. Điểm xác thực cao nhất ở epoch 11. Để tìm dự đoán của mô hình này cho dòng test 305, xem cột `F_38` trong [test_predictions.csv](experiments/phase3/test_predictions.csv).

## 7. Hướng dẫn chạy lại

Mở terminal tại thư mục chứa `requirements.txt`. Nếu ứng dụng đang chạy, mở thêm terminal trong cùng môi trường. [Hướng dẫn cài đặt và tải dữ liệu](DOC_TRUOC_KHI_CHAY.md)

### Kiểm tra bằng trọng số có sẵn

```bash
python scripts/download_data.py
python -m pytest -q tests
python scripts/verify_checkpoints.py "data/UCI HAR Dataset" experiments/reproduction/verify
python scripts/evaluate_test.py "data/UCI HAR Dataset" experiments/reproduction/test_da_luu
```

Lệnh cuối chấm 15 checkpoint chính và đo lại thời gian suy luận. Độ trễ phụ thuộc CPU và tải máy. Notebook `notebooks/phase1_eda.ipynb` đọc log đi kèm, dùng kernel của môi trường đã cài thư viện.

### Huấn luyện từ đầu

Dùng thư mục đầu ra mới cho mỗi đợt. Nếu huấn luyện bị gián đoạn, chạy lại lệnh giai đoạn 2 với cùng thư mục, cùng môi trường. Bước CPU và A3 có tùy chọn `--resume`.

```bash
python scripts/phase1.py "data/UCI HAR Dataset" experiments/reproduction
python scripts/inspect_baseline.py "data/UCI HAR Dataset" experiments/reproduction
python scripts/phase2.py "data/UCI HAR Dataset" experiments/reproduction/phase2 --manifest experiments/reproduction/split_manifest.json
python scripts/check_phase2.py "data/UCI HAR Dataset" experiments/reproduction/phase2 --manifest experiments/reproduction/split_manifest.json
python scripts/evaluate_test.py "data/UCI HAR Dataset" experiments/reproduction/test --phase2 experiments/reproduction/phase2 --manifest experiments/reproduction/split_manifest.json
```

### Tái lập thí nghiệm bổ sung

```bash
python scripts/phase4_bo_sung.py "data/UCI HAR Dataset" experiments/reproduction/bo_sung_cpu
python scripts/compare_cpu.py experiments/reproduction/bo_sung_cpu experiments/reproduction/verify
python scripts/ablation_a3.py "data/UCI HAR Dataset" experiments/reproduction/ablation_a3
python scripts/compare_cpu.py experiments/reproduction/ablation_a3 experiments/reproduction/verify --reference experiments/ablation_a3
python scripts/baseline_co_dien.py "data/UCI HAR Dataset" experiments/reproduction/baseline_co_dien
python scripts/saliency.py "data/UCI HAR Dataset" experiments/reproduction/saliency experiments/reproduction/hinh
python scripts/phan_tich_bo_sung.py experiments/reproduction/phan_tich experiments/reproduction/hinh
python scripts/demo_samples.py "data/UCI HAR Dataset" experiments/reproduction/samples
python scripts/make_figures.py . experiments/reproduction/hinh bao_cao/hinh/f15_demo.png
```

Đợt GPU dùng Python 3.12 và PyTorch 2.8.0 + CUDA 12.8. Khi huấn luyện lại, điểm F thay đổi từ 0,9194 xuống 0,9092. Đợt CPU dùng Python 3.14.6, PyTorch 2.14.0+cpu, NumPy 2.4.6, scikit-learn 1.9.0, bốn luồng và thuật toán tất định. Lệnh `compare_cpu.py` đối chiếu chính xác mã băm trên cùng môi trường. [Môi trường GPU](experiments/phase2/environment.json) · [Cấu hình CPU](experiments/bo_sung_cpu/protocol.json)

A3 mặc định dùng các dự đoán F đã lưu trong `experiments/bo_sung_cpu`. Để so sánh với một đợt CPU mới, thêm `--reference experiments/reproduction/bo_sung_cpu` khi chạy `ablation_a3.py`. Phân tích lỗi, saliency và hình trong các lệnh trên sử dụng dữ liệu đợt gốc. Hình 15 là ảnh chụp ứng dụng, các hình 16–18 do `saliency.py` và `phan_tich_bo_sung.py` tạo.

## 8. Kiểm chứng độc lập

Mô hình cài đặt riêng trong `verify_checkpoints.py` đã nạp 15 checkpoint chính, 25 CPU và 5 A3. Cả 45 mã SHA-256 và 132.615 dự đoán đều khớp. Sai lệch lớn nhất của scaler và Macro-F1 bằng 0. Tùy chọn `--scope main`, `--scope cpu` hoặc `--scope a3` giới hạn đợt kiểm tra. [Kết quả kiểm chứng](experiments/kiem_chung_doc_lap/tom_tat.json)

Khi huấn luyện lại từ đầu trên cùng máy, cả 30 lượt CPU khớp mã băm, epoch được chọn, 88.410 dự đoán và kết quả bootstrap. [25 lượt CPU](experiments/kiem_chung_doc_lap/doi_chieu_cpu.csv) · [5 lượt A3](experiments/kiem_chung_doc_lap/doi_chieu_a3.csv)

## 9. Trình bày và minh chứng

[Báo cáo PDF](bao_cao/Bao_cao_Nhom20.pdf) · [PowerPoint 23 trang có hiệu ứng](trinh_bay/Slide_Nhom20.pptx) · [Poster A1 nền trắng](trinh_bay/Poster_Nhom20.pdf) · [Video demo](demo/Demo_Nhom20.mp4)

Các tệp Word và PowerPoint đi kèm là bản đã dàn trang. Những script dựng tài liệu chỉ cần khi muốn thử tạo bản nháp. Riêng `tao_poster.py` mặc định ghi vào tên poster chính, nên khi dựng thử hãy truyền đường dẫn khác, ví dụ `python trinh_bay/tao_poster.py poster_thu.pptx`. Các lệnh ở mục 7 chỉ ghi vào thư mục tái lập và thư mục dữ liệu.

## 10. Tài liệu tham khảo

[Danh sách 12 tài liệu và mục đích sử dụng](references/README.md) · [BibTeX](references/references.bib) · [Công cụ AI và nguồn bên ngoài](AI_USAGE.md) · [Phân công thực tế](THANH_VIEN.md)
