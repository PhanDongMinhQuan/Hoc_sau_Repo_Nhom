# Nhận dạng hoạt động từ cảm biến điện thoại bằng CNN-GRU

**Đánh giá trên người dùng mới và vai trò của từng nhóm tín hiệu**

Đồ án cuối kỳ môn Học sâu, Lớp DDU1231, **Nhóm 20**, Trường Đại học Sài Gòn
Giảng viên hướng dẫn: TS. Đỗ Như Tài

| Thành viên | MSSV | Vai trò |
| --- | --- | --- |
| Phan Đồng Minh Quân | 3123580038 | Nhóm trưởng |
| Võ Minh Tiến | 3123580053 | Thành viên |

> **Cập nhật 05/12/2026.** Đã hoàn thành dữ liệu, 12 lượt pilot, 15 lượt chính, đánh giá test, kiểm chứng độc lập và demo. Các việc còn lại đến hạn cuối 18/12/2026 nằm ở [mục 9](#9-việc-còn-lại-đến-18122026).

---

## 1. Bài toán và câu hỏi nghiên cứu

Từ một cửa sổ tín hiệu dài 2,56 giây (128 thời điểm × 9 kênh gia tốc và con quay của điện thoại đặt ở hông), mô hình dự đoán một trong sáu hoạt động: đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm. Toàn bộ đánh giá được thực hiện trên **những người chưa xuất hiện khi huấn luyện**.

| RQ | Câu hỏi | Đối chứng | Tiêu chí đã đăng ký trong đề cương |
| --- | --- | --- | --- |
| RQ1 | CNN-GRU có cải thiện Macro-F1 so với CNN-GAP và một CNN gần cùng số tham số không? | F − M0, F − M1 | Δ trung bình ≥ 0,01 và dương ở cả 3 seed |
| RQ2a | Ba kênh con quay đóng góp bao nhiêu? | F − A1 | như trên |
| RQ2b | Ba kênh gia tốc toàn phần đóng góp bao nhiêu? | F − A2 | như trên |

## 2. Dữ liệu

- **Nguồn:** [UCI HAR Using Smartphones](https://doi.org/10.24432/C54S4K), giấy phép CC BY 4.0. Gồm 10.299 cửa sổ của 30 người, 50 Hz, các cửa sổ chồng lấp 50%.
- **Đầu vào:** 9 kênh trong thư mục `Inertial Signals` theo thứ tự `body_acc xyz, total_acc xyz, body_gyro xyz`. Không dùng bảng 561 đặc trưng thủ công.
- **Chia theo người:** giữ nguyên 9 người test chính thức. 21 người còn lại chia 16 train và 5 validation bằng `GroupShuffleSplit(test_size=5, random_state=38)`. Kết quả chia lưu ở [`split_manifest.json`](experiments/phase1/split_manifest.json).

| Tập | Số người | Số cửa sổ | Dùng để |
| --- | ---: | ---: | --- |
| Train | 16 | 5.606 | Học trọng số, tính mean/std chuẩn hóa |
| Validation | 5 | 1.746 | Chọn cấu hình và epoch |
| Test | 9 | 2.947 | Chỉ đánh giá sau khi đã khóa checkpoint |

Kiểm soát rò rỉ: không có người chung giữa ba tập, không có cửa sổ trùng hoặc đoạn chồng lấp 64 thời điểm khớp chính xác giữa các tập, scaler chỉ fit trên train.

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

**Kết luận sơ bộ.**
- **RQ1 chưa được ủng hộ.** CNN-GRU có điểm trung bình cao nhất nhưng thua cả hai đối chứng ở seed 53, và chậm hơn CNN-GAP khoảng 5 lần.
- **RQ2b được ủng hộ rõ.** Bỏ gia tốc toàn phần làm Macro-F1 giảm ở mọi seed, chủ yếu ở hai tư thế ngồi và đứng.
- **RQ2a còn bất định.** Khi huấn luyện lại từ đầu trên GPU, F − A1 chỉ còn +0,0049 và khoảng bootstrap chứa 0 ([chi tiết](experiments/kiem_tra_lap_lai/README.md)).

Chi tiết theo lớp, theo người, ma trận nhầm lẫn và độ trễ: [experiments/phase3](experiments/phase3/README.md).

## 5. Khác biệt so với đề cương

Câu hỏi nghiên cứu, cách chia tập, kiến trúc, số tham số, siêu tham số, số seed và tiêu chí kết luận giữ đúng [đề cương](proposal/). Các điểm khác:

| Hạng mục | Đề cương | Thực tế | Lý do và ảnh hưởng |
| --- | --- | --- | --- |
| Phần cứng huấn luyện | Colab miễn phí hoặc CPU | GPU RTX 3050 6 GB trên laptop của nhóm; độ trễ vẫn đo trên CPU một luồng như đã đăng ký | Có sẵn GPU nên chạy nhanh hơn. Hệ quả là kết quả huấn luyện không tất định, xem dòng dưới. |
| Tái lập | Lưu seed, trạng thái RNG, log mỗi epoch | Đã lưu đủ, nhưng chưa bật chế độ tất định của PyTorch trên GPU. Huấn luyện lại cho F: 0,9194 → 0,9092 | Số trong bảng kết quả lấy từ 15 checkpoint đã khóa và kiểm chứng được. Bản cuối kỳ chạy thêm một đợt tất định trên CPU. |
| Đợt huấn luyện lại (27 lượt) | Không có | Thêm sau khi đã mở test, lưu riêng ở `experiments/kiem_tra_lap_lai/` | Chỉ dùng để đo độ dao động giữa các lần huấn luyện; không dùng để chọn mô hình hay thay kết quả chính. |
| Trần 60 epoch | Giữ cho mọi cấu hình | Giữ đúng. Riêng A2 seed 53 chạy hết 60 epoch (epoch tốt nhất 56); hai seed còn lại có epoch tốt nhất 43 và 49 | A2 có thể chưa hội tụ hết, nên mức giảm của A2 có thể bị phóng đại. Bản cuối kỳ chạy bổ sung với trần cao hơn, ghi rõ là phân tích bổ sung. |
| Mô hình demo | Chọn theo validation, cố định trước khi mở test | Đúng quy tắc: M0 seed 91 có Macro-F1 validation cao nhất (0,9890) trong 15 lượt chính | Không phải khác biệt; ghi lại vì demo dùng M0 chứ không phải F. |
| Phân công | Quân: F, M1, demo, tích hợp. Tiến: dữ liệu, M0, chạy thực nghiệm | Tiến viết mã và chạy cả ba giai đoạn, làm demo. Quân làm đề cương, kiểm chứng độc lập, unit test, rà soát hồ sơ | Phân công đến hạn cuối được điều chỉnh lại, xem [THANH_VIEN.md](THANH_VIEN.md). |
| Repo và commit | Mỗi thành viên commit bằng tài khoản riêng | Phần việc của Tiến được bàn giao dưới dạng gói nén và được Quân commit, ghi rõ người làm trong nội dung commit kèm dòng `Co-authored-by` | Giữ đúng thông tin ai làm phần nào. |

## 6. Cấu trúc thư mục

```
PROJECT_CK/
├── README.md                  # Tệp này
├── THANH_VIEN.md              # Phân công và công việc thực tế
├── AI_USAGE.md                # Ghi nhận công cụ AI và nguồn bên ngoài
├── NhatKy_ThucNghiem_Nhom20.xlsx  # Nhật ký, kế hoạch, lượt chạy, kết quả
├── NHAT_KY_THUC_NGHIEM.md     # Nhật ký dạng văn bản theo thời gian
├── requirements.txt
├── proposal/                  # Đề cương đã nộp (PDF) và bản Markdown
├── references/                # Tài liệu tham khảo: bảng nguồn và references.bib
├── scripts/
│   ├── download_data.py       # Tải, giải nén UCI HAR vào data/
│   ├── har_data.py            # Đọc dữ liệu, kiểm tra, chia theo người, chuẩn hóa
│   ├── phase1.py              # Giai đoạn 1: EDA, manifest, chạy thử CNN-GAP
│   ├── inspect_baseline.py    # Phân tích lỗi trên validation
│   ├── predict_baseline.py    # Suy luận một cửa sổ CSV
│   ├── phase2.py              # Giai đoạn 2: định nghĩa M0/M1/F/A1/A2, pilot, 15 lượt chính
│   ├── check_phase2.py        # Nạp lại checkpoint, vẽ đường học
│   ├── evaluate_test.py       # Giai đoạn 3: đánh giá test, bootstrap, độ trễ
│   └── verify_checkpoints.py  # Kiểm chứng độc lập bằng mô hình viết lại theo đề cương
├── tests/test_models.py       # Unit test: số tham số, shape, ablation, chia tập
├── notebooks/phase1_eda.ipynb # Phân bố lớp và truy ngược một lỗi
├── experiments/
│   ├── phase1/                # Manifest, phân bố lớp, lượt chạy thử, lỗi validation
│   ├── phase2/                # 12 pilot, 15 lượt chính (config, log epoch, best.pt, mã băm)
│   ├── phase3/                # Kết quả test, bootstrap, theo lớp/người, hình
│   ├── kiem_tra_lap_lai/      # Đợt huấn luyện lại từ đầu để kiểm tra độ ổn định
│   └── kiem_chung_doc_lap/    # Kết quả của verify_checkpoints.py
├── demo/                      # Ứng dụng Streamlit và video
├── bao_cao/                   # Báo cáo (bản giữa kỳ)
└── trinh_bay/                 # Slide 20 trang và script dựng slide, poster giữa kỳ
```

Dữ liệu (`data/`) không đưa lên GitHub. Các checkpoint chỉ khoảng 50–160 KB mỗi tệp nên được lưu trực tiếp trong `experiments/phase2/`.

## 7. Hướng dẫn chạy lại

Các lệnh chạy từ thư mục `PROJECT_CK`, Python 3.12.

```bash
python -m venv .venv
source .venv/Scripts/activate          # Windows Git Bash; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py        # tạo data/UCI HAR Dataset
DATA="data/UCI HAR Dataset"
```

| Bước | Lệnh | Thời gian tham khảo |
| --- | --- | --- |
| Kiểm tra cài đặt | `python -m pytest -q tests` | vài giây |
| Kiểm chứng 15 checkpoint đã nộp | `python scripts/verify_checkpoints.py "$DATA" experiments/kiem_chung_doc_lap` | < 1 phút, CPU |
| Giai đoạn 1 | `python scripts/phase1.py "$DATA" experiments/reproduction` | < 1 phút |
| Giai đoạn 2 | `python scripts/phase2.py "$DATA" experiments/reproduction/phase2 --manifest experiments/reproduction/split_manifest.json` | ~4 phút trên RTX 3050 |
| Giai đoạn 3 | `python scripts/evaluate_test.py "$DATA" experiments/reproduction/test --phase2 experiments/reproduction/phase2 --manifest experiments/reproduction/split_manifest.json` | vài phút (gồm đo độ trễ) |
| Demo | `python -m streamlit run demo/app.py` | |

Lưu ý tái lập: các lượt chính được huấn luyện trên GPU, PyTorch chưa được ép chạy thuật toán tất định. Huấn luyện lại cho cùng cấu hình được chọn nhưng Macro-F1 từng lượt có thể lệch (F: 0,9194 → 0,9092). Muốn tái tạo đúng con số trong bảng, dùng các checkpoint đã nộp. `verify_checkpoints.py` kiểm tra điều này.

Môi trường gốc lúc chạy thực nghiệm (Python 3.12.16, PyTorch 2.8.0 + CUDA 12.8) được ghi tại [`experiments/phase1/requirements.txt`](experiments/phase1/requirements.txt) và [`experiments/phase2/environment.json`](experiments/phase2/environment.json).

## 8. Kiểm chứng độc lập

`scripts/verify_checkpoints.py` viết lại cả năm kiến trúc từ mô tả trong đề cương, không dùng code của `phase2.py`, rồi nạp 15 checkpoint đã khóa ở chế độ strict. Kết quả lần chạy ngày 05/12/2026 ([tom_tat.json](experiments/kiem_chung_doc_lap/tom_tat.json)):

- Chia tập và mean/std chuẩn hóa khớp manifest, sai lệch 0.
- 15/15 checkpoint khớp mã SHA-256 đã khóa và đúng số tham số của đề cương.
- Macro-F1 test tính lại trùng với `experiments/phase3/test_runs.csv`, sai lệch lớn nhất 0.

## 9. Việc còn lại đến 18/12/2026

- [ ] Chạy bổ sung có kiểm soát, ghi rõ là bổ sung sau khi đã mở test và không thay kết quả chính: huấn luyện tất định trên CPU; nới trần epoch cho A2, vì 2/3 lượt A2 có epoch tốt nhất từ 49 trở lên với trần 60; cân nhắc nới cho cả 5 cấu hình và tăng lên 5 seed.
- [ ] Baseline học máy cổ điển: SVM và Logistic Regression trên 561 đặc trưng có sẵn của UCI HAR, chia cùng theo người.
- [ ] Bổ sung Chương 2: thêm 3 đến 5 nghiên cứu về CNN, TCN, Transformer cho HAR; cân nhắc tái lập DeepConvLSTM trên cùng cách chia.
- [ ] Saliency trên tín hiệu cho cặp ngồi và đứng.
- [ ] Báo cáo hoàn chỉnh: đã đủ 5 chương; còn thêm kết quả bổ sung, bỏ số mục ở Lời mở đầu và bản in.
- [ ] Hoàn thiện slide sau góp ý; làm lại poster A1 theo giao diện slide mới; quay video demo; tập trả lời phản biện.
- [ ] Bảng đóng góp cuối cùng.

## 10. Tài liệu tham khảo

1. Reyes-Ortiz, J. và cs. (2013). *Human Activity Recognition Using Smartphones*. UCI. https://doi.org/10.24432/C54S4K
2. Anguita, D. và cs. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN, 437–442.
3. Ordóñez, F. J.; Roggen, D. (2016). *Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition*. Sensors 16(1), 115. https://doi.org/10.3390/s16010115
4. Cho, K. và cs. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP. https://aclanthology.org/D14-1179/

Bảng đầy đủ, ghi rõ mỗi nguồn dùng vào phần nào, cùng tệp BibTeX: [references/](references/README.md). Công cụ AI hỗ trợ được ghi nhận tại [AI_USAGE.md](AI_USAGE.md).
