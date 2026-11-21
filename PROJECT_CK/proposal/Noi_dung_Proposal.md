TRƯỜNG ĐẠI HỌC SÀI GÒN / KHOA TOÁN ỨNG DỤNG - NGÀNH KHOA HỌC DỮ LIỆU

PROPOSAL ĐỀ TÀI CUỐI KỲ

Nhận dạng hoạt động từ cảm biến điện thoại bằng CNN-GRU: / đánh giá theo người dùng và vai trò các nhóm tín hiệu

Học phần: Học sâu | Lớp: DDU1231 | Giảng viên: TS. Đỗ Như Tài

## 1. Thông tin nhóm và phân công dự kiến

| Thành viên / MSSV | Vai trò | Nhiệm vụ dự kiến | Tỷ lệ |
| --- | --- | --- | --- |
| Phan Đồng Minh Quân / 3123580038 | Nhóm trưởng | CNN-GRU, đối chứng M1; kiểm chứng, tích hợp, demo; báo cáo và thuyết trình. | 60% |
| Võ Minh Tiến / 3123580053 | Thành viên | Dữ liệu, baseline CNN; chạy thực nghiệm, ablation và phân tích kết quả. | 40% |

Hai thành viên cùng kiểm tra mã nguồn, giải thích thí nghiệm và rà soát báo cáo; tỷ lệ trên là phân công dự kiến, sẽ cập nhật theo công việc thực tế.

## 2. Bài toán, mục tiêu và câu hỏi nghiên cứu

Nhận dạng hoạt động từ tín hiệu gia tốc và con quay hỗ trợ phát triển ứng dụng nhật ký vận động. Đề tài hướng đến người phát triển ứng dụng và người dùng muốn xem lại các hoạt động cơ bản, xét phân loại một cửa sổ tín hiệu thành sáu nhãn. Trọng tâm là dự đoán trên người chưa xuất hiện khi huấn luyện, sử dụng UCI HAR Smartphones [1,2].

Mục tiêu: triển khai pipeline PyTorch có thể tái lập; so sánh CNN 1D với CNN-GRU; định lượng đóng góp của hai nhóm tín hiệu bằng ablation và minh họa suy luận qua Streamlit. Đóng góp của nhóm nằm ở thiết kế đối chứng, phân tích theo người/lớp và đánh đổi chất lượng - chi phí.

| RQ | Câu hỏi và giả thuyết dự kiến |
| --- | --- |
| RQ1 | Với cùng kiến trúc khối CNN và split, CNN-GRU có cải thiện Macro-F1 so với CNN-GAP và đối chứng gần cùng số tham số không? H1: lợi ích còn xuất hiện khi kiểm soát quy mô mô hình; báo cáo thêm độ trễ để đánh giá chi phí. |
| RQ2 | Trong CNN-GRU, tín hiệu con quay và gia tốc toàn phần đóng góp bao nhiêu? H2a/H2b: bỏ riêng từng nhóm làm giảm Macro-F1; phân tích thêm lỗi giữa hoạt động chuyển động và tư thế tĩnh. |

> Trạng thái proposal: chưa thực hiện huấn luyện; chưa có kết quả thực nghiệm. Các giả thuyết có thể được ủng hộ hoặc bác bỏ; không cam kết trước điểm số hay mức cải thiện.


---

## 3. Dữ liệu và kiểm soát rò rỉ

### 3.1. Nguồn, quy mô và biểu diễn

Sử dụng Human Activity Recognition Using Smartphones từ UCI, DOI 10.24432/C54S4K [1]. Trang gốc cung cấp bộ dữ liệu tải xuống và giấy phép CC BY 4.0; nhóm ghi nguồn, phiên bản và checksum của gói tải về. Bài báo mô tả quy trình thu thập là Anguita và cộng sự (2013) [2].

| Hạng mục | Mô tả sử dụng trong đề tài |
| --- | --- |
| Quy mô | 10.299 cửa sổ từ 30 người, 6 nhãn hoạt động; điện thoại đặt ở vùng hông [1,2]. |
| Input | 128 thời điểm x 9 kênh: body_acc x/y/z, total_acc x/y/z, body_gyro x/y/z. Lấy từ thư mục Inertial Signals; không dùng bảng 561 đặc trưng thủ công. |
| Thời gian | 50 Hz; mỗi cửa sổ dài 2,56 giây, chồng lấp 50%. Tín hiệu công bố đã qua tiền xử lý [1,2]. |
| Output | Một nhãn: đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm. Mô hình tạo 6 logits; softmax chỉ dùng khi hiển thị suy luận. |

### 3.2. Chia tập độc lập theo người

Giữ nguyên test chính thức gồm 9 người; 21 người thuộc tập train chính thức được chia thành 16 người train và 5 người validation. Dùng GroupShuffleSplit(test_size=5, random_state=38) theo subject_id [7]. Lưu ID và số mẫu từng lớp vào split_manifest.json; kiểm tra không có người chung và đủ sáu nhãn. Đây là một split cố định theo người, chưa phải đánh giá trên mọi cách chia.

Không chia ngẫu nhiên từng cửa sổ vì các đoạn chồng lấp của một người có thể gây rò rỉ. Test được khóa: không dùng để chọn epoch, siêu tham số, cấu hình ablation hoặc mô hình demo. Sau khi chốt toàn bộ cấu hình, đánh giá một đợt cuối trên test cho các mô hình đã đăng ký.

### 3.3. EDA và tiền xử lý dự kiến

EDA: thống kê số mẫu theo lớp và theo người, giá trị thiếu/không hữu hạn, bản ghi trùng và phân bố biên độ; minh họa chuỗi đại diện của sáu hoạt động. Thống kê chi tiết chỉ được điền sau khi tải và kiểm tra dữ liệu, không suy đoán trước phân bố lớp.

Chuẩn hóa: tính mean/std từng kênh chỉ trên train, dùng max(std,10-8) khi chia; áp dụng cùng scaler cho validation/test. Tín hiệu float32, nhãn 0-5; chỉ xáo trộn train. Giữ cửa sổ gốc. Đối chiếu hash để phát hiện trùng xuyên tập; giữ test gốc và loại bản sao tương ứng khỏi tập phát triển, giữ validation nếu trùng train/validation. Ghi manifest trước/sau; dừng để rà soát nếu gặp nhãn mâu thuẫn hoặc giá trị không hữu hạn.

> Giới hạn: dữ liệu có ít người và chỉ một kiểu thiết bị/bối cảnh thu thập. Kết quả trên người mới trong UCI HAR chưa chứng minh khả năng tổng quát sang mọi điện thoại, vị trí đeo hay hoạt động ngoài sáu nhãn. Hai nhóm gia tốc có quan hệ vật lý, nên ablation đo giá trị thông tin bổ sung trong thiết kế đã chọn.


---

## 4. Phương pháp PyTorch và ma trận thực nghiệm

Hướng kết hợp tích chập và mạng nơ-ron hồi tiếp tham khảo DeepConvLSTM [3]; nhóm chọn GRU [4,5] để xây dựng một cấu hình gọn. Đây là phương án thực nghiệm của nhóm, không tuyên bố kiến trúc mới hoặc kết quả SOTA. Tất cả cấu hình học sâu được huấn luyện từ đầu bằng PyTorch; không dùng pretrained weights.

### 4.1. Kiến trúc dự kiến

Pipeline F: B x 9 x 128 -> CNN 1D -> B x 64 x 64 -> GRU -> B x 64 -> Linear -> 6 logits.

Bộ trích xuất chung: Conv1d(9,32,k=5,padding=2) - BatchNorm - ReLU - Conv1d(32,64,k=5,padding=2) - BatchNorm - ReLU - MaxPool1d(2) - Dropout(p). Đầu ra có 64 kênh và 64 bước thời gian. B là kích thước batch.

M0: CNN - GAP - Linear(64,6). F: CNN - chuyển sang (B,64 bước,64 đặc trưng) - GRU một tầng, hidden_size=64 - trạng thái cuối - Linear(64,6). M1: thay GRU bằng Conv1d(64,192,1) - ReLU - Conv1d(192,64,1) - ReLU - GAP; giữ đầu Linear. M1 xử lý từng thời điểm sau CNN, không có khối hồi tiếp.

### 4.2. Ma trận đối chứng đăng ký trước

| Mã | Cấu hình / số tham số | Khác biệt so với F | RQ |
| --- | --- | --- | --- |
| M0 | CNN-GAP / 12.358 | Thay GRU bằng GAP; baseline gọn. | RQ1 |
| M1 | CNN-MLP-GAP / 37.190 | Thay khối tổng hợp; số tham số lệch F khoảng 0,34%. | RQ1 |
| F | CNN-GRU / 37.318 | Mô hình đầy đủ, 9 kênh. | RQ1, RQ2 |
| A1 | F, che body_gyro / 37.318 | Chỉ bỏ thông tin 3 kênh con quay. | RQ2 / H2a |
| A2 | F, che total_acc / 37.318 | Chỉ bỏ thông tin 3 kênh gia tốc toàn phần. | RQ2 / H2b |

Ablation A1/A2: đặt ba kênh được chọn bằng 0 sau chuẩn hóa ở train/validation/test; huấn luyện lại từ đầu. Giữ 9 kênh đầu vào và cùng số tham số như F. Cùng seed sử dụng cùng khởi tạo F/A1/A2 và thứ tự mini-batch được quản lý riêng. Số tham số trong bảng đã kiểm tra bằng PyTorch; chưa thực hiện huấn luyện.

Kiểm soát chung: cùng split, scaler, loss, optimizer, batch, trần epoch, seed và quy tắc scheduler/early stopping; không augmentation. Epoch dừng và learning rate thực tế có thể khác theo validation, sẽ được lưu log. M1 giảm yếu tố nhiễu do số tham số; so sánh vẫn là giữa các cấu hình, không chứng minh riêng cơ chế nhớ gây ra cải thiện.

> Thực nghiệm chính: 5 cấu hình x 3 seed (38, 53, 91) = 15 lượt. A1/A2 là hai biến thể chỉ đổi một nhóm tín hiệu; M1 là đối chứng quy mô, không thay thế ablation.


---

## 5. Huấn luyện, đánh giá và cách trả lời RQ

### 5.1. Thiết lập và tinh chỉnh có giới hạn

Cấu hình chung: CrossEntropyLoss không trọng số; AdamW, weight_decay=10-4; batch_size=128; tối đa 60 epoch. ReduceLROnPlateau theo validation Macro-F1 (mode=max, factor=0,5, patience=3); early stopping patience=8; gradient clipping norm=1. Lưu checkpoint có validation Macro-F1 cao nhất; nếu bằng nhau chọn epoch sớm hơn.

Tuning: 4 tổ hợp learning rate {10-3, 3x10-4} x dropout {0,1; 0,3}; mỗi tổ hợp chạy M0/M1/F tối đa 20 epoch với seed 17, tổng 12 lượt pilot. Chọn tổ hợp chung có trung bình validation Macro-F1 tốt nhất qua ba mô hình; hòa điểm ưu tiên learning rate rồi dropout nhỏ hơn. Đây là đối chiếu dưới cấu hình chung, không tìm mức tối ưu riêng của mỗi kiến trúc. Khóa cấu hình trước 15 lượt chính; không tuning riêng A1/A2.

Tài nguyên: Colab miễn phí [6] hoặc CPU; mọi mô hình dưới 38.000 tham số. Trần 27 lượt, 1.140 epoch trước early stopping; đo pilot để dự toán thời gian. Nếu hạn chế tài nguyên, giảm đồng loạt trần chính xuống 40 epoch trước đợt chính, giữ đủ 5 cấu hình/3 seed và ghi thay đổi. Lưu model, optimizer, scheduler, trạng thái RNG và log mỗi epoch để tiếp tục phiên bị ngắt; ghi thiết bị, phiên bản và thời gian thực tế.

### 5.2. Độ đo và minh chứng

Chính: Macro-F1 (đủ 6 lớp, zero_division=0), mean ± std của 3 seed. Nhãn dự đoán là argmax logits. Bổ sung: Accuracy, Balanced Accuracy, F1 từng lớp, confusion matrix, kết quả theo người và đường hội tụ. Chênh lệch được ghép theo seed; giữ cả kết quả không cải thiện.

Độ bất định: bootstrap ghép cặp 2.000 lần (seed 38): lấy lại có hoàn lại 9 ID test, giữ toàn bộ cửa sổ mỗi người và dùng cùng mẫu cho hai mô hình; tính khoảng percentile 95% của Delta trung bình qua 3 seed. Đây là mô tả thăm dò có điều kiện trên split/checkpoint đã cố định, không phải kiểm định nhiều giả thuyết hay độ bất định của toàn bộ quá trình huấn luyện.

Chi phí: thời gian train, số tham số; latency CPU batch=1, một luồng, cùng máy, eval() và inference_mode. Warm-up 50 lượt, đo 1.000 lượt trên danh sách input cố định; báo cáo median/p95, loại thời gian đọc tệp/giao diện. Phân tích lỗi minh họa bằng tín hiệu và nhãn thật/dự đoán, nhất là nhầm ngồi - đứng.

### 5.3. Liên kết RQ - phép đo - tiêu chí kết luận

| RQ / đối chứng | Chỉ số kết luận đã định trước |
| --- | --- |
| RQ1 / H1 / F-M0 và F-M1 | Cùng test 9 người, đo Delta Macro-F1 và tỷ số latency. H1 được hỗ trợ về mặt thực tiễn khi vượt cả hai đối chứng theo quy ước bên dưới; nếu chỉ vượt M0, chưa loại trừ lợi ích do tăng quy mô. |
| RQ2 / H2a, H2b / F-A1; F-A2 | Cùng test 9 người, kết luận riêng cho từng nhóm tín hiệu: Delta Macro-F1 và F1 theo lớp. Delta âm cho thấy ablation tốt hơn trong thiết lập này; không suy rộng thành kết luận cảm biến vô ích. |

Quy ước: cải thiện thực tiễn khi Delta trung bình >= 0,01 và 3/3 seed cùng dấu dương; báo cáo cả khoảng 95%. Khoảng chứa 0 được diễn giải là còn bất định. Ngưỡng này không thay thế kiểm định thống kê; không dùng test để sửa giả thuyết, ngưỡng hay mô hình.


---

## 6. Kết quả dự kiến, tiến độ và tài liệu tham khảo

### 6.1. Kết quả và sản phẩm dự kiến

Bảng M0/M1/F/A1/A2: Macro-F1 mean ± std, Delta, F1 từng lớp, tham số và latency; kèm hội tụ, lỗi điển hình và kết luận từng RQ. Demo Streamlit kiểm tra schema trước khi nhận mẫu/CSV 128 x 9 theo đúng thứ tự kênh và tiền xử lý UCI HAR, hiển thị tín hiệu, nhãn, softmax chưa hiệu chuẩn. Chọn checkpoint demo theo validation, cố định trước khi xem test. Đây là phân loại ngoại tuyến; thiết bị/vị trí mới cần đánh giá riêng.

Sản phẩm cuối kỳ: báo cáo hoàn chỉnh/bản in, slide, poster; source PyTorch và cấu hình; logs, bảng/hình, checkpoint hoặc link tải; notebook, requirements, README, video demo và bảng đóng góp thực tế. Giai đoạn hiện tại bàn giao proposal; kết quả định lượng sẽ được bổ sung sau thực nghiệm.

### 6.2. Kế hoạch 5 tuần sau khi đề tài được duyệt

| Mốc | Công việc và sản phẩm | Phụ trách |
| --- | --- | --- |
| Tuần 1 | EDA, kiểm tra giấy phép; split_manifest, scaler và DataLoader. | Tiến chính; Quân rà soát |
| Tuần 2 | M0/M1/F, kiểm thử shape/metric; 12 pilot và khóa cấu hình. | Quân: F/M1; Tiến: M0 |
| Tuần 3 | 15 lượt chính; lưu checkpoint/log, kiểm tra ablation và tái lập. | Tiến: chạy; Quân: kiểm chứng |
| Tuần 4 | Test sau khi khóa, phân tích sai số/latency; demo và bootstrap. | Tiến: bảng/hình; Quân: demo/CI |
| Tuần 5 | Báo cáo, slide, poster, video; kiểm tra gói nộp và tập phản biện. | Cả nhóm; Quân tổng hợp |

Mốc tuần là kế hoạch tương đối, sẽ quy đổi sang ngày theo hạn cuối kỳ chính thức. Repository dự kiến: github.com/phandongminhquan-sgu/Hoc_sau_BT_Phan-Dong-Minh-Quan, thư mục PROJECT_CK/ (dự kiến). Tổ chức data/models/train/evaluate/inference/experiments/demo; dataset và weights lớn để ở nguồn ngoài, kèm checksum và link có quyền truy cập.

Mỗi thành viên dùng tài khoản GitHub của mình; commit theo công việc thực tế, có mô tả rõ và cập nhật xuyên suốt quá trình. Lưu cấu hình YAML/JSON, seed, phiên bản thư viện và CSV logs; dùng Issues/PR để phân công và rà soát.

### 6.3. Tài liệu tham khảo chính

[1] Reyes-Ortiz, J. và cs. (2013). Human Activity Recognition Using Smartphones. UCI, CC BY 4.0. Dataset: https://doi.org/10.24432/C54S4K.

[2] Anguita, D. và cs. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN, tr. 437-442. Bài báo và quy trình thu thập dữ liệu.

[3] Ordóñez, F. J.; Roggen, D. (2016). Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition. Sensors 16(1), 115. doi:10.3390/s16010115.

[4] Cho, K. và cs. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. EMNLP. https://aclanthology.org/D14-1179/.

[5] PyTorch. torch.nn.GRU: tài liệu chính thức; mã nguồn thư viện: github.com/pytorch/pytorch.

[6] Google. Colaboratory FAQ. research.google.com/colaboratory/faq.html. Các nguồn web được kiểm tra ngày 03/11/2026.

[7] scikit-learn. GroupShuffleSplit, tài liệu API về chia dữ liệu theo nhóm. scikit-learn.org - GroupShuffleSplit.
