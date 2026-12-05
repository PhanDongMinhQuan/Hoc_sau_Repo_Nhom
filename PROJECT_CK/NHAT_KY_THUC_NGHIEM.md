# Nhật ký thực nghiệm, Nhóm 20

[Bản Excel tra cứu theo lượt chạy](NhatKy_ThucNghiem_Nhom20.xlsx), [Thành viên và phân công](THANH_VIEN.md)

## Tổng quan giữa kỳ

| Câu hỏi | Quan sát từ thí nghiệm của nhóm | Nơi đối chiếu |
| --- | --- | --- |
| GRU có cải thiện dự đoán trên người mới? | CNN-GRU dẫn đầu trung bình ở đợt chính nhưng đứng sau cả hai đối chứng ở seed 53. | [Chênh lệch theo seed](experiments/phase3/paired_bootstrap.csv) |
| Nhóm kênh nào đóng góp ổn định hơn? | Bỏ gia tốc toàn phần làm Macro-F1 giảm ở cả hai đợt. Tác động của con quay dao động nhiều hơn khi huấn luyện lại. | [Đợt lặp bổ sung](experiments/kiem_tra_lap_lai/paired_bootstrap.csv) |

Bản Excel gồm bốn trang: **Ke_hoach** ghi việc và hạn đến 18/12, **Nhat_ky** ghi 54 lượt huấn luyện, **Ket_qua** ghi kết quả theo câu hỏi nghiên cứu, **Nguon** ghi dữ liệu, tài liệu và công cụ. Thời gian chạy ở **Nhat_ky** được lấy từ log với múi giờ Việt Nam.

## Tiến độ và minh chứng

Thời gian theo UTC+7. Mốc 21/11 được hồi cứu từ commit đề cương. Các lượt tháng 12 có thời gian và kết quả trong log của nhóm. Người thực hiện ghi ở cột Giai đoạn.

| Thời điểm | Giai đoạn | Công việc, quan sát và xử lý | Minh chứng |
| --- | --- | --- | --- |
| 21/11/2026 22:48 | Đề cương, Quân | Nhóm bổ sung đề cương nhận dạng hoạt động bằng CNN-GRU. Tệp mô tả cách chia theo người, hai câu hỏi nghiên cứu và kế hoạch đối chứng. | Commit 052be08 |
| 04/12/2026 04:05–04:10 | Dữ liệu và baseline, Tiến | Kiểm tra đề cương và mã băm dữ liệu. Tạo môi trường Python 3.12, PyTorch CUDA. Đọc tín hiệu và kiểm tra nhãn, mã người, chiều dữ liệu, mẫu trùng và giá trị không hữu hạn. Chia 16/5/9 người với seed 38. | experiments/phase1/split_manifest.json, class_counts.csv, requirements.txt |
| 04/12/2026 04:10:16–04:10:29 | Dữ liệu và baseline, Tiến | Chạy thử CNN-GAP trên RTX 3050, ba epoch, seed 17. Validation Macro-F1 lần lượt là 0,9706, 0,9634 và 0,9729. Nạp lại checkpoint epoch 3 và đối chiếu nhãn dự đoán của tám cửa sổ xác thực. Chưa dùng mô hình chấm điểm test. | experiments/phase1/run.json, smoke_epochs.csv, M0_smoke.pt |
| 04/12/2026 10:55:16–10:55:23 | Kiểm chứng bổ sung, Tiến | Huấn luyện lại M0 từ đầu trên GPU với cùng seed và cấu hình. Điểm Macro-F1 từng epoch khớp lượt đầu, loss có sai khác nhỏ. Bằng chứng ở experiments/phase1/replay/. | experiments/phase1/ |
| 04/12/2026 10:55 | Kiểm chứng bổ sung, Tiến | Nạp checkpoint gốc trên CPU, đánh giá toàn bộ 1.746 cửa sổ xác thực. Kết quả có 48 lỗi, gồm 35 cửa sổ đứng bị nhận thành ngồi. Tệp validation_errors.csv liệt kê số dòng dữ liệu gốc, mã người và nhãn của từng lỗi. | experiments/phase1/ |
| 04/12/2026 10:58 | Kiểm chứng bổ sung, Tiến | Chạy toàn bộ notebook phân bố lớp và truy nguyên một lỗi đứng thành ngồi từ dữ liệu UCI. Kiểm tra trung bình sau chuẩn hóa bằng 0, độ lệch chuẩn bằng 1 trên train với sai số tuyệt đối tối đa cho phép 0,000001. Xuất các phân vị biên độ theo kênh và đơn vị vật lý. | experiments/phase1/ |
| 04/12/2026 10:59:27–10:59:34 | Kiểm chứng bổ sung, Tiến | Tạo môi trường Python sạch từ requirements.txt và huấn luyện lại. Macro-F1 tốt nhất 0,97289 ở epoch 3. Xem clean_environment_run.json và clean_environment_epochs.csv trong experiments/phase1. | experiments/phase1/ |
| 04/12/2026 11:00–11:06 | Kiểm chứng bổ sung, Tiến | Thử bộ đọc với ba lỗi đầu vào có chủ đích: thiếu dòng mã người, sai nhãn và giá trị NaN. Cả ba trường hợp đều bị phát hiện. Bổ sung kiểm tra chồng lấp chính xác theo bước trượt gốc 64 thời điểm trên cả chín kênh. Cả sáu hướng so sánh giữa ba tập đều cho 0 cặp, còn ví dụ kiểm chứng có một cặp chồng lấp được phát hiện đúng. Số liệu nằm trong split_manifest.json. | experiments/phase1/ |
| 04/12/2026 11:07:47–11:07:55 | Kiểm chứng bổ sung, Tiến | Chạy toàn bộ lượt thử trên CPU, gồm ba epoch và kiểm tra nạp lại checkpoint. Macro-F1 ở hai epoch đầu có chênh lệch so với GPU; epoch 3 đạt 0,97289. Log và cấu hình trong cpu_epochs.csv và cpu_run.json. | experiments/phase1/ |
| 04/12/2026 11:49–11:50 | Kiểm chứng bổ sung, Tiến | Chạy suy luận một cửa sổ từ CSV trên CPU. Mẫu xác thực dòng 4695, người 23, nhãn đứng được dự đoán là ngồi, khớp danh sách lỗi đánh giá theo lô. Xem scripts/predict_baseline.py và experiments/phase1/validation_example_4695.csv. | experiments/phase1/ |
| 04/12/2026 14:56–14:57 | Kiểm chứng bổ sung, Tiến | Sau khi tiếp tục công việc, giải nén lại gói UCI vào thư mục tạm, sao chép mã nguồn và chạy quy trình độc lập. SHA-256 của manifest tái tạo khớp bản gốc. Điểm xác thực và toàn bộ ma trận nhầm lẫn được tái lập, gồm 48 lỗi trên 1.746 cửa sổ. | experiments/phase1/ |
| 04/12/2026 15:09 | Kiểm chứng bổ sung, Tiến | Xuất và kiểm tra biểu đồ ba epoch từ CSV của lượt thử. Diễn biến loss và Macro-F1 xem trong experiments/phase1/training_curves.png. | experiments/phase1/ |
| 04/12/2026 16:45 | Kiểm chứng bổ sung, Tiến | Xuất bản Git 4fb1af5 sang thư mục tạm, đối chiếu đủ 31 mục trong danh mục với Git blob và kiểm tra tất cả đường dẫn tồn tại. Dùng checkpoint trong bản xuất để suy luận lại mẫu dòng 4695, kết quả ngồi với điểm softmax 0,6343. | experiments/phase1/ |
| 04/12/2026 18:34–18:35 | Giai đoạn 2, Tiến | Đối chiếu cấu hình với đề cương và triển khai năm biến thể PyTorch. Kiểm tra số tham số, kích thước đầu ra và việc che đúng ba kênh trên tensor sau chuẩn hóa. Với cùng seed, đầu ra A1 và A2 khớp với F khi áp dụng mặt nạ tương ứng ở đầu vào. | experiments/phase2/ |
| 04/12/2026 18:35–18:36 | Giai đoạn 2, Tiến | Trong lượt pilot M1, Windows tạm chặn đổi tên tệp trạng thái huấn luyện. Bổ sung thao tác thử lại khi thay tệp và tiếp tục từ trạng thái đã lưu. Các lượt hoàn tất trước đó được giữ nguyên. | experiments/phase2/ |
| 04/12/2026 18:39 | Giai đoạn 2, Tiến | Hoàn tất 12 pilot và 15 lượt chính trên RTX 3050. Khóa cấu hình lr 0,001 và dropout 0,3. Nạp lại cả 15 checkpoint trên CPU và đối chiếu Macro-F1 của toàn bộ 1.746 mẫu xác thực; tất cả trùng log GPU. Ghi bảng chênh lệch theo seed và mã băm checkpoint, cập nhật bản thảo Google Docs. Chưa đánh giá test. | experiments/phase2/ |
| 04/12/2026 18:42 | Giai đoạn 3, Tiến | Kiểm tra mã băm 15 checkpoint và khóa M0 seed 91 cho minh họa theo điểm validation. Commit 0111857 ghi quyết định trước khi đánh giá test. | experiments/phase3/ |
| 04/12/2026 18:43:20–18:43:54 | Giai đoạn 3, Tiến | Đánh giá 2.947 cửa sổ của chín người test, đo latency CPU batch 1, bootstrap ghép cặp theo người 2.000 lần. Tệp evaluation.json ghi môi trường và thời gian. Tính lại Macro-F1 và accuracy từ bảng 44.205 dự đoán, khớp cả 15 lượt. | experiments/phase3/ |
| 04/12/2026 18:46 | Giai đoạn 3, Tiến | Cập nhật và đọc lại bản thảo Google Docs đủ năm chương, bảng kết quả test, phân tích lỗi và hình tín hiệu minh họa. | experiments/phase3/ |
| 04/12/2026 19:22 | Giai đoạn 3, Tiến | Rà soát độc lập 27 checkpoint và tính lại 4 khoảng bootstrap từ dự đoán gốc. Huấn luyện lại đủ 12 pilot và 15 lượt chính trong thư mục mới. Kết luận về con quay nhạy với đợt huấn luyện; số liệu hai đợt được lưu riêng. Kiểm tra khôi phục sau gián đoạn có chủ đích trên CPU, log từng epoch và trọng số tốt nhất khớp lượt chạy liền mạch. Bằng chứng và giới hạn trong experiments/kiem_tra_lap_lai/. | experiments/kiem_tra_lap_lai/ |
| 04/12/2026 | Giai đoạn 4, Tiến | Hoàn thiện bản báo cáo A4, slide 9 trang, poster A1 dọc và ứng dụng Streamlit. Thử tải cửa sổ CSV của người 23 vào ứng dụng. Bản chạy dùng checkpoint M0 seed 91 đã chọn trước khi mở test. | DOC_TRUOC_KHI_CHAY.md |
| 05/12/2026 | Giai đoạn 4, Tiến | Mở lại demo sau khi khởi động máy, ghi video minh họa 16 giây từ bốn trạng thái thực tế của ứng dụng. Chuẩn bị bản nén kèm dữ liệu UCI, hướng dẫn chạy và bảng thành viên theo đề cương. | DOC_TRUOC_KHI_CHAY.md |
| 05/12/2026 | Rà soát hồ sơ giữa kỳ, Tiến | Đối chiếu loss tại epoch chọn cho 54 lượt. Ghép điểm test và độ trễ cho 30 lượt chính của hai đợt. Bổ sung bảng F1 theo hoạt động vào báo cáo và truy ngược lỗi ở dòng 305 đến dự đoán theo từng seed. | [Điểm theo lớp](experiments/phase3/test_classes.csv) và [nhật ký từng lượt](NhatKy_ThucNghiem_Nhom20.xlsx) |
| 05/12/2026 | Kiểm chứng độc lập, Quân | Viết lại năm cấu hình theo mục 4.1 đề cương, không dùng mã của phase2.py. Tự chia lại tập, tính lại scaler, nạp 15 checkpoint và chấm lại test: chia tập khớp manifest, 15/15 mã băm khớp, số tham số khớp đề cương, Macro-F1 trùng bảng kết quả. | [scripts/verify_checkpoints.py](scripts/verify_checkpoints.py), [kết quả](experiments/kiem_chung_doc_lap/) |
| 05/12/2026 | Unit test, Quân | Viết 18 test cho số tham số, kích thước đầu ra, cơ chế che kênh của A1/A2, tách người giữa các tập. Tất cả đạt. | [tests/test_models.py](tests/test_models.py) |
| 05/12/2026 | Rà soát gói nộp, Quân | Sửa số nhóm trên đề cương thành Nhóm 20; thêm script tải dữ liệu, requirements chung, README đồ án, AI_USAGE, bảng thành viên theo công việc thực tế; dựng lại nhật ký Excel. | [README.md](README.md), [NhatKy_ThucNghiem_Nhom20.xlsx](NhatKy_ThucNghiem_Nhom20.xlsx) |
| 05/12/2026 | Báo cáo và slide, Quân | Vẽ lại 15 hình từ dữ liệu và CSV kết quả. Viết lại báo cáo 35 trang theo cấu trúc 5 chương của đề, đối chiếu từng số liệu với file trong experiments/. Dựng slide 20 trang theo dàn ý đã duyệt. Rà soát lần hai: sửa 7 câu sai hoặc nói quá so với dữ liệu, thêm lời cam đoan, bỏ bớt ngoặc đơn. Làm lại poster A1 dọc theo giao diện slide bằng `trinh_bay/tao_poster.py`. | [scripts/make_figures.py](scripts/make_figures.py), [bao_cao/](bao_cao/), [trinh_bay/](trinh_bay/) |

## Ma trận câu hỏi và đối chứng

| Mã | Câu hỏi | Đối chứng | Giữ cố định | Tiêu chí | Kết quả hai đợt / đối chứng | Kết luận |
| --- | --- | --- | --- | --- | --- | --- |
| RQ1, kiến trúc | GRU có cải thiện Macro-F1 so với hai CNN? | F−M0 và F−M1 | Cùng split, tiền xử lý, ngân sách và seed | Δ ≥ 0,01; dương 3/3 seed với cả hai đối chứng | Δ +0,0143 và +0,0083; dương 2/3 ở từng so sánh | Chưa đạt ở cả đợt chính và đợt lặp. |
| RQ2, con quay | Ba kênh con quay bổ sung bao nhiêu thông tin? | F−A1 | Chỉ che body_gyro; cùng trọng số khởi tạo, thứ tự lô | Δ ≥ 0,01; dương 3/3 seed | Δ +0,0205; đợt lặp +0,0049 | Đạt ở đợt chính; đợt lặp có khoảng 95% chứa 0. |
| RQ2, gia tốc | Gia tốc toàn phần đóng góp bao nhiêu? | F−A2 | Chỉ che total_acc; giữ body_acc và body_gyro | Δ ≥ 0,01; dương 3/3 seed | Δ +0,0799; đợt lặp +0,0887 | Đạt ở cả hai đợt, mỗi đợt đều dương 3/3 seed. |

## Tra cứu theo lượt chạy

Mỗi đợt có 12 lượt dò cấu hình và 15 lượt chính. Trang **Nhat_ky** lưu thời điểm bắt đầu của 54 lượt, tốc độ học, dropout, số epoch đã chạy, epoch giữ lại, loss huấn luyện, loss và Macro-F1 xác thực tại epoch đó. Ba cột Macro-F1 test, balanced accuracy và độ trễ chỉ có ở lượt chính; lượt dò để trống vì việc chọn cấu hình chỉ dùng tập xác thực. Lượt thử CNN ba epoch ở đầu dự án được ghi riêng trong bảng tiến độ.

### Ngày 04/12, Chọn cấu hình bằng tập xác thực

Nhóm cố định seed 17 rồi thử mỗi cặp tham số trên M0, M1 và F. Với mỗi kiến trúc, nhóm lấy Macro-F1 cao nhất trên năm người xác thực, sau đó tính trung bình ba kiến trúc. Bảng dưới ghi điểm của từng tổ hợp. Điểm từng kiến trúc có trong tệp lượt dò để tính lại trung bình. [Lượt dò đợt chính](experiments/phase2/pilot_runs.csv), [Lượt dò đợt lặp](experiments/kiem_tra_lap_lai/pilot_runs.csv).

| Tốc độ học | Dropout | Macro-F1 đợt chính | Macro-F1 đợt lặp |
| ---: | ---: | ---: | ---: |
| 0,0003 | 0,1 | 0,96869 | 0,96759 |
| 0,0003 | 0,3 | 0,96813 | 0,96813 |
| 0,001 | 0,1 | 0,96899 | 0,96916 |
| 0,001 | 0,3 | **0,96950** | **0,96968** |

Hai đợt chọn cùng tổ hợp cho cả năm mô hình. Trong đợt chính, hai cấu hình dẫn đầu chỉ cách nhau 0,00051 điểm. Nhóm giữ quy tắc đã chốt và dùng cùng tham số cho các mô hình, kể cả các lượt che cảm biến.

### Ngày 04/12, Theo dõi một checkpoint từ huấn luyện đến kiểm tra

Lượt F seed 38 bắt đầu lúc 18:36:49 và kết thúc lúc 18:36:54. Bảng ghi ba thời điểm có ý nghĩa đối với quyết định chọn trọng số. Số liệu được làm tròn khi trình bày. [Log đầy đủ 19 epoch](experiments/phase2/main/F_38/epochs.csv).

| Epoch | Tốc độ học | Loss huấn luyện | Loss xác thực | Macro-F1 xác thực | Quan sát |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0,001 | 1,0175 | 0,5765 | 0,8453 | Điểm đầu để theo dõi quá trình học. |
| 11 | 0,0005 | 0,1134 | 0,1603 | **0,9608** | Điểm xác thực cao nhất của lượt. |
| 19 | 0,00025 | 0,1020 | 0,1884 | 0,9506 | Loss train tiếp tục giảm, nhưng tám epoch tiếp theo chưa vượt điểm ở epoch 11. |

Nhóm nạp checkpoint epoch 11 để chấm 2.947 cửa sổ test. Macro-F1 đạt 0,9304 và thời gian suy luận trung vị trên CPU đạt 2,079 ms cho một cửa sổ. Đây là kết quả của một checkpoint. Điểm 0,9194 trong bảng kết quả báo cáo là trung bình của cả ba seed. Mã băm của tệp F_38 có trong danh mục checkpoint để nhận diện đúng bộ trọng số. [Danh mục](experiments/phase2/main_checkpoints.csv), [Kết quả từng seed](experiments/phase3/test_runs.csv).

### Ngày 04/12, Sự cố khi ghi trạng thái và kiểm tra phục hồi

Trong lượt dò M1, Windows tạm khóa tệp đích ở thao tác thay tệp trạng thái. Nhóm bổ sung cơ chế thử lại sau khi gặp lỗi quyền truy cập và cho phép tiếp tục từ trạng thái đã lưu. Trong bước rà soát sau đó, nhóm chủ động ngắt một lượt trên CPU rồi chạy tiếp. Log từng epoch và trọng số tốt nhất khớp với lượt chạy liên tục ở phép kiểm tra này. [Mã huấn luyện](scripts/phase2.py), [Biên bản kiểm tra](experiments/kiem_tra_lap_lai/README.md).

### Ngày 04/12, Đọc kết quả ghép cặp giữa hai đợt

Trang **Ket_qua** lưu tám phép so sánh, gồm chênh lệch từng seed và khoảng 95% từ 2.000 mẫu bootstrap theo người. Dấu dương nghĩa là F có Macro-F1 cao hơn đối chứng. Trong đợt chính, F vượt M1 ở seed 38 và 91, nhưng thấp hơn 0,0092 ở seed 53. Khi huấn luyện lại, chênh lệch trung bình với M1 đổi từ +0,0083 thành −0,0019. Do đó, kết quả chưa đạt tiêu chí ưu thế kiến trúc của RQ1. [Đợt chính](experiments/phase3/paired_bootstrap.csv), [Đợt lặp](experiments/kiem_tra_lap_lai/paired_bootstrap.csv).

Khi bỏ gia tốc toàn phần, chênh lệch trung bình đạt +0,0799 và +0,0887 ở hai đợt, đều dương tại cả ba seed. Khi bỏ con quay, chỉ một seed ở đợt lặp còn chênh lệch dương. Khoảng 95% của đợt này kéo dài từ −0,0162 đến +0,0285. Nhóm giữ kết quả theo từng đợt vì chúng dùng chung chín người kiểm tra.

## Hình minh họa và phân tích lỗi

| Hình | Nguồn dữ liệu | Mã tạo / bảng dữ liệu | Tệp đầu ra | Vị trí sử dụng |
| --- | --- | --- | --- | --- |
| Ví dụ sáu hoạt động | Dữ liệu train UCI | scripts/har_data.py | experiments/phase1/train_examples.png | Khám phá dữ liệu |
| Đường học baseline | CSV ba epoch | scripts/inspect_baseline.py | experiments/phase1/training_curves.png | Báo cáo, hình 1 |
| Đường học chính | 15 log epoch | scripts/check_phase2.py | experiments/phase2/main_curves.png | Kiểm tra hội tụ |
| Ma trận nhầm lẫn | F, seed 38, test | scripts/evaluate_test.py | experiments/phase3/test_confusion.png | Slide 8 bản nháp đầu |
| Hai cửa sổ đứng | Dòng test 305 và 1 | scripts/evaluate_test.py | experiments/phase3/test_examples.png | Báo cáo, hình 2 |
| Macro-F1 ± SD | Ba seed đợt chính | experiments/phase3/test_summary.csv | trinh_bay/Poster_Nhom20.pdf | Poster A1 |

Tệp test_predictions.csv ghi nhãn thật và dự đoán của toàn bộ 2.947 cửa sổ test cho 15 checkpoint. Để lần lại ví dụ ở Hình 2 của báo cáo, lọc cột dòng test theo số 305. Người số 4 có nhãn thật là đứng. F seed 38 và 53 cùng nhận thành ngồi, còn seed 91 nhận đúng. Dòng 1 thuộc người số 2 cũng mang nhãn đứng và được cả ba seed nhận đúng. Hai cửa sổ giúp kiểm tra một trường hợp cụ thể. Mức độ phổ biến của lỗi đứng thành ngồi được đếm trên toàn bộ test, đạt 74 cửa sổ với F seed 38. [Bảng gốc của 15 checkpoint](experiments/phase3/test_predictions.csv).

## Tài nguyên và nguồn tham khảo

| Loại | Tài nguyên | Tác giả / nguồn | Đường dẫn / tệp | Cách dùng |
| --- | --- | --- | --- | --- |
| Dữ liệu | UCI HAR Smartphones | Reyes-Ortiz và cộng sự | https://doi.org/10.24432/C54S4K | CC BY 4.0; tín hiệu theo cửa sổ |
| Trọng số | 15 checkpoint đợt chính | Huấn luyện từ đầu bằng PyTorch | experiments/phase2/main_checkpoints.csv | SHA-256 được kiểm tra trước test |
| Nguồn hình | Đồ thị huấn luyện, ma trận nhầm lẫn, tín hiệu minh họa | Log và dự đoán của nhóm | scripts/evaluate_test.py | Xem mục Hình minh họa ở trên |
| Công cụ hỗ trợ | Codex, ChatGPT, Claude | OpenAI, Anthropic | AI_USAGE.md | Chi tiết theo từng thành viên trong AI_USAGE.md |
