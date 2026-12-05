# Ghi nhận công cụ AI và nguồn bên ngoài, Nhóm 20

Nhóm dùng công cụ AI để làm nhanh các việc lặp lại và đỡ thao tác thủ công. Các việc chính do hai thành viên thực hiện:

- **Phan Đồng Minh Quân:** đặt bài toán, câu hỏi nghiên cứu, thiết kế đối chứng và tiêu chí kết luận; kiểm chứng kết quả; viết báo cáo và slide.
- **Võ Minh Tiến:** xử lý dữ liệu, cài đặt mô hình, dò siêu tham số, chạy thực nghiệm, đánh giá trên tập kiểm tra, làm ứng dụng minh họa.

## 1. Công cụ AI

| Thành viên | Công cụ | Dùng để |
| --- | --- | --- |
| Võ Minh Tiến | Codex (OpenAI) | Hỗ trợ viết mã, sửa lỗi, viết script chạy hàng loạt các lượt huấn luyện |
| Phan Đồng Minh Quân | ChatGPT (OpenAI) | Tra cứu và góp ý câu chữ khi soạn đề cương |
| Phan Đồng Minh Quân | Claude (Anthropic) | Hỗ trợ viết script kiểm tra, vẽ hình, trình bày và định dạng báo cáo, slide, poster |

Mã và văn bản có hỗ trợ của AI đều được thành viên phụ trách đọc lại, chạy thử và chỉnh sửa. Mọi số liệu được tạo từ mã nguồn trong repo và được kiểm tra lại bằng `scripts/verify_checkpoints.py` cùng `tests/`. AI không được dùng để chọn cấu hình dựa trên tập test.

## 2. Dữ liệu, thư viện và tài liệu

| Tên | Dùng làm gì | Nguồn | Giấy phép |
| --- | --- | --- | --- |
| UCI HAR Smartphones | Dữ liệu huấn luyện và đánh giá | https://doi.org/10.24432/C54S4K | CC BY 4.0 |
| PyTorch | Định nghĩa, huấn luyện, suy luận mô hình | https://pytorch.org | BSD-3 |
| scikit-learn | Chia tập theo người, Macro-F1 | https://scikit-learn.org | BSD-3 |
| NumPy, Matplotlib, pandas | Xử lý số liệu, vẽ hình | numpy.org, matplotlib.org, pandas.pydata.org | BSD / PSF |
| Streamlit | Ứng dụng demo | https://streamlit.io | Apache-2.0 |
| Logo Trường Đại học Sài Gòn | Bìa báo cáo, slide, poster | Trang thông tin của trường | Dùng cho mục đích học tập |

## 3. Không sử dụng

- Không dùng trọng số pretrained. Mọi mô hình được huấn luyện từ đầu.
