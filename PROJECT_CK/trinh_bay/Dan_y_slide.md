# Dàn ý slide thuyết trình, Nhóm 20 (đã duyệt 05/12/2026)

## Tóm tắt bài

Nhóm nhận dạng 6 hoạt động từ cảm biến điện thoại (UCI HAR), đánh giá trên 9 người chưa từng thấy khi huấn luyện. Hai câu hỏi: GRU có giúp hơn CNN thuần khi đã cân số tham số không (RQ1), và con quay, gia tốc toàn phần đóng góp bao nhiêu (RQ2). Kết quả chính: CNN-GRU cao nhất (0,919) nhưng chưa ổn định qua seed và đợt huấn luyện lại, chậm gấp 5 lần; gia tốc toàn phần quan trọng rõ (−0,08), chủ yếu cho ngồi, đứng, nằm; lỗi tập trung ở cặp ngồi và đứng và ở 2 trong 9 người.

## Đề xuất

- **20 trang**, khoảng 12 đến 15 phút.
- Mở đầu 2 trang, bài toán và phương pháp 5 trang, kết quả và phân tích 9 trang, kết luận 3 trang, cảm ơn 1 trang.
- Người nói: Quân trang 1 đến 7, 16, 18 đến 20; Tiến trang 8 đến 15 và 17 (phần thực nghiệm Tiến trực tiếp chạy). Nhóm có thể đổi.

## Định hướng thẩm mỹ

- Font Times New Roman cho toàn bộ chữ; tiêu đề 32 đến 36 pt, chữ thân không dưới 18 pt.
- Nền kem `#F7F3EA`, màu nhấn teal `#0F5E63`, màu phụ cam đất `#C8553D` chỉ dùng cho điểm cần chú ý (A2, lỗi).
- Họa tiết: dải sóng tín hiệu mảnh màu teal nhạt ở mép dưới, lặp lại trên mọi trang; số trang góc phải dưới.
- Mỗi trang một điểm nhìn chính: một hình hoặc một con số lớn. Hình vẽ lại từ dữ liệu thật, cùng tông màu.
- Speaker notes viết như lời nói.

## Từng trang

| # | Tiêu đề | Thông điệp | Trên màn hình | Ý nói | Bố cục | Hình, nguồn |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Nhận dạng hoạt động người từ cảm biến điện thoại bằng CNN-GRU | | Logo SGU, tên đề tài, Nhóm 20, hai thành viên, GVHD, lớp DDU1231 | | Bìa, tên đề tài canh giữa | `bao_cao/sgu_logo.png` |
| 2 | Lời chào | | "Kính chào thầy và các bạn. Nhóm 20 xin trình bày đồ án Học sâu." | Chào, giới thiệu hai thành viên | Một câu lớn giữa trang | |
| 3 | Bài toán | Đoán hoạt động của một người mới từ 2,56 giây tín hiệu | 9 kênh × 128 điểm → 6 hoạt động; dòng "Người dùng mới, không có trong dữ liệu huấn luyện" | Vì sao chia theo người: chia ngẫu nhiên làm điểm cao giả | Trái: tín hiệu 3 hoạt động; phải: sơ đồ vào, ra | `f03_tin_hieu_mau` (cắt 3 cột) |
| 4 | Hai câu hỏi nghiên cứu | Mỗi câu có tiêu chí chốt trước | RQ1, RQ2a, RQ2b mỗi câu 1 dòng; tiêu chí: Δ ≥ 0,01 và dương ở cả 3 seed | Tiêu chí đặt trước khi huấn luyện | 3 thẻ ngang | |
| 5 | Dữ liệu và chia tập | 16 / 5 / 9 người, không rò rỉ | Ba số lớn 16, 5, 9; "0 cặp cửa sổ trùng giữa các tập" | Cách kiểm tra rò rỉ | Hình trên, 3 số dưới | `f02_cua_so_theo_nguoi` |
| 6 | Năm cấu hình | Chỉ đổi một thứ mỗi lần | Sơ đồ kiến trúc; M1 lệch F 128 tham số | Vì sao cần M1 | Hình chiếm cả trang | `f04_kien_truc` |
| 7 | Thiết kế thí nghiệm | Cùng cấu hình cho mọi mô hình | lr 0,001, dropout 0,3 chọn từ 12 lượt dò; 3 seed; test khóa đến cuối | Ngân sách dò như nhau cho mọi kiến trúc | Trái: hình pilot; phải: 4 dòng cấu hình | `f05_pilot` |
| 8 | Quá trình huấn luyện | M0 chọn ở epoch 2 đến 3, A2 tới epoch 43 đến 56 | Đường học 15 lượt, đánh dấu A2 | A2 có lượt chạm trần 60 epoch | Hình lớn, chú thích 1 dòng | `f06_duong_hoc` |
| 9 | Kết quả trên 9 người kiểm tra | F cao nhất nhưng chênh ít | Ba số lớn: F 0,919, M1 0,911, M0 0,905; hình cột hai đợt | Seed 53 F thua cả hai | Số lớn trên, hình dưới | `f08_ket_qua_test` |
| 10 | Thứ hạng đảo ngược | Tốt nhất trên xác thực, kém nhất trên kiểm tra | Bảng 3 dòng: xác thực vs kiểm tra của M0, M1, F | 5 người xác thực là mẫu nhỏ; chọn epoch sớm | Bảng nhỏ, mũi tên | Số từ `validation_summary`, `test_summary` |
| 11 | Ablation | Bỏ gia tốc toàn phần: −0,08, lặp lại ở hai đợt | Hình chênh lệch và CI | Con quay chỉ đạt ở đợt chính | Hình lớn | `f09_chenh_lech` |
| 12 | F1 theo hoạt động | Gia tốc toàn phần cần cho tư thế tĩnh | Heatmap; ghi chú "Ngồi 0,83 → 0,58" | Trọng trường cho biết hướng đặt máy | Hình trái, 2 ghi chú phải | `f10_f1_theo_lop` |
| 13 | Mô hình nhầm ở đâu | Ngồi và đứng chiếm phần lớn lỗi | Ma trận nhầm lẫn; ví dụ dòng 305 | Hai cửa sổ cùng nhãn đứng, gần như phẳng | Trái ma trận, phải ví dụ | `f11_nham_lan_F`, `f14_vi_du_loi` |
| 14 | Theo từng người | 2 người chiếm 63% lỗi | Hình cột theo người; số lớn "63%" | Người 10: M1 và A2 còn cao hơn F | Hình lớn, số lớn góc phải | `f12_theo_nguoi` |
| 15 | Chất lượng và chi phí | F chậm gấp 5 lần M0 | Hình F1 vs độ trễ | 2,14 ms vẫn đủ nhanh, nhưng M0 gọn hơn | Hình lớn | `f13_chat_luong_do_tre` |
| 16 | Kết quả có đứng vững không | Huấn luyện lại 27 lượt và kiểm chứng độc lập | Bảng 2 đợt (4 dòng Δ); "15/15 checkpoint khớp, 18/18 test đạt" | Chỉ RQ2b giữ nguyên | Bảng trái, 2 dấu tích phải | Số từ `kiem_tra_lap_lai`, `kiem_chung_doc_lap` |
| 17 | Ứng dụng minh họa | Nhận CSV, trả hoạt động và điểm 6 lớp | Ảnh chụp ứng dụng | Ví dụ là một lỗi thật: đứng bị nhận thành ngồi | Ảnh giữa trang | `f15_demo` (hoặc chạy demo trực tiếp) |
| 18 | Trả lời câu hỏi | RQ1 chưa, RQ2b có, RQ2a chưa chắc | 3 dòng, mỗi dòng một nhãn màu | | 3 thẻ dọc | |
| 19 | Hạn chế và việc đến 18/12 | | 3 hạn chế; 3 việc bổ sung (CPU tất định, nới trần A2, phân tích lỗi) | Bổ sung ghi rõ là sau khi đã mở test | Hai cột | |
| 20 | Cảm ơn | | "Cảm ơn thầy và các bạn đã lắng nghe" | Mời đặt câu hỏi | Giữa trang | |

## Cần nhóm quyết

1. Thời lượng thuyết trình thầy cho là bao nhiêu phút? Dàn ý này nhắm 12 đến 15 phút.
2. Chia người nói như trên có được không?
3. Trang 17: dùng ảnh chụp hay chạy demo trực tiếp?
