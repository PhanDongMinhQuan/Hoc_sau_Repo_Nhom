# Tài liệu tham khảo, Nhóm 20

Danh sách nguồn mà đồ án dựa vào, kèm phần việc mỗi nguồn được dùng. Thư mục chỉ lưu đường dẫn; nhóm không lưu bản PDF của bài báo để tránh vấn đề bản quyền. Mục trích dẫn BibTeX nằm trong [references.bib](references.bib).

| Mã | Tài liệu | Dùng vào phần nào | Đường dẫn |
| --- | --- | --- | --- |
| [1] | Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. CC BY 4.0 | Bộ dữ liệu: 9 kênh `Inertial Signals`, 6 nhãn, mã người, tập test chính thức 9 người | https://doi.org/10.24432/C54S4K |
| [2] | Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. *ESANN 2013*, 437–442 | Mô tả quy trình thu thập: điện thoại ở hông, 50 Hz, cửa sổ 2,56 giây chồng lấp 50%, tách body/gravity | Kỷ yếu ESANN 2013 |
| [3] | Ordóñez, F. J., Roggen, D. (2016). Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition. *Sensors*, 16(1), 115 | Ý tưởng ghép CNN 1D với mạng hồi tiếp (DeepConvLSTM), nền cho cấu hình F | https://doi.org/10.3390/s16010115 |
| [4] | Cho, K. và cs. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *EMNLP 2014*, 1724–1734 | Đơn vị GRU dùng trong F, A1, A2 | https://aclanthology.org/D14-1179/ |
| [5] | PyTorch. `torch.nn.GRU`, tài liệu chính thức | Cài đặt GRU, quy ước `batch_first` và trạng thái ẩn cuối | https://pytorch.org/docs/stable/generated/torch.nn.GRU.html |
| [6] | Paszke, A. và cs. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS 2019* | Thư viện huấn luyện và suy luận | https://arxiv.org/abs/1912.01703 |
| [7] | Pedregosa, F. và cs. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830 | `GroupShuffleSplit` để chia theo người, `f1_score` cho Macro-F1 | https://jmlr.org/papers/v12/pedregosa11a.html |

Ghi chú:

- [1] và [2] mô tả cùng một bộ dữ liệu. Trích [1] khi nói về dữ liệu dùng trong đồ án, trích [2] khi nói về cách thu thập.
- Nếu báo cáo hoặc slide dùng lại hình từ bài báo nào, ghi nguồn ở chú thích hình và cập nhật trang **Nguon** trong nhật ký Excel.
- Danh sách dựa trên mục tài liệu tham khảo của [đề cương](../proposal/): bỏ trang hỏi đáp Colab vì cuối cùng không dùng Colab, thay tài liệu API scikit-learn bằng bài báo gốc của thư viện, thêm bài báo gốc của PyTorch.
