# Tài liệu tham khảo, Nhóm 20

Số thứ tự dưới đây khớp với mục Tài liệu tham khảo của báo cáo. Có thể nhập cả 12 nguồn từ [references.bib](references.bib).

| Mã | Tài liệu | Dùng vào phần nào | Đường dẫn |
| --- | --- | --- | --- |
| [1] | Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. CC BY 4.0 | Bộ dữ liệu: 9 kênh `Inertial Signals`, 6 nhãn, mã người, tập test chính thức 9 người | https://doi.org/10.24432/C54S4K |
| [2] | Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. *ESANN 2013*, 437–442 | Mô tả quy trình thu thập: điện thoại ở hông, 50 Hz, cửa sổ 2,56 giây chồng lấp 50%, tách body/gravity | Kỷ yếu ESANN 2013 |
| [3] | Ordóñez, F. J., Roggen, D. (2016). Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition. *Sensors*, 16(1), 115 | Ý tưởng ghép CNN 1D với mạng hồi tiếp (DeepConvLSTM), nền cho cấu hình F | https://doi.org/10.3390/s16010115 |
| [4] | Cho, K. và cs. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *EMNLP 2014*, 1724–1734 | Đơn vị GRU dùng trong F, A1, A2 và A3 | https://aclanthology.org/D14-1179/ |
| [5] | PyTorch. `torch.nn.GRU`, tài liệu chính thức | Cài đặt GRU, quy ước `batch_first` và trạng thái ẩn cuối | https://pytorch.org/docs/stable/generated/torch.nn.GRU.html |
| [6] | Paszke, A. và cs. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS 2019* | Thư viện huấn luyện và suy luận | https://arxiv.org/abs/1912.01703 |
| [7] | Pedregosa, F. và cs. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830 | `GroupShuffleSplit` để chia theo người, `f1_score` cho Macro-F1 | https://jmlr.org/papers/v12/pedregosa11a.html |
| [8] | Yang, J. B. và cs. (2015). Deep Convolutional Neural Networks on Multichannel Time Series for Human Activity Recognition. *IJCAI*, 3995–4001 | Trích đặc trưng từ nhiều kênh tín hiệu theo thời gian bằng CNN | [Kỷ yếu IJCAI](https://www.ijcai.org/Proceedings/15/Papers/561.pdf) |
| [9] | Ignatov, A. (2018). Real-time human activity recognition from accelerometer data using Convolutional Neural Networks. *Applied Soft Computing*, 62, 915–922 | Nhận dạng từ gia tốc và chi phí suy luận | [Bài báo](https://www.sciencedirect.com/science/article/pii/S1568494617305665) |
| [10] | Hammerla, N. Y., Halloran, S., Plötz, T. (2016). Deep, Convolutional, and Recurrent Models for Human Activity Recognition Using Wearables. *IJCAI*, 1533–1540 | Đối chiếu các kiến trúc tích chập và hồi tiếp trên tín hiệu đeo người | [Kỷ yếu IJCAI](https://www.ijcai.org/Proceedings/16/Papers/220.pdf) |
| [11] | Bai, S., Kolter, J. Z., Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling | Mạng tích chập thời gian (TCN) trong phần nghiên cứu liên quan | [arXiv:1803.01271](https://arxiv.org/abs/1803.01271) |
| [12] | Vaswani, A. và cs. (2017). Attention Is All You Need. *NeurIPS*, 30 | Cơ chế tự chú ý và hướng mở rộng với Transformer | [Kỷ yếu NeurIPS](https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) |

Nhóm sử dụng dữ liệu ở [1] và quy trình thu thập được mô tả ở [2]. Bảng [ghi nhận công cụ và nguồn](../AI_USAGE.md) nêu cách nhóm dùng PyTorch, scikit-learn và các công cụ AI.
