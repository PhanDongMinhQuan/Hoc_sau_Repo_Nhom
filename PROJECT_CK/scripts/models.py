"""Các mô hình cho cửa sổ tín hiệu UCI HAR có kích thước (batch, 9, 128)."""

from torch import nn

# Giai đoạn chính chỉ chạy 5 cấu hình. A3 được bổ sung sau khi mở tập test.
SIZES = {"M0": 12358, "M1": 37190, "F": 37318, "A1": 37318, "A2": 37318}
MODEL_SIZES = {**SIZES, "A3": SIZES["F"]}
MASK_START = {"A1": 6, "A2": 3, "A3": 0}


def baseline(dropout):
    """CNN-GAP dùng trong lượt chạy thử, giữ đúng thứ tự lớp của M0_smoke.pt."""
    return nn.Sequential(
        nn.Conv1d(9, 32, 5, padding=2),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Conv1d(32, 64, 5, padding=2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Dropout(dropout),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(64, 6),
    )


class HARModel(nn.Module):
    """Dùng cùng CNN và bộ phân loại cho các cách tổng hợp theo thời gian."""

    def __init__(self, variant, dropout):
        super().__init__()
        if variant not in MODEL_SIZES:
            raise ValueError(f"Không có cấu hình {variant}")
        self.variant = variant
        # Khởi tạo đầu ra trước GRU để tái lập thứ tự lấy số ngẫu nhiên của các lượt gốc.
        base = baseline(dropout)
        self.encoder = base[:8]
        self.head = base[-1]
        if variant == "M1":
            self.temporal = nn.Sequential(
                nn.Conv1d(64, 192, 1),
                nn.ReLU(),
                nn.Conv1d(192, 64, 1),
                nn.ReLU(),
            )
        elif variant != "M0":
            self.temporal = nn.GRU(64, 64, batch_first=True)

    def forward(self, x):
        if self.variant in MASK_START:
            # Giá trị 0 sau chuẩn hóa tương ứng trung bình train của kênh bị che.
            start = MASK_START[self.variant]
            x = x.clone()
            x[:, start : start + 3] = 0

        features = self.encoder(x)
        if self.variant == "M0":
            pooled = features.mean(-1)
        elif self.variant == "M1":
            pooled = self.temporal(features).mean(-1)
        else:
            _, state = self.temporal(features.transpose(1, 2).contiguous())
            pooled = state[-1]
        return self.head(pooled)
