"""Two matched convolutional classifiers for grayscale 48 x 48 FER2013 images."""
import torch.nn as nn


class MediumQuarter(nn.Module):
    """PyTorch port of MEDIUM_CNN with each convolutional width divided by four."""

    def __init__(self):
        super().__init__()
        layers = []
        inputs = 1
        for width, count in ((16, 2), (32, 3), (64, 3)):
            for _ in range(count):
                layers.extend((nn.Conv2d(inputs, width, 3, padding=1), nn.ReLU()))
                inputs = width
            layers.extend((nn.MaxPool2d(2), nn.Dropout(0.2)))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 6 * 6, 1024),
                                  nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, 7))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(depth, options):
    if options.get("architecture") == "medium_quarter":
        return MediumQuarter()
    return EmotionCNN(depth, options.get("dropout", 0.2), options.get("residual", False))

class ResidualDetail(nn.Module):
    """Two 3x3 convolutions at 6x6 before the last pooling operation."""
    def __init__(self, channels):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(channels), nn.ReLU(),
                                    nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(channels))

    def forward(self, x):
        return (x + self.detail(x)).relu()

def block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2))

class EmotionCNN(nn.Module):
    def __init__(self, depth, dropout=0.2, residual=False):
        super().__init__()
        if depth not in (2, 3):
            raise ValueError("depth must be 2 or 3")
        layers = [block(1, 16, stride=2), block(16, 32)]
        if depth == 3:
            layers.append(block(32, 48))
            if residual:
                conv, bn, activation, pool = layers[-1]
                layers[-1] = nn.Sequential(conv, bn, activation, ResidualDetail(48), pool)
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(3), nn.Flatten(),
                                  nn.Linear((32 if depth == 2 else 48) * 9, 96),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(96, 7))

    def forward(self, x):
        return self.head(self.blocks(x))

