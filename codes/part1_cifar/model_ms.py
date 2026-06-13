"""MindSpore CIFAR-10 models for Ascend NPU (Part 1)."""

try:
    import mindspore as ms
    from mindspore import nn, ops
except ImportError as exc:
    raise ImportError(
        "MindSpore is required for train_ms.py. Install on Ascend cluster per school docs."
    ) from exc


class BasicBlockMS(nn.Cell):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, pad_mode="pad", padding=1, has_bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, pad_mode="pad", padding=1, has_bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def construct(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + x)


class CIFARNetMS(nn.Cell):
    def __init__(self, num_classes=10, widths=(64, 128, 256), num_blocks=1):
        super().__init__()
        layers = []
        in_ch = 3
        for w in widths:
            layers.extend(
                [
                    nn.Conv2d(in_ch, w, 3, pad_mode="pad", padding=1, has_bias=False),
                    nn.BatchNorm2d(w),
                    nn.ReLU(),
                ]
            )
            for _ in range(num_blocks):
                layers.append(BasicBlockMS(w))
            layers.append(nn.MaxPool2d(2, 2))
            in_ch = w
        self.features = nn.SequentialCell(layers)
        self.pool = ops.AdaptiveAvgPool2D(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Dense(in_ch, num_classes)

    def construct(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.shape[0], -1)
        x = self.dropout(x)
        return self.fc(x)
