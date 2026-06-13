"""CIFAR-10 CNN models for Part 1 (PyTorch, local/GPU)."""

import numpy as np
import torch
from torch import nn


def count_parameters(model):
    return sum(np.prod(p.shape) for p in model.parameters())


class BasicBlock(nn.Module):
    def __init__(self, channels, activation=nn.ReLU):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = activation(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class CIFARNet(nn.Module):
    """Conv-BN-Act-Pool stack + optional residual blocks + FC head."""

    def __init__(
        self,
        num_classes=10,
        widths=(64, 128, 256),
        activation="relu",
        use_bn=True,
        use_dropout=True,
        num_blocks=1,
    ):
        super().__init__()
        act_map = {
            "relu": nn.ReLU,
            "leaky_relu": nn.LeakyReLU,
            "gelu": nn.GELU,
        }
        if activation not in act_map:
            raise ValueError(f"Unknown activation: {activation}")
        Act = act_map[activation]

        layers = []
        in_ch = 3
        for w in widths:
            layers.append(nn.Conv2d(in_ch, w, kernel_size=3, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(w))
            layers.append(Act(inplace=True))
            for _ in range(num_blocks):
                layers.append(BasicBlock(w, activation=Act))
            layers.append(nn.MaxPool2d(2, 2))
            in_ch = w

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        drop = nn.Dropout(0.5) if use_dropout else nn.Identity()
        self.classifier = nn.Sequential(
            drop,
            nn.Linear(in_ch, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def build_model(config):
    return CIFARNet(
        widths=tuple(config.get("widths", (64, 128, 256))),
        activation=config.get("activation", "relu"),
        use_bn=config.get("use_bn", True),
        use_dropout=config.get("use_dropout", True),
        num_blocks=config.get("num_blocks", 1),
    )
