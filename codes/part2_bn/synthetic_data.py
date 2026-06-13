"""Generate synthetic CIFAR-like data for offline smoke tests when download is unavailable."""

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
SYN_DIR = ROOT / "data" / "synthetic_cifar"


def make_synthetic_loaders(n_train=2000, n_test=500, batch_size=128):
    """Create random RGB 32x32 tensors with 10 classes."""
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    train_x = torch.randn(n_train, 3, 32, 32)
    train_y = torch.randint(0, 10, (n_train,))
    test_x = torch.randn(n_test, 3, 32, 32)
    test_y = torch.randint(0, 10, (n_test,))
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
