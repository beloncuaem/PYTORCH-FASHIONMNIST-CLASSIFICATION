"""Gate M01 (TV1): batch đầu đúng shape/giá trị; 60.000 train / 10.000 test.

Chạy đầy đủ ở máy đã cài torch (requirements.txt). Máy chưa có torch
thì test được skip thay vì lỗi import.
"""

import pytest

from src.data.dataset import get_dataloaders


def test_get_dataloaders_gate():
    pytest.importorskip("torch")
    train_loader, test_loader = get_dataloaders()

    assert len(train_loader.dataset) == 60_000
    assert len(test_loader.dataset) == 10_000

    images, labels = next(iter(train_loader))
    assert images.shape == (64, 1, 28, 28)
    assert labels.shape == (64,)
    assert images.min() >= -1.0
    assert images.max() <= 1.0
