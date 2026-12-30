"""Hằng số dùng chung toàn pipeline (khóa ở Phase 0 — M06).

Mọi module đọc hằng số từ đây, không hard-code rải rác.
Thứ tự 10 class nằm ở src/data/dataset.py (CLASS_NAMES).
"""

SEED = 42
BATCH_SIZE = 64
DATA_ROOT = "data"
EPOCHS = 10
DEVICE = "cpu"  # đổi thành "cuda" nếu máy có GPU

# Đúng 3 config ở S5/Tuning (M05). Hòa accuracy -> giữ baseline-adam.
EXPERIMENTS = [
    {"name": "baseline-adam", "optimizer": "adam", "lr": 0.001, "hidden": (256,)},
    {"name": "sgd", "optimizer": "sgd", "lr": 0.01, "hidden": (256,)},
    {"name": "wide-adam", "optimizer": "adam", "lr": 0.001, "hidden": (512, 256)},
]
