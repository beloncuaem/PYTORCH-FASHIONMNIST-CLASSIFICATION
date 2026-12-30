"""Smoke test Phase 0: khóa config + interface, không cần cài torch.

Phase 4 (M06) sẽ thay file này bằng tests/test_pipeline.py với gate thật
(shape batch, 203.530 tham số, accuracy, save/load).
"""

import ast
from pathlib import Path

from src.config import BATCH_SIZE, EXPERIMENTS, SEED
from src.data.dataset import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_FUNCTIONS = {
    "src/data/dataset.py": ["get_dataloaders"],
    "src/model/network.py": ["autograd_demo"],
    "src/training/trainer.py": [
        "train_one_epoch",
        "train_model",
        "save_checkpoint",
        "load_checkpoint",
    ],
    "src/evaluation/metrics.py": [
        "evaluate_model",
        "per_class_accuracy",
        "confusion_matrix",
        "predict_samples",
    ],
    "src/experiments/run_experiments.py": ["main"],
    "run_pipeline.py": ["main"],
}


def test_config_matches_plan():
    assert SEED == 42
    assert BATCH_SIZE == 64
    assert [e["name"] for e in EXPERIMENTS] == ["baseline-adam", "sgd", "wide-adam"]
    assert EXPERIMENTS[0] == {
        "name": "baseline-adam",
        "optimizer": "adam",
        "lr": 0.001,
        "hidden": (256,),
    }
    assert EXPERIMENTS[1]["optimizer"] == "sgd" and EXPERIMENTS[1]["lr"] == 0.01
    assert EXPERIMENTS[2]["hidden"] == (512, 256)


def test_class_names_order():
    assert len(CLASS_NAMES) == 10
    assert CLASS_NAMES[0] == "T-shirt/top"
    assert CLASS_NAMES[6] == "Shirt"
    assert CLASS_NAMES[-1] == "Ankle boot"


def test_module_interfaces_exist():
    for rel_path, funcs in EXPECTED_FUNCTIONS.items():
        tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
        defined = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }
        for name in funcs:
            assert name in defined, f"{rel_path} thiếu {name} (xem DESIGN.md)"
    network = ast.parse((ROOT / "src/model/network.py").read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ClassDef) and node.name == "FashionMLP"
        for node in network.body
    )
