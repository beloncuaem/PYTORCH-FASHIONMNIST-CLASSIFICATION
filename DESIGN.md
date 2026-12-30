# DESIGN — Kiến trúc pipeline (khóa interface ở Phase 0)

```
FashionMNIST (data/)
  └─ S1 get_dataloaders ──► (train_loader, test_loader)   ảnh (64,1,28,28) ∈ [-1,1]
       └─ S2 FashionMLP ──► logits (64,10)                 784→256→10, 203.530 tham số
            └─ S3 train_model (Adam lr=0.001, CE, 10 ep) ─► models/fashion_mnist_mlp.pt
                 └─ S4 evaluate_model ──► test accuracy ≥ 85%, confusion matrix 10×10
                      └─ S5 thử 3 config ──► config tốt nhất (hòa: baseline-adam)
                           └─ S6 run_pipeline.py ──► results/report.html (tab, offline)
```

## Interface đã khóa — đổi signature phải sửa file này trong cùng PR

| Hàm | Thuộc module | Signature | Trả về / gate |
|---|---|---|---|
| `get_dataloaders` | `src/data/dataset.py` | `(batch_size=64, seed=42, root="data", num_workers=0)` | `(train_loader, test_loader)`; 60.000/10.000 mẫu |
| `FashionMLP` | `src/model/network.py` | `__init__(hidden_sizes=(256,), num_classes=10)` | `(4,1,28,28) → (4,10)`; không Softmax cuối |
| `autograd_demo` | `src/model/network.py` | `()` | gradient đúng `2*x` |
| `train_one_epoch` | `src/training/trainer.py` | `(model, loader, criterion, optimizer, device="cpu")` | train loss (float) |
| `train_model` | `src/training/trainer.py` | `(model, train_loader, test_loader=None, epochs=10, lr=0.001, device="cpu")` | history; gọi `evaluate_model` mỗi epoch |
| `save_checkpoint` / `load_checkpoint` | `src/training/trainer.py` | `(model, path)` / `(model, path, device="cpu")` | qua `state_dict`; save/load diff < 1e-4 |
| `evaluate_model` | `src/evaluation/metrics.py` | `(model, loader, device="cpu")` | `{"loss", "accuracy"}`; `eval()` + `no_grad()` |
| `per_class_accuracy` | `src/evaluation/metrics.py` | `(model, loader, device="cpu")` | `list[float]` dài 10 theo `CLASS_NAMES` |
| `confusion_matrix` | `src/evaluation/metrics.py` | `(model, loader, device="cpu")` | tensor 10×10, hàng = nhãn thật |
| `predict_samples` | `src/evaluation/metrics.py` | `(model, loader, n=32, device="cpu")` | `(images, labels, predictions)` |
| `main` | `src/experiments/run_experiments.py` | `()` | `results/experiments.json` + 2 figure |
| `main` | `run_pipeline.py` | `--epochs` | chạy S1→S6, dừng khi gate fail |

## Quy ước dùng chung

- Hằng số (seed, batch, root, 3 config tuning) chỉ nằm trong `src/config.py`.
- Thứ tự 10 class chỉ nằm ở `CLASS_NAMES` trong `src/data/dataset.py`.
- Ảnh/normalize: `Compose([ToTensor(), Normalize((0.5,), (0.5,))])`, nền tảng cho cả sample grid lẫn training.
- S4 viết sớm (Phase 1) vì S3 cần `evaluate_model` để chấm mỗi epoch.
- Branch: `feature/m0X-<role>-<username>`; commit: `feat(m0X): ...` (M06 dùng `docs(m06):`/`test(m06):`).
