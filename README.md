# PYTORCH-FASHIONMNIST-CLASSIFICATION

> **Trạng thái: Phase 0 (skeleton, M06).** Repo đã khóa cấu trúc, interface và tài liệu khung;
> code nghiệp vụ của M01–M05 đang được các thành viên implement trên branch/PR riêng.
> Chạy end-to-end hiện chưa được — xem `DESIGN.md` để biết interface từng module.

## 1. Tổng quan

Practice 1: phân loại 10 lớp FashionMNIST bằng MLP tự dựng trong PyTorch
(784 → 256 → 10 logits). Pipeline gồm 6 stage S1→S6, mỗi thành viên phụ trách một stage (M01–M06).

## 2. Mục tiêu và gate

- Test accuracy **≥ 85%** sau 10 epochs.
- FashionMLP mặc định đúng **203.530 tham số**, không Softmax ở lớp cuối.
- Batch đầu: ảnh `(64, 1, 28, 28)` trong `[-1, 1]`, nhãn `(64,)`.
- Pipeline chạy 1 lệnh, dừng khi gate fail; `save_load_diff < 1e-4`; pytest pass.
- Chi tiết phân công: xem `DEFINE.md`.

## 3. Cài đặt

```bash
git clone https://github.com/beloncuaem/PYTORCH-FASHIONMNIST-CLASSIFICATION.git
cd PYTORCH-FASHIONMNIST-CLASSIFICATION
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/test_skeleton.py -q   # smoke test Phase 0 (chưa cần torch cho phần config)
```

## 4. Cấu trúc repo

```
src/
  config.py                 # hằng số chung: seed, batch, 3 config tuning
  data/dataset.py           # M01: get_dataloaders, CLASS_NAMES
  model/network.py          # M02: FashionMLP, autograd_demo
  training/trainer.py       # M03: train loop, save/load checkpoint
  evaluation/metrics.py     # M04: evaluate_model, confusion matrix
  experiments/run_experiments.py  # M05: chạy 3 config tuning
run_pipeline.py             # M06: pipeline S1->S6 (Phase 4)
tests/  figures/  results/  models/
DEFINE.md  DESIGN.md  ai_usage.md
```

## 5. S1 — Data (M01, TV1)

FashionMNIST root `data`, `Compose([ToTensor(), Normalize((0.5,), (0.5,))])`, batch 64, seed 42.
Sản phẩm: `src/data/dataset.py`, `figures/sample_grid.png` (10 class, đúng thứ tự `CLASS_NAMES`).

## 6. S2 — Model (M02, TV2)

`FashionMLP`: Linear/ReLU, tự flatten trong `forward`, logits 10 lớp không Softmax;
kèm `autograd_demo()` (gradient đúng `2*x`). Input `(4,1,28,28)` → output `(4,10)`.

## 7. S3 — Training (M03, Thái Trí)

`train_one_epoch` đúng thứ tự zero_grad → forward → CrossEntropyLoss → backward → step;
`train_model` dùng Adam lr=0.001 và chấm `evaluate_model` mỗi epoch;
`save_checkpoint`/`load_checkpoint` qua `state_dict` (`models/fashion_mnist_mlp.pt`).

## 8. S4 — Evaluation (M04, TV4)

`evaluate_model` (`eval()` + `no_grad()`, dùng chung cả nhóm), accuracy từng class,
confusion matrix 10×10 (lưu ý cặp Shirt ↔ T-shirt/top/Pullover), `predict_samples(n=32)`.

## 9. S5 — Tuning (M05, TV5)

3 config trong `src/config.py` (baseline-adam / sgd / wide-adam), mỗi config 10 epochs, batch 64.
Kết quả: `results/experiments.json`, `figures/loss_comparison.png`, `figures/predictions.png`
(lưới 4×8 predicted vs actual, viền xanh = đúng, đỏ = sai). Chọn accuracy cao nhất; hòa giữ baseline-adam.

## 10. S6 — Packaging/Report (M06, Bùi Ngô Anh Quang) và đóng góp

`run_pipeline.py` (hỗ trợ `--epochs`, dừng khi gate fail), 3 smoke test pytest,
HTML report dạng tab offline (`Tổng quan | Pipeline | M01..M06 | Kết luận`) trong `results/report.html`.

**Đóng góp:** mỗi thành viên làm trên branch `feature/m0X-<role>-<username>`, commit `feat(m0X): ...`,
mở PR ghi log/gate thật; việc dùng AI phải khai báo trong [`ai_usage.md`](ai_usage.md).
Bảng đóng góp 6 người kèm link PR thật sẽ được điền ở Phase 4.
