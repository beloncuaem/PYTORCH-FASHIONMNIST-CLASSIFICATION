# DEFINE — Practice 1: PyTorch FashionMNIST Classification

## Bài toán

Phân loại 10 lớp của FashionMNIST (ảnh xám 28×28) bằng một MLP PyTorch tự dựng:
nhận ảnh `(B, 1, 28, 28)`, tự flatten, trả logits `(B, 10)`.

## Mục tiêu

- Test accuracy **≥ 85%** với model train 10 epochs.
- Mỗi thành viên phụ trách đúng 1 stage trong chuỗi S1→S6, làm việc trên branch riêng,
  có ≥ 1 PR trên GitHub, được CODEOWNERS bảo vệ phần của mình.
- Sản phẩm cuối: pipeline chạy bằng 1 lệnh, 3/3 pytest pass, HTML report dạng tab (offline),
  README 10 mục, bảng đóng góp 6 người kèm link PR thật.

## Phạm vi

| Stage | Module | Phụ trách | Sản phẩm chính |
|---|---|---|---|
| S1 Data | M01 | TV1 | `src/data/dataset.py`, `figures/sample_grid.png` |
| S2 Model | M02 | TV2 | `src/model/network.py` (784→256→10, 203.530 tham số) |
| S3 Training | M03 | Thái Trí | `src/training/trainer.py`, `models/fashion_mnist_mlp.pt`, `figures/loss_curves.png` |
| S4 Evaluation | M04 | TV4 | `src/evaluation/metrics.py`, `figures/confusion_matrix.png` |
| S5 Tuning | M05 | TV5 | `src/experiments/run_experiments.py`, `results/experiments.json`, `figures/predictions.png` |
| S6 Packaging/Report | M06 | Bùi Ngô Anh Quang (lead) | `run_pipeline.py`, `tests/test_pipeline.py`, `results/report.html`, README |

## Ngoài phạm vi

- Không dùng model/pretrained có sẵn; không thêm Softmax ở lớp cuối của MLP.
- Không commit dữ liệu (`data/`), model đã train hay file kết quả sinh tự động.
- CNN/augmentation không thuộc practice này (MLP + tuning cơ bản).

## Quy trình bắt buộc (Vibecoding Rule)

Define → Design → Break down → Build MVP → Implement → Test → Refactor → Commit → Document.
Mọi phần dùng AI phải khai báo trong `ai_usage.md`; commit/PR ghi rõ module (`feat(m01): ...`).

## Kế hoạch nguồn

<https://docs.google.com/spreadsheets/d/1y6Jf08wU3-Dg1Q1sf14jt5bChfIgKEzCcB7geksQQFM/edit?gid=0#gid=0>
