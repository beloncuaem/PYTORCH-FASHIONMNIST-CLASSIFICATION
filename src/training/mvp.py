"""Chạy riêng M03 từ thư mục gốc bằng python -m src.training.mvp (mặc định 2 epoch)."""

import argparse
import json
from pathlib import Path

import torch
from matplotlib.figure import Figure

from src.config import BATCH_SIZE, DATA_ROOT, DEVICE, EXPERIMENTS, SEED
from src.data.dataset import get_dataloaders
from src.model.network import FashionMLP, count_parameters
from src.training.trainer import load_checkpoint, save_checkpoint, train_model


def plot_loss_curves(history, path):
    """Vẽ loss từ cùng history dùng để ghi JSON, kể cả trên máy không có màn hình."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.set_title("FashionMNIST   /   Loss theo epoch", loc="left", pad=16, weight="bold", size=16)
    ax.set(xlabel="Epoch", ylabel="Cross-entropy", xticks=list(epochs))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.margins(x=0.10, y=0.22)
    for key, label, color, marker in [
        ("train_loss", "Huấn luyện", "#12647b", "o"),
        ("test_loss", "Kiểm tra", "#bd4c1a", "s"),
    ]:
        values = history[key]
        ax.plot(epochs, values, color=color, marker=marker, lw=2.4, ms=7, label=label)
        if len(values) == 2:
            for epoch, value in zip(epochs, values):
                other = "test_loss" if key == "train_loss" else "train_loss"
                offset = -16 if value < history[other][epoch - 1] else 10
                ax.annotate(f"{value:.4f}", (epoch, value), xytext=(0, offset),
                            textcoords="offset points", ha="center", color=color, weight="bold")
    ax.legend(loc="upper right", framealpha=1, edgecolor="none", ncol=2)
    fig.savefig(path, dpi=160)


@torch.no_grad()
def check_reload(model, restored, test_loader, device):
    """So sánh từng logit và từng nhãn dự đoán trên toàn bộ tập test."""
    model.eval()
    restored.eval()
    max_diff = 0.0
    changed = total = 0
    for images, _ in test_loader:
        images = images.to(device)
        before = model(images)
        after = restored(images)
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        max_diff = max(max_diff, (before - after).abs().max().item())
        changed += (before.argmax(1) != after.argmax(1)).sum().item()
        total += len(images)
    if total == 0:
        raise ValueError("Không có ảnh để kiểm tra checkpoint.")
    print(f"save_load_diff={max_diff:.8f} | changed_predictions={changed}/{total}")


def main():
    parser = argparse.ArgumentParser(description="M03 / FashionMNIST")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("Cần ít nhất 2 epoch để so sánh train loss.")

    torch.manual_seed(SEED)
    train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE, seed=SEED, root=DATA_ROOT)
    config = next(item for item in EXPERIMENTS if item["name"] == "baseline-adam")
    model = FashionMLP(hidden_sizes=config["hidden"])
    print(f"seed={SEED} | batch={BATCH_SIZE} | device={DEVICE} | Adam lr={config['lr']}")
    print(f"train={len(train_loader.dataset)} | test={len(test_loader.dataset)} | "
          f"parameters={count_parameters(model)}")

    history = train_model(model, train_loader, test_loader, epochs=args.epochs,
                          lr=config["lr"], device=DEVICE)
    if not history["train_loss"][1] < history["train_loss"][0]:
        raise RuntimeError("Train loss epoch 2 không giảm so với epoch 1.")

    checkpoint = Path("models/fashion_mnist_mlp.pt")
    save_checkpoint(model, checkpoint)
    print(f"{checkpoint.as_posix()} | {checkpoint.stat().st_size} bytes")
    restored = load_checkpoint(FashionMLP(hidden_sizes=config["hidden"]), checkpoint, DEVICE)
    check_reload(model, restored, test_loader, DEVICE)

    path = Path("results/history.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_loss_curves(history, "figures/loss_curves.png")
    print("M03 PASS | results/history.json | figures/loss_curves.png")


if __name__ == "__main__":
    main()
