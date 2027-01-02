"""S3 Training — M03 (Thái Trí): huấn luyện FashionMLP và lưu/nạp trọng số."""

import warnings
from pathlib import Path

import torch
from torch import nn

from src.evaluation import metrics


def _train_epoch(model, loader, criterion, optimizer, device):
    """Dùng chung vòng lặp để lấy cả loss và accuracy mà không duyệt lại tập train."""
    model.train()
    total_loss = 0.0
    correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # CrossEntropyLoss mặc định trả về trung bình batch. Batch cuối có thể nhỏ hơn.
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        total += batch_size

    if total == 0:
        raise ValueError("Tập train không có mẫu nào.")
    return total_loss / total, correct / total


def train_one_epoch(model, loader, criterion, optimizer, device="cpu"):
    """Huấn luyện một epoch, trả về loss trung bình trên từng mẫu (float)."""
    train_loss, _ = _train_epoch(model, loader, criterion, optimizer, device)
    return train_loss


def _evaluate(model, loader, device):
    """Ưu tiên M04. Chỉ dùng phép đo tạm khi gặp đúng phần khung ở Phase 0."""
    try:
        return metrics.evaluate_model(model, loader, device=device)
    except NotImplementedError as exc:
        if str(exc) != "M04 (S4 Evaluation): implement evaluate_model":
            raise
        warnings.warn("M04 chưa triển khai. MVP đang dùng phép đánh giá tạm của M03.")

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        raise ValueError("Tập test không có mẫu nào.")
    return {"loss": total_loss / total, "accuracy": correct / total}


def train_model(model, train_loader, test_loader=None, epochs=10, lr=0.001, device="cpu"):
    """Dùng Adam và trả về các danh sách theo epoch. Accuracy tính theo tỷ lệ 0–1.

    Train đo trên từng batch trước cập nhật, test đo ở cuối epoch.
    Nếu không truyền test_loader, hai danh sách test sẽ để trống.
    """
    if epochs < 1:
        raise ValueError("Số epoch phải lớn hơn 0.")

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "train_accuracy": [], "test_loss": [], "test_accuracy": []}

    for epoch in range(1, epochs + 1):
        loss, accuracy = _train_epoch(model, train_loader, criterion, optimizer, device)
        history["train_loss"].append(loss)
        history["train_accuracy"].append(accuracy)
        log = f"Epoch {epoch}/{epochs} | train_loss={loss:.6f} | train_accuracy={accuracy:.2%}"

        if test_loader is not None:
            scores = _evaluate(model, test_loader, device)
            test_loss = float(scores["loss"])
            test_accuracy = float(scores["accuracy"])
            history["test_loss"].append(test_loss)
            history["test_accuracy"].append(test_accuracy)
            log += f" | test_loss={test_loss:.6f} | test_accuracy={test_accuracy:.2%}"

        print(log, flush=True)

    return history


def save_checkpoint(model, path):
    """Chỉ lưu state_dict để có thể nạp lại vào cùng kiến trúc."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(model, path, device="cpu"):
    """Nạp trọng số vào model được cung cấp và chuyển sang chế độ dự đoán."""
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()
