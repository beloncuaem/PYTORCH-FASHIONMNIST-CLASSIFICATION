"""S3 Training — M03 (Thái Trí, Phase 2): training loop + save/load."""


def train_one_epoch(model, loader, criterion, optimizer, device="cpu"):
    """Train 1 epoch, trả về train loss trung bình (float).

    Thứ tự bắt buộc: optimizer.zero_grad() -> forward -> criterion ->
    loss.backward() -> optimizer.step().
    """
    raise NotImplementedError("M03 (S3 Training): implement train_one_epoch")


def train_model(model, train_loader, test_loader=None, epochs=10, lr=0.001, device="cpu"):
    """Train nhiều epoch bằng Adam(lr), chấm evaluate_model sau mỗi epoch.

    Trả về history, tối thiểu gồm train_loss theo từng epoch.
    Gate: train loss epoch 2 < epoch 1 (khi chạy MVP 2 epochs).
    """
    raise NotImplementedError("M03 (S3 Training): implement train_model")


def save_checkpoint(model, path):
    """Lưu state_dict của model xuống path (models/fashion_mnist_mlp.pt)."""
    raise NotImplementedError("M03 (S3 Training): implement save_checkpoint")


def load_checkpoint(model, path, device="cpu"):
    """Nạp state_dict từ path vào model, trả về model.

    Gate: dự đoán sau khi nạp giống hệt trước khi lưu (save_load_diff < 1e-4).
    """
    raise NotImplementedError("M03 (S3 Training): implement load_checkpoint")
