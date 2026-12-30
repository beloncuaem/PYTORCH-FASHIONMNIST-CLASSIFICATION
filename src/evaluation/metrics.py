"""S4 Evaluation — M04 (TV4, Phase 1): dùng chung cho cả nhóm."""


def evaluate_model(model, loader, device="cpu"):
    """Chấm model trên loader bằng model.eval() + torch.no_grad().

    Trả về {"loss": float, "accuracy": float}. Chạy 2 lần cho cùng kết quả.
    Gate cả nhóm: test accuracy >= 85% (model train 10 epochs).
    """
    raise NotImplementedError("M04 (S4 Evaluation): implement evaluate_model")


def per_class_accuracy(model, loader, device="cpu"):
    """Trả về accuracy từng class: list[float] độ dài 10, đúng thứ tự CLASS_NAMES."""
    raise NotImplementedError("M04 (S4 Evaluation): implement per_class_accuracy")


def confusion_matrix(model, loader, device="cpu"):
    """Trả về ma trận nhầm lẫn 10x10 (tensor số nguyên).

    Hàng = nhãn thật, cột = nhãn dự đoán, tự đếm bằng torch/vòng lặp.
    """
    raise NotImplementedError("M04 (S4 Evaluation): implement confusion_matrix")


def predict_samples(model, loader, n=32, device="cpu"):
    """Lấy n ảnh đầu: trả về (images, labels, predictions) để vẽ predicted vs actual."""
    raise NotImplementedError("M04 (S4 Evaluation): implement predict_samples")
