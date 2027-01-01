"""S2 Model — M02 (TV2, Phase 1): MLP + autograd demo."""

import torch
from torch import nn

INPUT_SIZE = 28 * 28  # mỗi ảnh xám 28x28 được trải thành 784 số


class FashionMLP(nn.Module):
    """MLP nhận ảnh (B, 1, 28, 28) và trả về logits (B, 10).

    hidden_sizes là số nơ-ron của từng lớp ẩn, ví dụ (256,) hoặc (512, 256).
    """

    def __init__(self, hidden_sizes=(256,), num_classes=10):
        super().__init__()
        layers = []
        in_features = INPUT_SIZE
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())
            in_features = hidden_size
        # Không thêm Softmax: CrossEntropyLoss đã tự xử lý logits.
        layers.append(nn.Linear(in_features, num_classes))

        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)  # (B, 1, 28, 28) -> (B, 784)
        return self.layers(x)  # (B, 784) -> (B, 10)


def count_parameters(model):
    """Đếm số tham số được huấn luyện."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def autograd_demo():
    """Tính gradient của y = sum(x^2); kết quả đúng phải là 2*x.

    Trả về (x, gradient).
    """
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x**2).sum()
    y.backward()  # tính dy/dx và lưu vào x.grad
    return x.detach(), x.grad


if __name__ == "__main__":
    torch.manual_seed(42)
    images = torch.randn(4, 1, 28, 28)

    model = FashionMLP()
    print(model)
    print("Output shape:", tuple(model(images).shape))
    print("Số tham số:", count_parameters(model))

    x, grad = autograd_demo()
    print("x =", x.tolist())
    print("gradient =", grad.tolist())
    print("gradient == 2*x:", torch.equal(grad, 2 * x))
