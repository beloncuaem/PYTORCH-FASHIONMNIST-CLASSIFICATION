"""S2 Model — M02 (TV2, Phase 1): MLP + autograd demo."""


class FashionMLP:
    """MLP nhận (B, 1, 28, 28), tự flatten, trả logits (B, 10).

    TV2 implement: kế thừa torch.nn.Module;
    __init__(hidden_sizes=(256,), num_classes=10) gồm các Linear + ReLU,
    lớp cuối KHÔNG có Softmax (CrossEntropyLoss tự softmax).
    Gate: input (4, 1, 28, 28) -> output (4, 10); đúng 203.530 tham số
    với hidden_sizes mặc định.
    """

    def __init__(self, hidden_sizes=(256,), num_classes=10):
        raise NotImplementedError("M02 (S2 Model): implement FashionMLP.__init__")

    def forward(self, x):
        raise NotImplementedError("M02 (S2 Model): implement FashionMLP.forward")


def autograd_demo():
    """Demo autograd: biến requires_grad=True, gọi backward() -> gradient đúng 2*x."""
    raise NotImplementedError("M02 (S2 Model): implement autograd_demo")
