"""Kiểm tra M03 trên CPU, không cần tải FashionMNIST hay đợi M04."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation import metrics
from src.model.network import FashionMLP
from src.training.trainer import load_checkpoint, save_checkpoint, train_model, train_one_epoch


@pytest.fixture
def tiny_data():
    # Hai batch gồm 2 và 1 mẫu, cố ý cho mẫu cuối có loss lớn hơn.
    x = torch.tensor([[3., 0.], [0., 3.], [2., 0.]])
    y = torch.tensor([0, 1, 1])
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    return model, DataLoader(TensorDataset(x, y), batch_size=2)


def test_one_epoch_weights_each_sample_and_updates_parameters(tiny_data):
    model, loader = tiny_data
    model.eval()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    expected = criterion(*loader.dataset.tensors).item()
    loss = train_one_epoch(model, loader, criterion, optimizer)
    assert isinstance(loss, float) and loss == pytest.approx(expected)
    assert model.training
    original = model.weight.detach().clone()
    train_one_epoch(model, loader, criterion, torch.optim.SGD(model.parameters(), lr=0.1))
    assert not torch.equal(model.weight, original)


def test_train_model_calls_m04_each_epoch_and_restores_train_mode(tiny_data, monkeypatch):
    model, loader = tiny_data
    calls = []

    def evaluate(model, loader, device):
        calls.append((model.training, loader, device))
        model.eval()
        return {"loss": 0.25, "accuracy": 0.75}

    monkeypatch.setattr(metrics, "evaluate_model", evaluate)
    history = train_model(model, loader, loader, epochs=2)
    assert calls == [(True, loader, "cpu")] * 2
    assert history["test_loss"] == [0.25, 0.25]
    assert history["test_accuracy"] == [0.75, 0.75]
    assert history["train_loss"][1] < history["train_loss"][0]
    assert history["train_accuracy"] == pytest.approx([2 / 3, 2 / 3])


def test_train_without_test_loader(tiny_data):
    model, loader = tiny_data
    history = train_model(model, loader, epochs=1)
    assert len(history["train_loss"]) == 1
    assert history["test_loss"] == history["test_accuracy"] == []


def test_mvp_only_when_m04_is_still_a_stub(tiny_data, monkeypatch):
    model, loader = tiny_data

    def stub(*args, **kwargs):
        raise NotImplementedError("M04 (S4 Evaluation): implement evaluate_model")

    monkeypatch.setattr(metrics, "evaluate_model", stub)
    with pytest.warns(UserWarning, match="M04"):
        history = train_model(model, loader, loader, epochs=1, lr=0)
    assert history["test_accuracy"] == pytest.approx([2 / 3])
    assert history["test_loss"] == pytest.approx(history["train_loss"])
    assert not model.training

    def unexpected_error(*args, **kwargs):
        raise NotImplementedError("other error")

    monkeypatch.setattr(metrics, "evaluate_model", unexpected_error)
    with pytest.raises(NotImplementedError, match="other error"):
        train_model(model, loader, loader, epochs=1)


def test_invalid_training_inputs(tiny_data):
    model, loader = tiny_data
    with pytest.raises(ValueError, match="epoch"):
        train_model(model, loader, epochs=0)
    with pytest.raises(ValueError, match="train"):
        train_model(model, [], epochs=1)


def test_checkpoint_round_trip(tmp_path):
    model = FashionMLP().eval()
    path = tmp_path / "models" / "fashion_mnist_mlp.pt"
    images = torch.randn(4, 1, 28, 28)
    save_checkpoint(model, path)
    assert path.is_file()
    assert torch.load(path, weights_only=True).keys() == model.state_dict().keys()
    restored = load_checkpoint(FashionMLP(), path)
    assert not restored.training
    with torch.no_grad():
        assert torch.equal(model(images), restored(images))
