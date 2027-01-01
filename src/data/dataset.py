"""S1 Data — M01 (Quý Phan, Phase 1): tải FashionMNIST, tạo DataLoader."""

# Import torch trong hàm: module vẫn import được (CLASS_NAMES) khi chưa cài torch.

# Thứ tự nhãn FashionMNIST trong torchvision — dùng chung cho cả nhóm.
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def get_dataloaders(batch_size=64, seed=42, root="data", num_workers=0):
    """Tải FashionMNIST và trả về (train_loader, test_loader).

    - transform: Compose([ToTensor(), Normalize((0.5,), (0.5,))])
    - Train 60.000 mẫu (shuffle, generator theo seed), test 10.000 mẫu.
    - Gate: batch đầu có ảnh shape (batch_size, 1, 28, 28), nhãn (batch_size,),
      giá trị ảnh trong [-1, 1].
    """
    import torch
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.FashionMNIST(
        root=root,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=root,
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader
