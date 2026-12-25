"""
Phase 1: Train LeNet-5 on MNIST in PyTorch and export weights, test set, and
layer-by-layer golden reference tensors in a simple contiguous binary format
for C++ and CUDA inference.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MAGIC_CNNW = 0x434E4E57  # "CNNW"
MAGIC_MNST = 0x4D4E5354  # "MNST"


def select_device() -> torch.device:
    """Select CUDA if a tiny test kernel succeeds on this GPU, else fall back to CPU."""
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda") + 1.0
            torch.cuda.synchronize()
            return torch.device("cuda")
        except Exception as exc:
            print(f"[Info] CUDA detected but kernel test failed ({exc}); falling back to CPU.")
    return torch.device("cpu")


class LeNet5(nn.Module):
    """
    Standard LeNet-5 adapted for 28x28 MNIST with ReLU + MaxPool2d (61,706 params):
      conv1: 1 -> 6,  5x5, stride=1, pad=2  => (N, 6, 28, 28)
      pool1: 2x2 max pool, stride=2         => (N, 6, 14, 14)
      conv2: 6 -> 16, 5x5, stride=1, pad=0  => (N, 16, 10, 10)
      pool2: 2x2 max pool, stride=2         => (N, 16, 5, 5)
      fc1:   400 -> 120 + ReLU
      fc2:   120 -> 84  + ReLU
      fc3:   84  -> 10  (raw logits)
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward_with_intermediates(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass and return every intermediate tensor in execution order."""
        out: dict[str, torch.Tensor] = {}
        out["input"] = x
        x = self.conv1(x)
        out["conv1_out"] = x
        x = F.relu(x)
        out["relu1_out"] = x
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        out["pool1_out"] = x

        x = self.conv2(x)
        out["conv2_out"] = x
        x = F.relu(x)
        out["relu2_out"] = x
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        out["pool2_out"] = x

        # Flatten in contiguous NCHW order: ((n * C + c) * H + h) * W + w
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        out["fc1_relu_out"] = x
        x = F.relu(self.fc2(x))
        out["fc2_relu_out"] = x
        x = self.fc3(x)
        out["fc3_logits"] = x
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_intermediates(x)["fc3_logits"]


def write_tensor(f, tensor: torch.Tensor) -> tuple[tuple[int, ...], int]:
    """Write [uint32 ndim][uint32 shape...][float32 contiguous NCHW data] in little-endian."""
    arr = tensor.detach().cpu().contiguous().numpy().astype("<f4")
    f.write(struct.pack("<I", arr.ndim))
    f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
    f.write(arr.tobytes())
    return arr.shape, arr.size


def export_weights(model: LeNet5, path: Path) -> None:
    """Export all 10 LeNet-5 parameter tensors in exact forward-layer order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    named_tensors = [
        ("conv1.weight", model.conv1.weight),
        ("conv1.bias", model.conv1.bias),
        ("conv2.weight", model.conv2.weight),
        ("conv2.bias", model.conv2.bias),
        ("fc1.weight", model.fc1.weight),
        ("fc1.bias", model.fc1.bias),
        ("fc2.weight", model.fc2.weight),
        ("fc2.bias", model.fc2.bias),
        ("fc3.weight", model.fc3.weight),
        ("fc3.bias", model.fc3.bias),
    ]

    total_params = 0
    with open(path, "wb") as f:
        f.write(struct.pack("<II", MAGIC_CNNW, len(named_tensors)))
        print("\nExported weights ->", path)
        print(f"{'Idx':<4} {'Name':<16} {'Shape':<18} {'Floats':>8}")
        print("-" * 50)
        for idx, (name, tensor) in enumerate(named_tensors):
            shape, count = write_tensor(f, tensor)
            total_params += count
            print(f"{idx:<4} {name:<16} {str(shape):<18} {count:>8}")
    print("-" * 50)
    print(f"Total parameters: {total_params} ({path.stat().st_size} bytes)")


def export_mnist_test(test_dataset: datasets.MNIST, path: Path) -> None:
    """Export all 10,000 MNIST test images [0.0, 1.0] and int32 labels as MNST binary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False)
    images, labels = next(iter(loader))

    img_arr = images.contiguous().numpy().astype("<f4")
    lbl_arr = labels.contiguous().numpy().astype("<i4")
    num_images, c, h, w = img_arr.shape

    with open(path, "wb") as f:
        f.write(struct.pack("<IIIII", MAGIC_MNST, num_images, c, h, w))
        f.write(img_arr.tobytes())
        f.write(lbl_arr.tobytes())

    print(
        f"\nExported MNIST test set -> {path} "
        f"(shape={(num_images, c, h, w)}, {path.stat().st_size} bytes)"
    )


def export_golden(model: LeNet5, test_dataset: datasets.MNIST, path: Path, device: torch.device) -> None:
    """Run test image #0 and export all 10 intermediate tensors for C++/CUDA layer validation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    img, true_label = test_dataset[0]
    x = img.unsqueeze(0).to(device)  # (1, 1, 28, 28)
    with torch.no_grad():
        intermediates = model.forward_with_intermediates(x)

    order = [
        "input",
        "conv1_out",
        "relu1_out",
        "pool1_out",
        "conv2_out",
        "relu2_out",
        "pool2_out",
        "fc1_relu_out",
        "fc2_relu_out",
        "fc3_logits",
    ]

    with open(path, "wb") as f:
        f.write(struct.pack("<II", MAGIC_CNNW, len(order)))
        print("\nExported golden intermediates ->", path)
        for idx, name in enumerate(order):
            shape, count = write_tensor(f, intermediates[name])
            print(f"  [{idx}] {name:<14} shape={str(shape):<16} floats={count}")

    logits = intermediates["fc3_logits"].detach().cpu().numpy().reshape(-1)
    pred_label = int(np.argmax(logits))
    print(f"\nImage #0 -> true label: {true_label}, predicted: {pred_label}")
    print("Image #0 logits:", np.array2string(logits, precision=4, suppress_small=False))


def evaluate(model: LeNet5, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)
    return 100.0 * correct / total


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    weights_path = root / "weights" / "lenet5.bin"
    mnist_bin_path = root / "data" / "mnist_test.bin"
    golden_path = root / "data" / "lenet5_golden.bin"

    device = select_device()
    print(f"Using device: {device}")

    # Raw [0.0, 1.0] pixels (no mean/std normalization) for intuitive C++ inspection
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root=str(raw_dir), train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=str(raw_dir), train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = LeNet5().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 5
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        avg_loss = running_loss / len(train_dataset)
        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | test_acc={test_acc:.2f}%")

    export_weights(model, weights_path)
    export_mnist_test(test_dataset, mnist_bin_path)
    export_golden(model, test_dataset, golden_path, device)


if __name__ == "__main__":
    main()
