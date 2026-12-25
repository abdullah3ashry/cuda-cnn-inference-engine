"""
Phase 4 (Task 2): Train Simplified VGG-11 on CIFAR-10 in PyTorch, analytically
fuse Conv2d + BatchNorm2d into standalone Conv2d(weight, bias), and export
weights, CIFAR-10 test set, and image #0 golden intermediates for C++/CUDA.

Architecture (Simplified VGG-11, 3x32x32 -> 10 classes, 742,634 inference params):
  Stage 1 (32x32):  Conv(3->16, 3x3, p=1)   + ReLU
  Stage 2 (32->16): Conv(16->32, 3x3, p=1)  + ReLU + MaxPool(2)
  Stage 3 (16->8):  Conv(32->64, 3x3, p=1)  + ReLU + Conv(64->64, 3x3, p=1)   + ReLU + MaxPool(2)
  Stage 4 (8->4):   Conv(64->128, 3x3, p=1) + ReLU + Conv(128->128, 3x3, p=1) + ReLU + MaxPool(2)
  Stage 5 (4->2):   Conv(128->128, 3x3, p=1)+ ReLU + Conv(128->128, 3x3, p=1) + ReLU + MaxPool(2)
  Classifier:       Flatten(512) -> Linear(512->256)+ReLU -> Linear(256->128)+ReLU -> Linear(128->10)
"""

from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MAGIC_CNNW = 0x434E4E57  # "CNNW"
MAGIC_CF10 = 0x43463130  # "CF10"


class VGG11Train(nn.Module):
    """Training model with BatchNorm2d after every Conv2d for fast, stable convergence."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(64)

        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.bn6 = nn.BatchNorm2d(128)

        self.conv7 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.bn7 = nn.BatchNorm2d(128)
        self.conv8 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.bn8 = nn.BatchNorm2d(128)

        self.fc1 = nn.Linear(128 * 2 * 2, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2, 2)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(F.relu(self.bn4(self.conv4(x))), 2, 2)
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.max_pool2d(F.relu(self.bn6(self.conv6(x))), 2, 2)
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.max_pool2d(F.relu(self.bn8(self.conv8(x))), 2, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class VGG11Inference(nn.Module):
    """Pure Conv2d + ReLU + MaxPool2d + Linear inference model after Conv+BN fusion."""

    def __init__(self, trained: VGG11Train) -> None:
        super().__init__()
        trained.eval()
        self.conv1 = fuse_conv_bn_eval(trained.conv1, trained.bn1)
        self.conv2 = fuse_conv_bn_eval(trained.conv2, trained.bn2)
        self.conv3 = fuse_conv_bn_eval(trained.conv3, trained.bn3)
        self.conv4 = fuse_conv_bn_eval(trained.conv4, trained.bn4)
        self.conv5 = fuse_conv_bn_eval(trained.conv5, trained.bn5)
        self.conv6 = fuse_conv_bn_eval(trained.conv6, trained.bn6)
        self.conv7 = fuse_conv_bn_eval(trained.conv7, trained.bn7)
        self.conv8 = fuse_conv_bn_eval(trained.conv8, trained.bn8)

        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.fc1.load_state_dict(trained.fc1.state_dict())
        self.fc2.load_state_dict(trained.fc2.state_dict())
        self.fc3.load_state_dict(trained.fc3.state_dict())

    def forward_with_intermediates(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        out["input"] = x
        x = F.relu(self.conv1(x))
        out["stage1_out"] = x
        x = F.max_pool2d(F.relu(self.conv2(x)), 2, 2)
        out["stage2_pool"] = x
        x = F.max_pool2d(F.relu(self.conv4(F.relu(self.conv3(x)))), 2, 2)
        out["stage3_pool"] = x
        x = F.max_pool2d(F.relu(self.conv6(F.relu(self.conv5(x)))), 2, 2)
        out["stage4_pool"] = x
        x = F.max_pool2d(F.relu(self.conv8(F.relu(self.conv7(x)))), 2, 2)
        out["stage5_pool"] = x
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
    arr = tensor.detach().cpu().contiguous().numpy().astype("<f4")
    f.write(struct.pack("<I", arr.ndim))
    f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
    f.write(arr.tobytes())
    return arr.shape, arr.size


def export_weights(model: VGG11Inference, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    named_tensors = []
    for i in range(1, 9):
        conv = getattr(model, f"conv{i}")
        named_tensors.append((f"conv{i}.weight", conv.weight))
        named_tensors.append((f"conv{i}.bias", conv.bias))
    for i in range(1, 4):
        fc = getattr(model, f"fc{i}")
        named_tensors.append((f"fc{i}.weight", fc.weight))
        named_tensors.append((f"fc{i}.bias", fc.bias))

    total_params = 0
    with open(path, "wb") as f:
        f.write(struct.pack("<II", MAGIC_CNNW, len(named_tensors)))
        print("\nExported VGG-11 fused weights ->", path)
        print(f"{'Idx':<4} {'Name':<16} {'Shape':<20} {'Floats':>9}")
        print("-" * 54)
        for idx, (name, tensor) in enumerate(named_tensors):
            shape, count = write_tensor(f, tensor)
            total_params += count
            print(f"{idx:<4} {name:<16} {str(shape):<20} {count:>9}")
    print("-" * 54)
    print(f"Total fused parameters: {total_params} ({path.stat().st_size} bytes)")


def export_cifar10_test(test_dataset: datasets.CIFAR10, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False)
    images, labels = next(iter(loader))
    img_arr = images.contiguous().numpy().astype("<f4")
    lbl_arr = labels.contiguous().numpy().astype("<i4")
    num_images, c, h, w = img_arr.shape

    with open(path, "wb") as f:
        f.write(struct.pack("<IIIII", MAGIC_CF10, num_images, c, h, w))
        f.write(img_arr.tobytes())
        f.write(lbl_arr.tobytes())

    print(
        f"\nExported CIFAR-10 test set -> {path} "
        f"(shape={(num_images, c, h, w)}, {path.stat().st_size} bytes)"
    )


def export_golden(model: VGG11Inference, test_dataset: datasets.CIFAR10, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    img, true_label = test_dataset[0]
    x = img.unsqueeze(0)
    with torch.no_grad():
        intermediates = model.forward_with_intermediates(x)

    order = [
        "input",
        "stage1_out",
        "stage2_pool",
        "stage3_pool",
        "stage4_pool",
        "stage5_pool",
        "fc1_relu_out",
        "fc2_relu_out",
        "fc3_logits",
    ]
    with open(path, "wb") as f:
        f.write(struct.pack("<II", MAGIC_CNNW, len(order)))
        print("\nExported VGG-11 golden intermediates ->", path)
        for idx, name in enumerate(order):
            shape, count = write_tensor(f, intermediates[name])
            print(f"  [{idx}] {name:<14} shape={str(shape):<18} floats={count}")

    logits = intermediates["fc3_logits"].detach().cpu().numpy().reshape(-1)
    pred_label = int(np.argmax(logits))
    print(f"\nImage #0 -> true label: {true_label}, predicted: {pred_label}")
    print("Image #0 logits:", np.array2string(logits, precision=4, suppress_small=False))


def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)
    return 100.0 * correct / total


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(min(16, torch.get_num_threads()))

    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    weights_path = root / "weights" / "vgg11_cifar10.bin"
    cifar_bin_path = root / "data" / "cifar10_test.bin"
    golden_path = root / "data" / "vgg11_golden.bin"

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_transform = transforms.ToTensor()

    train_dataset = datasets.CIFAR10(
        root=str(raw_dir), train=True, download=False, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root=str(raw_dir), train=False, download=False, transform=test_transform
    )

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

    epochs = 8
    model = VGG11Train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-3, epochs=epochs, steps_per_epoch=len(train_loader)
    )
    criterion = nn.CrossEntropyLoss()

    t_all = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * images.size(0)

        avg_loss = running_loss / len(train_dataset)
        test_acc = evaluate(model, test_loader)
        print(
            f"Epoch {epoch}/{epochs} ({time.perf_counter() - t0:.1f}s) | "
            f"train_loss={avg_loss:.4f} | test_acc={test_acc:.2f}%"
        )
    print(f"Total training time: {time.perf_counter() - t_all:.1f}s")

    fused_model = VGG11Inference(model)
    fused_model.eval()
    model.eval()
    with torch.no_grad():
        sample_imgs, _ = next(iter(test_loader))
        diff = (model(sample_imgs) - fused_model(sample_imgs)).abs().max().item()
        print(f"Conv+BN fusion max logit diff on 256 test images: {diff:.2e}")
        assert diff < 1e-4, f"Fusion mismatch too large: {diff}"

    fused_acc = evaluate(fused_model, test_loader)
    print(f"Final fused VGG-11 CIFAR-10 test accuracy: {fused_acc:.2f}%")

    export_weights(fused_model, weights_path)
    export_cifar10_test(test_dataset, cifar_bin_path)
    export_golden(fused_model, test_dataset, golden_path)


if __name__ == "__main__":
    main()
