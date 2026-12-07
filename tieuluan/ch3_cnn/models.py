"""Các kiến trúc mạng của Chương 3 (PyTorch, và một bản Keras cho Fashion-MNIST).

Nói đơn giản:
- `SmallCNN`  : CNN tí hon (9 nghìn tham số) cho Fashion-MNIST, giống hệt bản NumPy và bản Keras.
- `MLP`       : mạng kết nối đầy đủ, coi ảnh là một vector 784 số, để so sánh với CNN.
- `ShallowCNN`: CNN nông 2 lớp tích chập cho CIFAR-10 (kiểu LeNet/AlexNet thu nhỏ).
- `VGGStyle`  : CNN sâu hơn kiểu VGG (6 lớp tích chập 3×3) có BatchNorm và Dropout.
- `ResNetSmall`: ResNet nhỏ cho ảnh 32×32 (khối dư có đường tắt), theo He và cộng sự (2016).
- `resnet18_transfer`: ResNet-18 đã học trên ImageNet, thay lớp cuối để học lại trên ảnh y tế.
"""

from __future__ import annotations

import torch
from torch import nn


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------------------------------ Fashion-MNIST
class SmallCNN(nn.Module):
    """Conv(1→8) – ReLU – Pool – Conv(8→16) – ReLU – Pool – Dense(784→10); kernel 3×3, padding 1."""

    def __init__(self, c_in: int = 1, n_classes: int = 10, width: int = 8, size: int = 28):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(c_in, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.fc = nn.Linear(2 * width * (size // 4) ** 2, n_classes)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))

    def load_numpy(self, w: dict) -> "SmallCNN":
        """Chép trọng số từ bản NumPy (cùng điểm xuất phát để so sánh công bằng)."""
        with torch.no_grad():
            self.features[0].weight.copy_(torch.from_numpy(w["conv1.W"]))
            self.features[0].bias.copy_(torch.from_numpy(w["conv1.b"]))
            self.features[3].weight.copy_(torch.from_numpy(w["conv2.W"]))
            self.features[3].bias.copy_(torch.from_numpy(w["conv2.b"]))
            self.fc.weight.copy_(torch.from_numpy(w["fc.W"].T.copy()))
            self.fc.bias.copy_(torch.from_numpy(w["fc.b"]))
        return self


class MLP(nn.Module):
    """Mạng kết nối đầy đủ: làm phẳng ảnh thành vector rồi qua các lớp ẩn ReLU."""

    def __init__(self, d_in: int = 784, hidden: tuple[int, ...] = (128,), n_classes: int = 10):
        super().__init__()
        layers, d = [nn.Flatten()], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, n_classes))

    def forward(self, x):
        return self.net(x)


def keras_small_cnn(w: dict | None = None):
    """Cùng kiến trúc SmallCNN viết bằng Keras (dữ liệu dạng NHWC). Nếu có `w` thì chép trọng số từ NumPy."""
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(8, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
        layers.Conv2D(16, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
        layers.Flatten(), layers.Dense(10)])
    if w is not None:
        # NumPy: (F, C, k, k) -> Keras: (k, k, C, F); lớp Dense: thứ tự làm phẳng (C, H, W) -> (H, W, C)
        fc = w["fc.W"].reshape(16, 7, 7, 10).transpose(1, 2, 0, 3).reshape(784, 10)
        model.set_weights([w["conv1.W"].transpose(2, 3, 1, 0), w["conv1.b"], w["conv2.W"].transpose(2, 3, 1, 0),
                           w["conv2.b"], fc, w["fc.b"]])
    return model


# -------------------------------------------------------------------------------------------------- CIFAR-10
def conv_bn(c_in: int, c_out: int) -> nn.Sequential:
    """Conv 3×3 – BatchNorm – ReLU: khối cơ bản của các mạng hiện đại."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class ShallowCNN(nn.Module):
    """CNN nông: 2 lớp tích chập 5×5 + 2 lớp kết nối đầy đủ, không BatchNorm, không Dropout."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class VGGStyle(nn.Module):
    """Ba khối [Conv-BN-ReLU ×2 → MaxPool → Dropout], độ rộng w–2w–4w, cuối là gộp trung bình toàn cục + Dense."""

    def __init__(self, n_classes: int = 10, width: int = 32, dropout: float = 0.2):
        super().__init__()
        w = width
        self.block1 = nn.Sequential(conv_bn(3, w), conv_bn(w, w), nn.MaxPool2d(2), nn.Dropout(dropout))
        self.block2 = nn.Sequential(conv_bn(w, 2 * w), conv_bn(2 * w, 2 * w), nn.MaxPool2d(2), nn.Dropout(dropout))
        self.block3 = nn.Sequential(conv_bn(2 * w, 4 * w), conv_bn(4 * w, 4 * w))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(2 * dropout), nn.Linear(4 * w, n_classes))

    def forward(self, x):
        return self.head(self.block3(self.block2(self.block1(x))))


class BasicBlock(nn.Module):
    """Khối dư: y = ReLU(F(x) + x). Đường tắt giúp gradient đi thẳng về các lớp đầu nên mạng sâu vẫn học được."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.shortcut = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(x) + self.shortcut(x))


class ResNetSmall(nn.Module):
    """ResNet cho ảnh 32×32: lớp đầu Conv 3×3, ba tầng (w, 2w, 4w), mỗi tầng `n` khối dư; tổng 6n + 2 lớp."""

    def __init__(self, n_classes: int = 10, width: int = 16, n: int = 2):
        super().__init__()
        w = width
        self.stem = conv_bn(3, w)
        self.block1 = nn.Sequential(*[BasicBlock(w, w) for _ in range(n)])
        self.block2 = nn.Sequential(BasicBlock(w, 2 * w, 2), *[BasicBlock(2 * w, 2 * w) for _ in range(n - 1)])
        self.block3 = nn.Sequential(BasicBlock(2 * w, 4 * w, 2), *[BasicBlock(4 * w, 4 * w) for _ in range(n - 1)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, n_classes))

    def forward(self, x):
        return self.head(self.block3(self.block2(self.block1(self.stem(x)))))


# -------------------------------------------------------------------------------------------------- MedMNIST
def resnet18_transfer(n_classes: int, pretrained: bool = True) -> nn.Module:
    """ResNet-18 của torchvision. pretrained=True: dùng trọng số ImageNet rồi thay lớp phân loại cuối (học chuyển giao)."""
    import torchvision

    model = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model

