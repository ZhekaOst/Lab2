"""Архітектури нейронних мереж: власна ScratchCNN та претренований ResNet-18."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class _ResidualDownBlock(nn.Module):
    """Залишковий блок зі зниженням роздільності (stride=2) і 1x1 projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.conv_path = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv_path(x) + self.shortcut(x))


class ScratchCNN(nn.Module):
    """Компактна 4-стадійна Residual CNN (32 -> 64 -> 128 -> 256) з ConcatPool з нуля."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.3) -> None:
        super().__init__()
        # Stem: 128x128 -> 64x64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = _ResidualDownBlock(32, 64, stride=2)    # 64x64 -> 32x32
        self.stage2 = _ResidualDownBlock(64, 128, stride=2)   # 32x32 -> 16x16
        self.stage3 = _ResidualDownBlock(128, 256, stride=2)  # 16x16 -> 8x8

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        pooled = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        return self.head(pooled)


def build_resnet18(num_classes: int = 6, dropout: float = 0.3) -> nn.Module:
    """Завантажує ImageNet-претреновану ResNet-18 і замінює класифікаційну голову."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_resnet_backbone(model: nn.Module) -> None:
    """Заморожує весь backbone ResNet-18, залишаючи навчатися лише класифікаційну голову fc."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")


def unfreeze_resnet_top_blocks(model: nn.Module) -> None:
    """Розморожує верхні блоки (layer3, layer4, fc) для тонкого донавчання."""
    trainable_prefixes = ("layer3.", "layer4.", "fc.")
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(trainable_prefixes)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Підраховує загальну кількість і кількість навчаних параметрів моделі."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
