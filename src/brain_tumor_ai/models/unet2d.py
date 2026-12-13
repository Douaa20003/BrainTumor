"""Compact configurable 2D U-Net baseline."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only without optional DL dependencies
    torch = None
    nn = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("Install the deep-learning dependencies to construct U-Net models.")


class DoubleConv2D(nn.Module if nn else object):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        _require_torch()
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module if nn else object):
    def __init__(self, in_channels: int = 4, out_channels: int = 3, base_channels: int = 16):
        _require_torch()
        super().__init__()
        b = base_channels
        self.down1, self.down2 = DoubleConv2D(in_channels, b), DoubleConv2D(b, b * 2)
        self.down3, self.bottleneck = DoubleConv2D(b * 2, b * 4), DoubleConv2D(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.conv3 = DoubleConv2D(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.conv2 = DoubleConv2D(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.conv1 = DoubleConv2D(b * 2, b)
        self.head = nn.Conv2d(b, out_channels, 1)

    @staticmethod
    def _cat(x, skip):
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((x, skip), dim=1)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.bottleneck(self.pool(x3))
        y3 = self.conv3(self._cat(self.up3(x4), x3))
        y2 = self.conv2(self._cat(self.up2(y3), x2))
        y1 = self.conv1(self._cat(self.up1(y2), x1))
        return self.head(y1)
