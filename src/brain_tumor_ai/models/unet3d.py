"""Compact configurable 3D U-Net for patch-based training."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


class UNet3D(nn.Module if nn else object):
    def __init__(self, in_channels: int = 4, out_channels: int = 3, base_channels: int = 8):
        if nn is None:
            raise RuntimeError("Install the deep-learning dependencies to construct U-Net models.")
        super().__init__()
        b = base_channels
        self.enc1 = nn.Sequential(nn.Conv3d(in_channels, b, 3, padding=1), nn.InstanceNorm3d(b), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv3d(b, b * 2, 3, padding=1), nn.InstanceNorm3d(b * 2), nn.ReLU())
        self.mid = nn.Sequential(nn.Conv3d(b * 2, b * 4, 3, padding=1), nn.InstanceNorm3d(b * 4), nn.ReLU())
        self.pool = nn.MaxPool3d(2)
        self.up2 = nn.ConvTranspose3d(b * 4, b * 2, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv3d(b * 4, b * 2, 3, padding=1), nn.InstanceNorm3d(b * 2), nn.ReLU())
        self.up1 = nn.ConvTranspose3d(b * 2, b, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv3d(b * 2, b, 3, padding=1), nn.InstanceNorm3d(b), nn.ReLU())
        self.head = nn.Conv3d(b, out_channels, 1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        mid = self.mid(self.pool(x2))
        y2 = self.dec2(torch.cat((self.up2(mid), x2), dim=1))
        y1 = self.dec1(torch.cat((self.up1(y2), x1), dim=1))
        return self.head(y1)
