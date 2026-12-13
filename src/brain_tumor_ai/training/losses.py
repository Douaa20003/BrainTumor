"""Losses for multilabel tumor-region segmentation."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


class DiceLoss(nn.Module if nn else object):
    def __init__(self, smooth: float = 1e-5):
        if nn is None:
            raise RuntimeError("PyTorch is required for training losses.")
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probabilities = torch.sigmoid(logits)
        dims = tuple(range(2, logits.ndim))
        intersection = (probabilities * targets).sum(dims)
        denominator = probabilities.sum(dims) + targets.sum(dims)
        return (1 - ((2 * intersection + self.smooth) / (denominator + self.smooth))).mean()


class DiceCrossEntropyLoss(nn.Module if nn else object):
    def __init__(self, dice_weight: float = 0.5):
        if nn is None:
            raise RuntimeError("PyTorch is required for training losses.")
        super().__init__()
        self.dice_weight = dice_weight
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        dice = self.dice(logits, targets)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets.float())
        return self.dice_weight * dice + (1 - self.dice_weight) * bce
