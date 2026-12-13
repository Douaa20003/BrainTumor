"""CPU-safe inference helpers."""

from __future__ import annotations

from typing import Any


def predict(model: Any, image: Any, device: str = "cpu") -> Any:
    import torch

    model = model.to(device).eval()
    with torch.inference_mode():
        logits = model(image.to(device))
        return torch.sigmoid(logits)
