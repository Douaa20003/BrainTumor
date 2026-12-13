"""Atomic checkpoint save and resume helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def save_checkpoint(
    path: str | Path,
    model: Any,
    optimizer: Any | None,
    epoch: int,
    best_metric: float,
    history: dict[str, list[float]],
) -> None:
    import torch

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer else None,
            "best_metric": best_metric,
            "history": history,
        },
        temporary,
    )
    temporary.replace(destination)


def load_checkpoint(path: str | Path, model: Any, optimizer: Any | None = None) -> dict[str, Any]:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state"):
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint
