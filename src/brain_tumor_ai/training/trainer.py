"""Small reusable trainer; it never starts training on import."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class TrainerConfig:
    epochs: int = 1
    device: str = "cpu"
    gradient_accumulation_steps: int = 1
    mixed_precision: bool = True


class Trainer:
    def __init__(self, model: Any, optimizer: Any, loss_fn: Any, config: TrainerConfig):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.config = config

    def fit(self, train_loader: Any, validation_loader: Any | None = None) -> dict[str, list[float]]:
        import torch

        device = torch.device(self.config.device)
        self.model.to(device)
        scaler = torch.amp.GradScaler("cuda", enabled=self.config.mixed_precision and device.type == "cuda")
        history: dict[str, list[float]] = {"train_loss": [], "validation_loss": []}
        for _epoch in range(self.config.epochs):
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            losses = []
            for step, (images, targets) in enumerate(train_loader):
                with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                    loss = self.loss_fn(self.model(images.to(device)), targets.to(device))
                scaler.scale(loss / self.config.gradient_accumulation_steps).backward()
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach().cpu()))
            history["train_loss"].append(sum(losses) / max(len(losses), 1))
            if validation_loader is not None:
                history["validation_loss"].append(self._evaluate(validation_loader, device))
        return history

    def _evaluate(self, loader: Any, device: Any) -> float:
        import torch

        self.model.eval()
        losses = []
        with torch.inference_mode():
            for images, targets in loader:
                losses.append(float(self.loss_fn(self.model(images.to(device)), targets.to(device))))
        return sum(losses) / max(len(losses), 1)
