"""Training and evaluation loops."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn
from tqdm.auto import tqdm

from .classes import IGNORE_INDEX
from .metrics import ConfusionMatrix


def build_loss(name: str = "dice") -> nn.Module:
    """ "dice" (default) or "dice_ce" (Dice plus cross-entropy)."""
    if name == "dice":
        return smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE_INDEX)
    if name == "dice_ce":
        return DiceCrossEntropyLoss()
    raise ValueError(f"unknown loss {name!r}")


class DiceCrossEntropyLoss(nn.Module):
    """Dice loss plus cross-entropy. Dice handles class imbalance; the
    cross-entropy term gives stable gradients early in training."""

    def __init__(self, ce_weight: float = 1.0):
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE_INDEX)
        self.ce = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dice(logits, target) + self.ce_weight * self.ce(logits, target)


def train_one_epoch(model, loader, loss_fn, optimizer, device, scaler=None) -> float:
    model.train()
    total, count = 0.0, 0
    progress = tqdm(loader, desc="train", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True).float()
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            loss = loss_fn(model(images), targets)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total += loss.item() * images.size(0)
        count += images.size(0)
        progress.set_postfix(loss=f"{total / count:.4f}")
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device) -> dict[str, object]:
    model.eval()
    confusion = ConfusionMatrix()
    total, count = 0.0, 0
    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True).float()
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        total += loss_fn(logits, targets).item() * images.size(0)
        count += images.size(0)
        confusion.update(logits.argmax(1), targets)
    results = confusion.compute()
    results["loss"] = total / max(count, 1)
    return results
