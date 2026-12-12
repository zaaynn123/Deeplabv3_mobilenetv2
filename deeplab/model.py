"""Model construction and checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import torch

from .classes import CLASSES, NUM_CLASSES


def build_model(encoder_weights: str | None = "imagenet") -> torch.nn.Module:
    """DeepLabV3 with a MobileNetV2 encoder. Outputs raw logits of shape
    (N, NUM_CLASSES, H, W)."""
    return smp.DeepLabV3(
        encoder_name="mobilenet_v2",
        encoder_weights=encoder_weights,
        classes=NUM_CLASSES,
        activation=None,
    )


def save_checkpoint(path: str | Path, model, optimizer=None, scheduler=None, **extra: Any) -> None:
    """Saves weights (state dicts, not pickled objects) plus training state
    so a run can be resumed in a new session."""
    state: dict[str, Any] = {"model": model.state_dict(), "classes": list(CLASSES), **extra}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # never leave a half-written checkpoint


def load_checkpoint(path: str | Path, model, optimizer=None, scheduler=None, device="cpu") -> dict[str, Any]:
    """Loads weights into `model` (and optimizer/scheduler state if given).
    Returns the whole checkpoint dict."""
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("classes", list(CLASSES)) != list(CLASSES):
        raise ValueError(f"{path} was trained with classes {state['classes']}")
    model.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    return state
