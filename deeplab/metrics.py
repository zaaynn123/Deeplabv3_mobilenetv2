"""Segmentation metrics from a confusion matrix."""

from __future__ import annotations

import torch

from .classes import CLASSES, IGNORE_INDEX, NUM_CLASSES


class ConfusionMatrix:
    """Accumulates a NUM_CLASSES x NUM_CLASSES confusion matrix over a whole
    split; rows are ground truth, columns are predictions. Ignored pixels are
    skipped."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        valid = target != self.ignore_index
        index = target[valid].to(torch.int64) * self.num_classes + prediction[valid].to(torch.int64)
        counts = torch.bincount(index.cpu(), minlength=self.num_classes**2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, object]:
        m = self.matrix.double()
        true_positive = m.diag()
        union = m.sum(0) + m.sum(1) - true_positive
        present = m.sum(1) > 0  # classes that appear in the ground truth
        iou = torch.where(union > 0, true_positive / union.clamp(min=1), torch.full_like(union, float("nan")))
        return {
            "mIoU": float(iou[present].mean()) if present.any() else float("nan"),
            "pixel_accuracy": float(true_positive.sum() / m.sum().clamp(min=1)),
            "per_class_iou": {name: float(iou[i]) for i, name in enumerate(CLASSES[: self.num_classes])},
        }
