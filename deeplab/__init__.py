"""DeepLabV3 with a MobileNetV2 backbone for road-scene segmentation."""

from .classes import CLASSES, IGNORE_INDEX, NUM_CLASSES, PALETTE
from .model import build_model, load_checkpoint, save_checkpoint

__all__ = [
    "CLASSES",
    "IGNORE_INDEX",
    "NUM_CLASSES",
    "PALETTE",
    "build_model",
    "load_checkpoint",
    "save_checkpoint",
]
