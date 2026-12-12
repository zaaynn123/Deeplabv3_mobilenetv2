"""Dataset loading, label conversion and augmentation."""

from __future__ import annotations

from collections.abc import Sequence

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from .classes import IGNORE_INDEX, LABEL_OFFSET, NUM_CLASSES

DATASET_ID = "Arham-Imran/cityscape_11_classes"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def convert_label(label: np.ndarray) -> np.ndarray:
    """Maps dataset labels (0 = unlabelled, 1-11 = classes) to training
    labels (0-10 = classes, IGNORE_INDEX = unlabelled or out of range)."""
    label = np.asarray(label).astype(np.int64)
    out = label - LABEL_OFFSET
    out[(out < 0) | (out >= NUM_CLASSES)] = IGNORE_INDEX
    return out.astype(np.uint8)


def train_transform(base_size: Sequence[int] = (512, 1024), crop: int = 512) -> A.Compose:
    """Half-resolution base, random scale 0.5-2x, random crop, flip and
    photometric changes."""
    height, width = base_size
    return A.Compose(
        [
            A.Resize(height, width),
            A.RandomScale(scale_limit=(-0.5, 1.0), p=1.0),
            A.PadIfNeeded(crop, crop, border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=IGNORE_INDEX),
            A.RandomCrop(crop, crop),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02, p=0.8),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=(3, 5))], p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def eval_transform(base_size: Sequence[int] = (512, 1024)) -> A.Compose:
    """Whole image at half resolution; keeps the 2:1 aspect ratio."""
    height, width = base_size
    return A.Compose(
        [
            A.Resize(height, width),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class SegmentationDataset(Dataset):
    """Wraps a Hugging Face split (or any sequence of {"image", "label"}
    records). Images are decoded one at a time, so the full 8 GB dataset
    never has to fit in memory."""

    def __init__(self, records, transform: A.Compose | None = None):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = np.asarray(record["image"].convert("RGB"))
        label = convert_label(np.asarray(record["label"]))
        if self.transform is not None:
            out = self.transform(image=image, mask=label)
            image, label = out["image"], out["mask"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1)
            label = torch.from_numpy(label)
        return image, torch.as_tensor(label, dtype=torch.long)


def load_split(split: str, limit: int | None = None, start: int = 0):
    """Loads one split from the Hugging Face Hub. `start`/`limit` select a
    subset, e.g. for a quick run."""
    from datasets import load_dataset

    data = load_dataset(DATASET_ID, split=split)
    end = len(data) if limit is None else min(len(data), start + limit)
    if start or end != len(data):
        data = data.select(range(start, end))
    return data
