"""Segment images and save colour overlays.

Example:
    python predict.py checkpoints/best.pth street.jpg more_images/ --output predictions
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from deeplab import CLASSES, PALETTE, build_model, load_checkpoint
from deeplab.data import eval_transform

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def colorize(mask: np.ndarray) -> np.ndarray:
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[: len(PALETTE)] = PALETTE
    return palette[mask]


@torch.no_grad()
def predict(model, image: Image.Image, device) -> np.ndarray:
    """Returns a class-index mask at the original image size."""
    rgb = np.asarray(image.convert("RGB"))
    tensor = eval_transform()(image=rgb)["image"].unsqueeze(0).to(device).float()
    logits = model(tensor)
    logits = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].byte().cpu().numpy()


def collect_images(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        else:
            yield path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("inputs", type=Path, nargs="+", help="image files or folders")
    p.add_argument("--output", type=Path, default=Path("predictions"))
    p.add_argument("--alpha", type=float, default=0.5, help="overlay opacity")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(encoder_weights=None).to(device).eval()
    load_checkpoint(args.checkpoint, model, device=device)
    args.output.mkdir(parents=True, exist_ok=True)

    for path in collect_images(args.inputs):
        image = Image.open(path).convert("RGB")
        mask = predict(model, image, device)
        colour = colorize(mask)
        overlay = (np.asarray(image) * (1 - args.alpha) + colour * args.alpha).astype(np.uint8)
        Image.fromarray(colour).save(args.output / f"{path.stem}_mask.png")
        Image.fromarray(overlay).save(args.output / f"{path.stem}_overlay.png")
        present = [CLASSES[i] for i in np.unique(mask) if i < len(CLASSES)]
        print(f"{path.name}: {', '.join(present)}")


if __name__ == "__main__":
    main()
