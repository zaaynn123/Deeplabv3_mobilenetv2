"""Evaluate a checkpoint on the validation split and print per-class IoU.

Example:
    python evaluate.py checkpoints/best.pth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from deeplab import build_model, load_checkpoint
from deeplab.data import SegmentationDataset, eval_transform, load_split
from deeplab.engine import build_loss, evaluate


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--limit", type=int, default=None, help="use only the first N validation images")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--json", type=Path, default=None, help="also write the results to this file")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(encoder_weights=None).to(device)
    load_checkpoint(args.checkpoint, model, device=device)

    data = SegmentationDataset(load_split("val", args.limit), eval_transform())
    loader = DataLoader(data, batch_size=2, num_workers=args.workers)
    results = evaluate(model, loader, build_loss("dice"), device)

    print(f"validation images: {len(data)}")
    print(f"mIoU:           {results['mIoU']:.4f}")
    print(f"pixel accuracy: {results['pixel_accuracy']:.4f}")
    print("per-class IoU:")
    for name, iou in results["per_class_iou"].items():
        print(f"  {name:<11} {iou:.4f}")

    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
