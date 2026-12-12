"""Train DeepLabV3-MobileNetV2 on the 11-class Cityscapes dataset.

Examples:
    python train.py --epochs 40                     # full training run
    python train.py --epochs 40 --resume checkpoints/last.pth   # continue in a new session
    python train.py --epochs 1 --train-limit 32 --val-limit 8   # quick check
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from deeplab import build_model, load_checkpoint, save_checkpoint
from deeplab.data import SegmentationDataset, eval_transform, load_split, train_transform
from deeplab.engine import build_loss, evaluate, train_one_epoch


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=40, help="total number of epochs (including resumed ones)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--loss", choices=["dice", "dice_ce"], default="dice")
    p.add_argument("--crop", type=int, default=512, help="training crop size in pixels")
    p.add_argument("--train-limit", type=int, default=None, help="use only the first N training images")
    p.add_argument("--val-limit", type=int, default=None, help="use only the first N validation images")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path, default=Path("checkpoints"))
    p.add_argument("--resume", type=Path, default=None, help="checkpoint to continue from")
    p.add_argument("--no-pretrained", action="store_true", help="do not load ImageNet encoder weights")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv=None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_set = SegmentationDataset(load_split("train", args.train_limit), train_transform(crop=args.crop))
    val_set = SegmentationDataset(load_split("val", args.val_limit), eval_transform())
    print(f"train images: {len(train_set)}, validation images: {len(val_set)}")
    loader_args = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, batch_size=2, shuffle=False, **loader_args)

    # Build the model first, then the optimizer from *its* parameters.
    model = build_model(None if args.no_pretrained else "imagenet").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    loss_fn = build_loss(args.loss)

    start_epoch, best_miou = 0, 0.0
    if args.resume is not None:
        # Loads into the existing model and optimizer, so training continues
        # on the same parameters the optimizer updates.
        state = load_checkpoint(args.resume, model, optimizer, scheduler, device=device)
        start_epoch = state.get("epoch", 0)
        best_miou = state.get("best_miou", 0.0)
        print(f"resumed from {args.resume} at epoch {start_epoch} (best mIoU {best_miou:.4f})")

    history_path = args.output / "history.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scaler)
        results = evaluate(model, val_loader, loss_fn, device)
        scheduler.step()

        miou = results["mIoU"]
        print(
            f"epoch {epoch + 1}/{args.epochs}  train loss {train_loss:.4f}  "
            f"val loss {results['loss']:.4f}  val mIoU {miou:.4f}  pixel acc {results['pixel_accuracy']:.4f}"
        )
        with history_path.open("a") as f:
            f.write(json.dumps({"epoch": epoch + 1, "train_loss": train_loss, **results}) + "\n")

        if miou > best_miou:
            best_miou = miou
            save_checkpoint(args.output / "best.pth", model, epoch=epoch + 1, best_miou=best_miou)
            print(f"  new best mIoU, saved {args.output / 'best.pth'}")
        save_checkpoint(
            args.output / "last.pth", model, optimizer, scheduler, epoch=epoch + 1, best_miou=best_miou
        )

    print(f"done, best validation mIoU {best_miou:.4f}")


if __name__ == "__main__":
    main()
