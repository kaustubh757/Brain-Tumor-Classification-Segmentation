import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt

from dataset import BRISCSegmentationDataset, make_pairs
from models.resunet import ResUNet  # This now contains the experimental DDL model
from losses import combined_loss
from metrics import batch_metrics


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, device, scaler, training=True, use_amp=False):
    model.train(training)

    total_loss = 0.0
    totals = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, masks in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            # Mixed precision can reduce GPU memory usage on supported CUDA GPUs.
            amp_enabled = use_amp and device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=amp_enabled):
                logits = model(images)
                loss = combined_loss(logits, masks)

            if training:
                if amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item()

            m = batch_metrics(logits.detach(), masks)
            for key in totals:
                totals[key] += m[key]

    n = max(len(loader), 1)
    return total_loss / n, {k: v / n for k, v in totals.items()}


def save_curves(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "ddl_loss_curve.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_dice"], label="Train Dice")
    plt.plot(epochs, history["val_dice"], label="Validation Dice")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "ddl_dice_curve.png", dpi=150)
    plt.close()


def main(args):
    seed_everything(args.seed)

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = make_pairs(data_root / "train")
    if not pairs:
        raise RuntimeError(f"No image-mask pairs found in {data_root / 'train'}")

    image_paths = [p[0] for p in pairs]
    mask_paths = [p[1] for p in pairs]

    train_images, val_images, train_masks, val_masks = train_test_split(
        image_paths,
        mask_paths,
        test_size=args.val_fraction,
        random_state=args.seed,
        shuffle=True,
    )

    train_ds = BRISCSegmentationDataset(
        train_images, train_masks, args.image_size, augment=True
    )
    val_ds = BRISCSegmentationDataset(
        val_images, val_masks, args.image_size, augment=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model = ResUNet().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    # GradScaler is used only when mixed precision is enabled on CUDA.
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
    }

    best_dice = -1.0
    patience_counter = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss, train_m = run_epoch(
            model, train_loader, optimizer, device, scaler, training=True, use_amp=args.amp
        )
        val_loss, val_m = run_epoch(
            model, val_loader, optimizer, device, scaler, training=False, use_amp=args.amp
        )

        scheduler.step(val_m["dice"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(train_m["dice"])
        history["val_dice"].append(val_m["dice"])

        print(
            f"Train loss={train_loss:.4f} "
            f"Dice={train_m['dice']:.4f} | "
            f"Val loss={val_loss:.4f} "
            f"Dice={val_m['dice']:.4f} "
            f"IoU={val_m['iou']:.4f} "
            f"Precision={val_m['precision']:.4f} "
            f"Recall={val_m['recall']:.4f}"
        )

        if val_m["dice"] > best_dice:
            best_dice = val_m["dice"]
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": args.image_size,
                    "best_val_dice": best_dice,
                    "model_name": "DeepDeltaUNet experimental adaptation",
                },
                out_dir / "ddl_best_model.pth",
            )
            print("Saved ddl_best_model.pth")
        else:
            patience_counter += 1

        if patience_counter >= args.early_stopping:
            print("Early stopping.")
            break

    with open(out_dir / "ddl_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(history.keys())
        for row in zip(*history.values()):
            writer.writerow(row)

    save_curves(history, out_dir)
    print("\nDDL training complete.")
    print("Best validation Dice:", best_dice)
    print("Outputs saved to:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        default="dataset/brisc2025/segmentation_task",
    )
    parser.add_argument("--out-dir", default="outputs/ddl")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping", type=int, default=8)
    parser.add_argument("--amp", action="store_true",
                        help="Enable mixed precision on CUDA to reduce memory usage")

    args = parser.parse_args()
    main(args)
