import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import BRISCSegmentationDataset, make_pairs
from models.resunet import ResUNet
from losses import combined_loss
from metrics import batch_metrics


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    test_pairs = make_pairs(Path(args.data_root) / "test")
    if not test_pairs:
        raise RuntimeError(f"No test image-mask pairs found under {Path(args.data_root) / 'test'}")

    images = [p[0] for p in test_pairs]
    masks = [p[1] for p in test_pairs]

    test_ds = BRISCSegmentationDataset(images, masks, args.image_size, augment=False)
    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = ResUNet().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_loss = 0.0
    totals = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Testing"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = combined_loss(logits, y)
            m = batch_metrics(logits, y)

            total_loss += loss.item()
            for key in totals:
                totals[key] += m[key]

    n = max(len(loader), 1)
    results = {"loss": total_loss / n, **{k: v / n for k, v in totals.items()}}

    print("\n========== DDL TEST RESULTS ==========")
    print("Test images:", len(test_ds))
    for key, value in results.items():
        print(f"{key.capitalize():<10}: {value:.4f}")

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "ddl_test_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in results.items():
            writer.writerow([key, value])

    print("Saved:", out_path / "ddl_test_results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="dataset/brisc2025/segmentation_task")
    parser.add_argument("--checkpoint", default="outputs/ddl/ddl_best_model.pth")
    parser.add_argument("--out-dir", default="outputs/ddl")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    evaluate(args)
