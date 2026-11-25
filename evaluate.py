import argparse
from pathlib import Path
import csv
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import BRISCSegmentationDataset, make_pairs
from models.resunet import ResUNet
from losses import combined_loss
from metrics import batch_metrics


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    totals = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}

    for images, masks in tqdm(loader):
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        total_loss += combined_loss(logits, masks).item()

        m = batch_metrics(logits, masks)
        for key in totals:
            totals[key] += m[key]

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in totals.items()}


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    image_size = checkpoint.get("image_size", args.image_size)

    model = ResUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    pairs = make_pairs(Path(args.data_root) / "test")
    images = [p[0] for p in pairs]
    masks = [p[1] for p in pairs]

    ds = BRISCSegmentationDataset(
        images, masks, image_size=image_size, augment=False
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    loss, metrics = evaluate(model, loader, device)

    print("\nTEST RESULTS")
    print("Loss     :", f"{loss:.4f}")
    print("Dice     :", f"{metrics['dice']:.4f}")
    print("IoU      :", f"{metrics['iou']:.4f}")
    print("Precision:", f"{metrics['precision']:.4f}")
    print("Recall   :", f"{metrics['recall']:.4f}")

    out = Path(args.out_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["loss", loss])
        for key, value in metrics.items():
            writer.writerow([key, value])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="dataset/brisc2025/segmentation_task",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/best_model.pth",
    )
    parser.add_argument("--out-file", default="outputs/test_metrics.csv")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)

    main(parser.parse_args())
