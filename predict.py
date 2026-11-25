import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch

from dataset import BRISCSegmentationDataset, make_pairs
from models.resunet import ResUNet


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
    model.eval()

    pairs = make_pairs(Path(args.data_root) / "test")

    random.seed(args.seed)
    selected = random.sample(
        pairs,
        min(args.num_images, len(pairs)),
    )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, (image_path, mask_path) in enumerate(selected):

        # Load original 512x512 images
        original_image = Image.open(image_path).convert("L")
        original_mask = Image.open(mask_path).convert("L")

        original_size = original_image.size

        # Prepare image using the same preprocessing as training
        ds = BRISCSegmentationDataset(
            [image_path],
            [mask_path],
            image_size=image_size,
            augment=False,
        )

        x, _ = ds[0]
        x = x.unsqueeze(0).to(device)

        # Model prediction at 256x256
        with torch.no_grad():
            logits = model(x)
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

        prediction = (probability >= args.threshold).astype(np.uint8)

        # Convert prediction to PIL and resize it back
        # to the original MRI dimensions.
        prediction_pil = Image.fromarray(
            (prediction * 255).astype(np.uint8)
        )

        prediction_pil = prediction_pil.resize(
            original_size,
            Image.Resampling.NEAREST,
        )

        prediction = np.asarray(prediction_pil) > 0

        # Ground truth at original resolution
        ground_truth = np.asarray(original_mask) > 0

        # --------------------------------------------------
        # Create visualization
        # --------------------------------------------------

        plt.figure(figsize=(15, 5))

        # MRI
        plt.subplot(1, 3, 1)
        plt.imshow(original_image, cmap="gray")
        plt.title("MRI")
        plt.axis("off")

        # Ground Truth
        plt.subplot(1, 3, 2)
        plt.imshow(ground_truth, cmap="gray")
        plt.title("Ground Truth")
        plt.axis("off")

        # Prediction overlay
        plt.subplot(1, 3, 3)
        plt.imshow(original_image, cmap="gray")

        plt.imshow(
            prediction,
            alpha=0.45,
            interpolation="nearest",
        )

        plt.title("ResUNet Prediction")
        plt.axis("off")

        plt.tight_layout()

        output_path = output_dir / f"prediction_{i + 1}.png"
        plt.savefig(output_path, dpi=150)
        plt.close()

        print("Saved:", output_path)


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

    parser.add_argument(
        "--out-dir",
        default="outputs/predictions",
    )

    parser.add_argument(
        "--num-images",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()
    main(args)