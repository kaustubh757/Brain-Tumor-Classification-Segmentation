from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class BRISCSegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, image_size=256, augment=False):
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.image_size = image_size
        self.augment = augment

        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError("Image/mask count mismatch.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("L")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )
        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST,
        )

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = np.asarray(mask, dtype=np.float32)

        # BRISC masks are binary; threshold any nonzero mask pixel.
        mask = (mask > 0).astype(np.float32)

        # Per-image standardization, followed by clipping.
        mean = image.mean()
        std = image.std()
        image = (image - mean) / (std + 1e-8)
        image = np.clip(image, -5.0, 5.0)

        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image.float(), mask.float()


def make_pairs(root):
    root = Path(root)
    image_dir = root / "images"
    mask_dir = root / "masks"

    image_paths = sorted(image_dir.glob("*.jpg"))
    pairs = []

    for image_path in image_paths:
        mask_path = mask_dir / f"{image_path.stem}.png"
        if mask_path.exists():
            pairs.append((image_path, mask_path))

    if not pairs:
        raise FileNotFoundError(
            f"No image/mask pairs found in {image_dir} and {mask_dir}"
        )

    return pairs
