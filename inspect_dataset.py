from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path("dataset/brisc2025/segmentation_task")
train_images = ROOT / "train" / "images"
train_masks = ROOT / "train" / "masks"
test_images = ROOT / "test" / "images"
test_masks = ROOT / "test" / "masks"

for name, p in [
    ("train images", train_images),
    ("train masks", train_masks),
    ("test images", test_images),
    ("test masks", test_masks),
]:
    print(f"{name}: {p} -> {'OK' if p.exists() else 'MISSING'}")

images = sorted(train_images.glob("*.jpg"))
masks = sorted(train_masks.glob("*.png"))

print("\nTrain images:", len(images))
print("Train masks :", len(masks))

if not images:
    raise FileNotFoundError("No JPG images found. Check dataset path.")

image_path = images[0]
mask_path = train_masks / f"{image_path.stem}.png"

print("\nExample image:", image_path.name)
print("Example mask :", mask_path.name)
print("Mask exists :", mask_path.exists())

img = Image.open(image_path).convert("L")
mask = Image.open(mask_path).convert("L")

print("Image size:", img.size)
print("Mask size :", mask.size)
print("Image mode:", img.mode)
print("Mask mode :", mask.mode)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("MRI")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title("Tumor mask")
plt.axis("off")

plt.tight_layout()
plt.show()
