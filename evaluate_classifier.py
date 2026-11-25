
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Configuration
DATA_DIR = "dataset/brisc2025/classification_task"
CHECKPOINT = "outputs/best_classifier.pth"
BATCH_SIZE = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load trained model checkpoint
checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True
)

class_names = checkpoint["class_names"]
image_size = checkpoint["image_size"]

# Test image preprocessing
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load test dataset
test_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "test"),
    transform=transform
)

if test_dataset.classes != class_names:
    raise ValueError("Test class order does not match checkpoint!")

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Rebuild ResNet18
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# Predictions
all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

# Metrics
accuracy = accuracy_score(all_labels, all_predictions)

print("\n========== CLASSIFICATION TEST RESULTS ==========")
print(f"Test images: {len(test_dataset)}")
print(f"Test accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    digits=4
))

# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Brain Tumor Classification - Confusion Matrix")
plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/classification_confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved to outputs/classification_confusion_matrix.png")
