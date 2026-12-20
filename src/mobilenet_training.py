
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =================================
# 1. SETTINGS
# =================================

DATASET_PATH = "dataset/raw-img"
IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001

DEVICE = torch.device("cpu")

os.makedirs("models", exist_ok=True)
os.makedirs("charts", exist_ok=True)

print("Device:", DEVICE)

# =================================
# 2. ITALIAN TO ENGLISH MAPPING
# =================================

animal_translation = {
    "cane": "Dog",
    "cavallo": "Horse",
    "elefante": "Elephant",
    "farfalla": "Butterfly",
    "gallina": "Chicken",
    "gatto": "Cat",
    "mucca": "Cow",
    "pecora": "Sheep",
    "ragno": "Spider",
    "scoiattolo": "Squirrel"
}

# =================================
# 3. DATA TRANSFORMS
# =================================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        128,
        scale=(0.75, 1.0)
    ),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(25),

    transforms.RandomPerspective(
        distortion_scale=0.2,
        p=0.3
    ),

    transforms.ColorJitter(
        brightness=0.25,
        contrast=0.25,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])
test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =================================
# 4. LOAD DATASET
# =================================

# Separate datasets keep training and testing transforms independent.
train_full_dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=train_transform
)

test_full_dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=test_transform
)

# Keep the original folder order for correct model labels.
class_names = train_full_dataset.classes

english_names = [
    animal_translation.get(name, name)
    for name in class_names
]

print("Categories:", english_names)
print("Total images:", len(train_full_dataset))

# =================================
# 5. TRAIN / TEST SPLIT
# =================================

train_size = int(0.8 * len(train_full_dataset))
test_size = len(train_full_dataset) - train_size

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(train_full_dataset),
    generator=generator
).tolist()

train_indices = indices[:train_size]
test_indices = indices[train_size:]

train_dataset = Subset(
    train_full_dataset,
    train_indices
)

test_dataset = Subset(
    test_full_dataset,
    test_indices
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# =================================
# 6. MOBILENETV2 MODEL
# =================================

print("\nLoading MobileNetV2...")

model = models.mobilenet_v2(
    weights=models.MobileNet_V2_Weights.DEFAULT
)

# Freeze pretrained feature layers.
for param in model.features.parameters():
    param.requires_grad = False

# Replace final classifier.
input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    len(class_names)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=LEARNING_RATE
)

# =================================
# 7. TRAINING
# =================================

print("\nStarting training...")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    train_accuracy = 100 * correct / total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"Loss: {total_loss / len(train_loader):.4f} "
        f"Accuracy: {train_accuracy:.2f}%"
    )

# =================================
# 8. EVALUATION
# =================================

print("\nEvaluating model...")

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print(
    "\nMobileNetV2 Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print("\nClassification Report:")

print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=english_names,
    zero_division=0
))

# =================================
# 9. CONFUSION MATRIX
# =================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=english_names
)

fig, ax = plt.subplots(figsize=(12, 10))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d",
    colorbar=True
)

plt.title("MobileNetV2 Confusion Matrix")
plt.xlabel("Predicted Animal")
plt.ylabel("Actual Animal")

plt.tight_layout()

plt.savefig(
    "charts/mobilenet_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion Matrix saved in charts folder!")

# =================================
# 10. SAVE MODEL
# =================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "english_names": english_names,
        "image_size": IMAGE_SIZE
    },
    "models/mobilenet_animal.pth"
)

print("\nMobileNetV2 model saved successfully!")
