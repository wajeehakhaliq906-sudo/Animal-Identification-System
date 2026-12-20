
import os
import cv2
import numpy as np
import joblib

from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dataset path
DATASET_PATH = "dataset/raw-img"

# Image size
IMAGE_SIZE = (128, 128)

# HOG feature extractor
def extract_features(image):
    image = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features



print("Loading animal images...")
# Load dataset
X = []
y = []


class_names = []

# Italian to English animal names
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

folder_names = sorted([
    name for name in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, name))
])

class_names = [
    animal_translation.get(name, name)
    for name in folder_names
]

for label, animal in enumerate(folder_names):

    animal_path = os.path.join(DATASET_PATH, animal)

    for filename in os.listdir(animal_path):

        image_path = os.path.join(animal_path, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        features = extract_features(image)

        X.append(features)
        y.append(label)

print("Images loaded:", len(X))
print("Animal categories:", class_names)

# Convert to arrays
X = np.array(X)
y = np.array(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

# Train SVM model
print("Training SVM model...")

model = SVC(kernel="linear", C=1)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names,
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "class_names": class_names
    },
    "models/animal_model.pkl"
)

print("\nModel saved successfully!")
