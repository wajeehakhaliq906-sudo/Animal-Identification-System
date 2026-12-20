
import os
import cv2
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


# =====================================
# 1. SETTINGS
# =====================================

DATASET_PATH = "dataset/raw-img"
IMAGE_SIZE = (128, 128)
RANDOM_STATE = 42

# =====================================
# 2. HOG FEATURE EXTRACTION
# =====================================

def extract_features(image):

    image = cv2.resize(image, IMAGE_SIZE)

    # HOG features
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # Color histogram features
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    color_features = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    color_features = cv2.normalize(
        color_features,
        color_features
    ).flatten()

    # Combine both features
    combined_features = np.concatenate([
        hog_features,
        color_features
    ])

    return combined_features.astype(np.float32)


# =====================================
# 3. LOAD DATASET
# =====================================

X = []
y = []

class_names = sorted([
    name for name in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, name))
])

print("Loading animal images...")

for label, animal in enumerate(class_names):

    animal_path = os.path.join(DATASET_PATH, animal)

    for filename in os.listdir(animal_path):

        image_path = os.path.join(animal_path, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        features = extract_features(image)

        X.append(features)
        y.append(label)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

print("Images loaded:", len(X))
print("Categories:", class_names)
print("Feature shape:", X.shape)


# =====================================
# 4. TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# =====================================
# 5. DEFINE MODELS
# =====================================

models = {

    "SVM": LinearSVC(
        C=1,
        max_iter=5000,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=500,
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
}


# =====================================
# 6. TRAIN AND COMPARE
# =====================================

results = []
trained_models = {}

os.makedirs("models", exist_ok=True)
os.makedirs("charts", exist_ok=True)

for name, model in models.items():

    print("\n" + "=" * 45)
    print("Training:", name)

    try:

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted"
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy * 100,
            "Macro F1": macro_f1 * 100,
            "Weighted F1": weighted_f1 * 100
        })

        trained_models[name] = model

        print("Accuracy:", round(accuracy * 100, 2), "%")
        print("Macro F1:", round(macro_f1 * 100, 2), "%")

        print("\nClassification Report:")

        print(classification_report(
            y_test,
            predictions,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        ))

    except Exception as error:

        print("Model failed:", name)
        print(error)


# =====================================
# 7. RESULTS COMPARISON
# =====================================

if not results:
    raise RuntimeError("No model completed training.")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "charts/model_comparison.csv",
    index=False
)


# =====================================
# 8. ACCURACY COMPARISON CHART
# =====================================

plt.figure(figsize=(11, 6))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig("charts/model_accuracy_comparison.png")
plt.show()


# =====================================
# 9. SELECT BEST MODEL
# =====================================

best_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_name]

best_predictions = best_model.predict(X_test)

print("\nBEST MODEL:", best_name)

print("\nBest Model Classification Report:")

print(classification_report(
    y_test,
    best_predictions,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))


# =====================================
# 10. BEST MODEL CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=np.arange(len(class_names))
)

plt.figure(figsize=(10, 8))

plt.imshow(cm, interpolation="nearest", cmap="Blues")

plt.title("Confusion Matrix - " + best_name)
plt.colorbar()

plt.xticks(
    np.arange(len(class_names)),
    class_names,
    rotation=45
)

plt.yticks(
    np.arange(len(class_names)),
    class_names
)

plt.xlabel("Predicted Animal")
plt.ylabel("Actual Animal")

plt.tight_layout()

plt.savefig("charts/best_model_confusion_matrix.png")
plt.show()


# =====================================
# 11. SAVE BEST MODEL
# =====================================

joblib.dump(
    {
        "model": best_model,
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "model_name": best_name,
        "feature_type": "HOG"
    },
    "models/animal_model_best.pkl"
)

print("\nBest model saved successfully!")
print("File: models/animal_model_best.pkl")
print("\nAll model comparisons completed!")
