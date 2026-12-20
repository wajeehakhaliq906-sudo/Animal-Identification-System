
import os
import gc
import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.feature import hog

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# =====================================
# 1. SETTINGS
# =====================================

DATASET_PATH = "dataset/raw-img"
IMAGE_SIZE = (128, 128)
RANDOM_STATE = 42

os.makedirs("models", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# =====================================
# 2. FEATURE EXTRACTION
# =====================================

def extract_features(image):

    image = cv2.resize(image, IMAGE_SIZE)

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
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
        None
    ).flatten()

    return np.concatenate([
        hog_features,
        color_features
    ]).astype(np.float32)


# =====================================
# 3. LOAD DATASET
# =====================================

X = []
y = []

class_names = sorted([
    name for name in os.listdir(DATASET_PATH)
    if os.path.isdir(
        os.path.join(DATASET_PATH, name)
    )
])

print("Loading animal images...")

for label, animal in enumerate(class_names):

    folder = os.path.join(DATASET_PATH, animal)

    for filename in os.listdir(folder):

        path = os.path.join(folder, filename)

        image = cv2.imread(path)

        if image is None:
            continue

        features = extract_features(image)

        X.append(features)
        y.append(label)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

print("Images:", len(X))
print("Features:", X.shape)
print("Categories:", class_names)

# =====================================
# 4. SPLIT DATA
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

del X
gc.collect()

print("Training:", len(X_train))
print("Testing:", len(X_test))

# =====================================
# 5. RANDOM FOREST
# =====================================

rf_pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("pca", PCA(
        n_components=100,
        svd_solver="randomized",
        random_state=RANDOM_STATE
    )),

    ("model", RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1,
        class_weight="balanced"
    ))
])

rf_params = {

    "model__n_estimators": [100, 150, 200],

    "model__max_depth": [20, 30, None],

    "model__min_samples_split": [2, 5],

    "model__min_samples_leaf": [1, 2],

    "model__max_features": ["sqrt", 0.5]
}

print("\nTuning Random Forest...")

rf_search = RandomizedSearchCV(
    rf_pipeline,
    rf_params,
    n_iter=5,
    cv=3,
    scoring="f1_macro",
    n_jobs=1,
    random_state=RANDOM_STATE,
    verbose=1,
    pre_dispatch=1
)

rf_search.fit(X_train, y_train)

print("Best RF parameters:")
print(rf_search.best_params_)

# Best trained model save in variable
rf_best_model = rf_search.best_estimator_

del rf_search
gc.collect()
# =====================================
# 6. SVM
# =====================================

svm_pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("pca", PCA(
        n_components=100,
        svd_solver="randomized",
        random_state=RANDOM_STATE
    )),

    ("model", SVC(
        class_weight="balanced",
        cache_size=512
    ))
])

svm_params = {

    "model__C": [0.1, 1, 5, 10],

    "model__gamma": ["scale", 0.01, 0.001],

    "model__kernel": ["rbf"]
}

print("\nTuning SVM...")

svm_search = RandomizedSearchCV(
    svm_pipeline,
    svm_params,
    n_iter=5,
    cv=3,
    scoring="f1_macro",
    n_jobs=1,
    random_state=RANDOM_STATE,
    verbose=1,
    pre_dispatch=1
)

#svm_search.fit(X_train, y_train)

#print("Best SVM parameters:")
#print(svm_search.best_params_)
svm_search.fit(X_train, y_train)

print("Best SVM parameters:")
print(svm_search.best_params_)

# Best trained model save
svm_best_model = svm_search.best_estimator_

# =====================================
# 7. EVALUATION
# =====================================

models = {
    "Random Forest": rf_best_model,
    "SVM": svm_best_model
}

results = []

for name, model in models.items():

    print("\nEvaluating:", name)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "Macro F1": macro_f1 * 100,
        "Weighted F1": weighted_f1 * 100
    })

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    ))

    # Confusion Matrix

    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        display_labels=class_names,
        xticks_rotation=45,
        cmap="Blues",
        ax=ax
    )

    plt.title(name + " Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"charts/{name.lower().replace(' ', '_')}_confusion.png"
    )

    plt.close()

    del predictions
    gc.collect()

# =====================================
# 8. COMPARE MODELS
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "charts/tuned_model_results.csv",
    index=False
)

# Comparison chart

results_df.set_index("Model")[
    ["Accuracy", "Macro F1", "Weighted F1"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.ylabel("Score (%)")
plt.title("Machine Learning Model Comparison")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    "charts/tuned_model_comparison.png"
)

plt.close()

# =====================================
# 9. SAVE BEST MODEL
# =====================================

best_name = results_df.iloc[0]["Model"]

best_model = models[best_name]

joblib.dump(
    {
        "model": best_model,
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "model_name": best_name,
        "feature_type": "HOG + HSV Color Histogram"
    },
    "models/animal_model_tuned.pkl",
    compress=3
)

print("\n================================")
print("TRAINING COMPLETED")
print("================================")

print("Best Model:", best_name)

print("Best Accuracy:",
      round(results_df.iloc[0]["Accuracy"], 2), "%")

print("Best Macro F1:",
      round(results_df.iloc[0]["Macro F1"], 2), "%")

print("\nSaved: models/animal_model_tuned.pkl")
print("Charts saved in charts folder")
