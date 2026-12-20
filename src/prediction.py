
import cv2
import joblib
import sys
from skimage.feature import hog

# Load trained model
saved_data = joblib.load("models/animal_model.pkl")

model = saved_data["model"]
class_names = saved_data["class_names"]

# Image preprocessing
def extract_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return None

    image = cv2.resize(image, (128, 128))

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


# Predict animal
def predict_animal(image_path):

    features = extract_features(image_path)

    if features is None:
        return

    prediction = model.predict(features)[0]

    animal_name = class_names[prediction]

    animal_names = {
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

    print("\nAnimal Identification Result")
    print("----------------------------")
    print("Predicted Animal:", animal_names[animal_name])


# Main program
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Please provide an image path.")
    else:
        predict_animal(sys.argv[1])
