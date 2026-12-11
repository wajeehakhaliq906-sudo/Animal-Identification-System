'''
import os
import pandas as pd
from PIL import Image

# Dataset location
DATASET_PATH = "dataset/raw-img"

records = []

# Read all animal folders and images
for animal in os.listdir(DATASET_PATH):

    animal_path = os.path.join(DATASET_PATH, animal)

    if not os.path.isdir(animal_path):
        continue

    for filename in os.listdir(animal_path):

        image_path = os.path.join(animal_path, filename)

        try:
            with Image.open(image_path) as img:

                records.append({
                    "filename": filename,
                    "animal": animal,
                    "width": img.width,
                    "height": img.height,
                    "file_size_kb": round(
                        os.path.getsize(image_path) / 1024, 2
                    ),
                    "format": img.format
                })

        except Exception:
            print("Could not read:", image_path)

# Create DataFrame
df = pd.DataFrame(records)

# Save CSV
os.makedirs("data", exist_ok=True)
df.to_csv("data/raw.csv", index=False)

print("Dataset created successfully!")
print("Total images:", len(df))
print(df.head())
print(df.shape)
'''


import pandas as pd

# Load dataset
df = pd.read_csv("data/raw.csv")

# First 5 rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# Dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# Information
print("\n--- DATASET INFO ---")
df.info()

# Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Duplicate rows
print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

# Animal categories
print("\n--- ANIMAL CATEGORIES ---")
print(df["animal"].value_counts())
