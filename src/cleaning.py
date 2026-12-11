
import pandas as pd
import os

# Load original dataset
df = pd.read_csv("data/raw.csv")

# Convert Italian names into English
animal_names = {
    "cane": "Dog",
    "ragno": "Spider",
    "gallina": "Chicken",
    "cavallo": "Horse",
    "farfalla": "Butterfly",
    "mucca": "Cow",
    "scoiattolo": "Squirrel",
    "pecora": "Sheep",
    "gatto": "Cat",
    "elefante": "Elephant"
}

df["animal"] = df["animal"].map(animal_names)

# Remove missing values
df = df.dropna()

# Remove duplicate records
df = df.drop_duplicates()

# Reset index
df = df.reset_index(drop=True)

# Save cleaned dataset
os.makedirs("data", exist_ok=True)
df.to_csv("data/clean.csv", index=False)

print("Data Cleaning Completed!")
print("Total Clean Images:", len(df))

print("\nAnimal Categories:")
print(df["animal"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())
