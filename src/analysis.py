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


import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/clean.csv")

# Chart folder
os.makedirs("charts", exist_ok=True)

sns.set_theme(style="whitegrid")

# =================================
# Q1: Which animal has the most images?
# =================================

print("\nQ1: Which animal has the most images?")

counts = df["animal"].value_counts()

print(counts)

print("Highest:", counts.idxmax())
print("Total images:", counts.max())

plt.figure(figsize=(10, 6))
sns.barplot(
    x=counts.values,
    y=counts.index,
    hue=counts.index,
    palette="viridis",
    legend=False
)
plt.title("Q1: Number of Images per Animal")
plt.xlabel("Number of Images")
plt.ylabel("Animal")
plt.tight_layout()
plt.savefig("charts/Q1_animal_count.png", dpi=300)
plt.show()


# =================================
# Q2: Is the dataset balanced?
# =================================

print("\nQ2: Is the dataset balanced?")

percentages = (
    df["animal"].value_counts(normalize=True) * 100
)

print(percentages.round(2))

plt.figure(figsize=(9, 8))
plt.pie(
    percentages,
    labels=percentages.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Q2: Animal Dataset Distribution")
plt.tight_layout()
plt.savefig("charts/Q2_dataset_balance.png", dpi=300)
plt.show()


# =================================
# Q3: Which animal has largest average dimensions?
# =================================

print("\nQ3: Which animal has largest average dimensions?")

dimensions = df.groupby("animal")[
    ["width", "height"]
].mean()

print(dimensions.round(2))

dimensions.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Q3: Average Image Dimensions")
plt.xlabel("Animal")
plt.ylabel("Pixels")
plt.xticks(rotation=35)
plt.tight_layout()
plt.savefig("charts/Q3_image_dimensions.png", dpi=300)
plt.show()


# =================================
# Q4: Which animal uses most storage?
# =================================

print("\nQ4: Which animal uses most storage?")

storage = (
    df.groupby("animal")["file_size_kb"]
    .sum()
    .sort_values(ascending=False)
)

print((storage / 1024).round(2))

plt.figure(figsize=(10, 6))

sns.barplot(
    x=storage.values / 1024,
    y=storage.index,
    hue=storage.index,
    palette="magma",
    legend=False
)

plt.title("Q4: Total Storage per Animal")
plt.xlabel("Storage (MB)")
plt.ylabel("Animal")
plt.tight_layout()
plt.savefig("charts/Q4_storage.png", dpi=300)
plt.show()


# =================================
# Q5: Which image format is most common?
# =================================

print("\nQ5: Which image format is most common?")

format_counts = pd.crosstab(
    df["animal"],
    df["format"]
)

print(format_counts)

format_counts.plot(
    kind="bar",
    stacked=True,
    figsize=(11, 6),
    colormap="Set2"
)

plt.title("Q5: Image Formats Across Animal Categories")
plt.xlabel("Animal")
plt.ylabel("Image Count")
plt.xticks(rotation=35)
plt.tight_layout()
plt.savefig("charts/Q5_image_formats.png", dpi=300)
plt.show()

print("\nAll five research questions completed!")'''




import os
import pandas as pd
import matplotlib.pyplot as plt


class DataAnalyzer:

    def __init__(self):
        self.raw_path = "data/raw.csv"
        self.clean_path = "data/clean.csv"
        self.chart_dir = "charts"
        self.df = None

        self.animal_names = {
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

        os.makedirs(self.chart_dir, exist_ok=True)

    # Load dataset
    def load(self):
        self.df = pd.read_csv(self.raw_path)

        print("\n--- DATASET EXPLORATION ---")
        print(self.df.head())
        print("Shape:", self.df.shape)
        self.df.info()
        print(self.df.describe())

    # Clean dataset
    def clean(self):

        df = self.df.copy()

        print("\n--- CLEANING REPORT ---")

        print("Missing values before:")
        print(df.isnull().sum())

        print("Duplicate rows before:", df.duplicated().sum())

        df = df.drop_duplicates()
        df = df.drop_duplicates(subset=["animal", "filename"])

        df["animal"] = (
            df["animal"].astype("string").str.strip().str.lower()
        )

        df["animal"] = df["animal"].map(
            lambda x: self.animal_names.get(x, x.title())
            if pd.notna(x) else x
        )

        df["format"] = df["format"].astype("string").str.strip().str.upper()

        for column in ["width", "height", "file_size_kb"]:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

        df = df.dropna()

        df = df[
            (df["width"] > 0) &
            (df["height"] > 0) &
            (df["file_size_kb"] > 0)
        ]

        df["width"] = df["width"].astype(int)
        df["height"] = df["height"].astype(int)

        df.to_csv(self.clean_path, index=False)

        self.df = df

        print("\nMissing values after:")
        print(df.isnull().sum())

        print("Duplicate rows after:", df.duplicated().sum())
        print("Cleaned dataset shape:", df.shape)
        print("clean.csv saved successfully!")

    # Q1
    def answer_q1(self):

        print("\nQ1: Which animal has the highest number of images?")

        counts = self.df.groupby("animal").size().sort_values(
            ascending=False
        )

        print(counts)

        print("Finding:", counts.idxmax(),
              "has", counts.max(), "images.")

        plt.figure(figsize=(10, 6))
        plt.bar(counts.index, counts.values)

        plt.title("Q1: Number of Images per Animal")
        plt.xlabel("Animal")
        plt.ylabel("Number of Images")
        plt.xticks(rotation=35)
        plt.tight_layout()
        plt.savefig("charts/Q1_animal_count.png", dpi=300)
        plt.close()

    # Q2
    def answer_q2(self):

        print("\nQ2: Is the dataset balanced across animal categories?")

        counts = self.df.groupby("animal").size().sort_values(
            ascending=False
        )

        percentages = counts / counts.sum() * 100

        print("\nCategory percentages:")
        print(percentages.round(2))

        print("\nLargest to smallest image count ratio:",
              round(counts.max() / counts.min(), 2))

        plt.figure(figsize=(9, 8))
        plt.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        plt.title("Q2: Animal Dataset Distribution")
        plt.tight_layout()
        plt.savefig("charts/Q2_dataset_balance.png", dpi=300)
        plt.close()

    # Q3
    def answer_q3(self):

        print("\nQ3: Does the largest average file size remain highest "
              "after excluding files above 100 KB?")

        average = self.df.groupby("animal")[
            "file_size_kb"
        ].mean().sort_values(ascending=False)

        filtered = self.df[
            self.df["file_size_kb"] <= 100
        ]

        filtered_average = filtered.groupby("animal")[
            "file_size_kb"
        ].mean().sort_values(ascending=False)

        print("\nAll images:")
        print(average.round(2))

        print("\nImages up to 100 KB:")
        print(filtered_average.round(2))

        print("\nOriginal highest:", average.index[0])
        print("Filtered highest:", filtered_average.index[0])

        comparison = pd.DataFrame({
            "All images": average,
            "Up to 100 KB": filtered_average
        })

        comparison.plot(kind="bar", figsize=(11, 6))

        plt.title("Q3: Average File Size Comparison")
        plt.xlabel("Animal")
        plt.ylabel("Average File Size (KB)")
        plt.xticks(rotation=35)
        plt.legend()
        plt.tight_layout()
        plt.savefig("charts/Q3_file_size_comparison.png", dpi=300)
        plt.close()

    # Q4
    def answer_q4(self):

        print("\nQ4: Which image format is most common "
              "across animal categories?")

        format_data = pd.crosstab(
            self.df["animal"],
            self.df["format"]
        )

        print(format_data)

        print("\nOverall format counts:")
        print(self.df["format"].value_counts())

        format_data.plot(
            kind="bar",
            stacked=True,
            figsize=(11, 6)
        )

        plt.title("Q4: Image Formats Across Animals")
        plt.xlabel("Animal")
        plt.ylabel("Number of Images")
        plt.xticks(rotation=35)
        plt.legend(title="Format")
        plt.tight_layout()
        plt.savefig("charts/Q4_image_formats.png", dpi=300)
        plt.close()

    # Q5
    def answer_q5(self):

        print("\nQ5: Which animal has the highest percentage "
              "of portrait images?")

        df = self.df.copy()

        df["orientation"] = df.apply(
            lambda row: "Portrait"
            if row["height"] > row["width"]
            else "Landscape / Square",
            axis=1
        )

        portrait = df[df["orientation"] == "Portrait"]

        percentage = (
            portrait.groupby("animal").size()
            / df.groupby("animal").size() * 100
        ).sort_values(ascending=False)

        print("\nPortrait image percentages:")
        print(percentage.round(2))

        print("\nHighest portrait percentage:",
              percentage.idxmax(),
              round(percentage.max(), 2), "%")

        plt.figure(figsize=(10, 6))

        plt.barh(percentage.index, percentage.values)

        plt.title("Q5: Portrait Images by Animal")
        plt.xlabel("Portrait Images (%)")
        plt.ylabel("Animal")
        plt.tight_layout()
        plt.savefig("charts/Q5_portrait_images.png", dpi=300)
        plt.close()

    # Run all analysis
    def run(self):

        self.load()
        self.clean()

        self.answer_q1()
        self.answer_q2()
        self.answer_q3()
        self.answer_q4()
        self.answer_q5()

        print("\nAll research questions completed!")
        print("All charts saved successfully!")


# Main program
if __name__ == "__main__":

    analyzer = DataAnalyzer()
    analyzer.run()
