
import pandas as pd
import os


class AnimalAnalyzer:

    def __init__(self):
        self.df = None

    # Load dataset
    def load(self):
        self.df = pd.read_csv("data/raw.csv")
        print("Dataset Loaded Successfully!")
        print("Total Images:", len(self.df))

    # Clean dataset
    def clean(self):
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

        self.df["animal"] = self.df["animal"].map(animal_names)
        self.df = self.df.dropna()
        self.df = self.df.drop_duplicates()
        self.df = self.df.reset_index(drop=True)

        os.makedirs("data", exist_ok=True)
        self.df.to_csv("data/clean.csv", index=False)

        print("Data Cleaned Successfully!")

    # Question 1
    def answer_q1(self):
        print("\nQ1: Animal with highest images")
        print(self.df["animal"].value_counts())

    # Question 2
    def answer_q2(self):
        print("\nQ2: Average image dimensions")
        print(self.df.groupby("animal")[["width", "height"]].mean().round(2))

    # Question 3
    def answer_q3(self):
        print("\nQ3: Average file size")
        print(self.df.groupby("animal")["file_size_kb"].mean().round(2))

    # Question 4
    def answer_q4(self):
        print("\nQ4: Most common image format")
        print(self.df["format"].value_counts())

    # Question 5
    def answer_q5(self):
        print("\nQ5: Image size distribution")
        print(self.df.groupby("animal")["file_size_kb"].agg(
            ["min", "max", "mean", "median"]
        ).round(2))


# Create object
analyzer = AnimalAnalyzer()

# Run all methods
analyzer.load()
analyzer.clean()

analyzer.answer_q1()
analyzer.answer_q2()
analyzer.answer_q3()
analyzer.answer_q4()
analyzer.answer_q5()

print("\nAnimal Analysis Completed!")
