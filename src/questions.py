
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/clean.csv")

# Question 1
print("\nQ1: Which animal has the highest number of images?")
print(df["animal"].value_counts())

# Question 2
print("\nQ2: What are the average image dimensions?")
print(df.groupby("animal")[["width", "height"]].mean().round(2))

# Question 3
print("\nQ3: What is the average file size of each animal?")
print(df.groupby("animal")["file_size_kb"].mean().round(2))

# Question 4
print("\nQ4: Which image format is most commonly used?")
print(df["format"].value_counts())

# Question 5
print("\nQ5: How are image sizes distributed among animals?")
print(df.groupby("animal")["file_size_kb"].agg(
    ["min", "max", "mean", "median"]
).round(2))

# Final result
print("\nAnalysis Completed Successfully!")
