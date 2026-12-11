
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load cleaned dataset
df = pd.read_csv("data/clean.csv")

# Create charts folder
os.makedirs("charts", exist_ok=True)

# Q1: Bar Chart - Animal Image Count
animal_counts = df["animal"].value_counts()

plt.figure(figsize=(10, 6))
animal_counts.plot(kind="bar")
plt.title("Bar Chart\nNumber of Images per Animal")
plt.xlabel("Animal")
plt.ylabel("Number of Images")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/animal_count.png")
plt.show()


# Q2: Pie Chart - Animal Distribution
plt.figure(figsize=(9, 9))
animal_counts.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Pie Chart\nAnimal Image Distribution")
plt.ylabel("")
plt.tight_layout()
plt.savefig("charts/animal_distribution.png")
plt.show()


# Q3: Histogram - Image File Sizes
plt.figure(figsize=(10, 6))
plt.hist(df["file_size_kb"], bins=30)
plt.title("Histogram\nDistribution of Image File Sizes")
plt.xlabel("File Size (KB)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("charts/file_size_histogram.png")
plt.show()


# Q4: Box Plot - File Size by Animal
plt.figure(figsize=(12, 6))
df.boxplot(column="file_size_kb", by="animal")
plt.title("Box Plot\nImage File Size Comparison by Animal")
plt.suptitle("")
plt.xlabel("Animal")
plt.ylabel("File Size (KB)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/animal_file_size_boxplot.png")
plt.show()

print("All 4 charts created successfully!")
