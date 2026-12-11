# Animal Identification System

## 1. Project Introduction

Animal Identification System is a Python-based project that focuses on analyzing animal image datasets and identifying different animal categories using Machine Learning.

The project uses the Animals-10 dataset, which contains images of 10 different animal categories. It includes dataset exploration, data cleaning, data analysis, visualization and Object-Oriented Programming (OOP).

## 2. Group Members

| No. | Student Name | Roll Number |
|---|---|---|
| 1 | Wajeeha Khaliq | 0364 |
| 2 | Amina Noreen | 0327 |

## 3. Project Objectives

- Explore an animal image dataset.
- Identify 10 different animal categories.
- Analyze animal image information.
- Perform data cleaning and preprocessing.
- Generate data visualization charts.
- Apply Object-Oriented Programming.
- Develop a Machine Learning model for animal identification.

## 4. Animal Categories

The project includes the following 10 animal categories:

1. Dog
2. Spider
3. Chicken
4. Horse
5. Butterfly
6. Cow
7. Squirrel
8. Sheep
9. Cat
10. Elephant

## 5. Dataset Information

- Dataset Name: Animals-10
- Total Images: 26,179
- Total Categories: 10
- Total Rows: 26,179
- Total Columns: 6
- Image Formats: JPEG and PNG

### Dataset Link

https://www.kaggle.com/datasets/alessiocorrado99/animals10

### Dataset Folder

`dataset/raw-img/`

### Dataset Columns

1. filename
2. animal
3. width
4. height
5. file_size_kb
6. format

## 6. Technologies and Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Pillow
- Scikit-learn
- TensorFlow
- Git
- GitHub

## 7. Project Structure

```text
Animal-Identification-System/
│
├── dataset/
│   └── raw-img/
│
├── data/
│
├── charts/
│
├── src/
│   ├── analysis.py
│   ├── cleaning.py
│   ├── questions.py
│   ├── visualization.py
│   └── animal_analyzer.py
│
└── README.md
```

## 8. Python Files Description

- **analysis.py:** Performs initial dataset exploration and analysis.
- **cleaning.py:** Handles data cleaning and missing value checking.
- **questions.py:** Answers five research questions.
- **visualization.py:** Generates data visualization charts.
- **animal_analyzer.py:** Implements Object-Oriented Programming for animal dataset analysis.

## 9. Data Analysis and Cleaning

The project performs the following activities:

- Dataset loading and exploration.
- Checking missing values.
- Checking duplicate records.
- Analyzing animal categories.
- Cleaning dataset information.
- Generating cleaned dataset information.
- Analyzing image dimensions and file sizes.

### Data Cleaning Results

- Total Images: 26,179
- Clean Images: 26,179
- Missing Values: 0
- Duplicate Rows: 0
- Animal Categories: 10

## 10. Research Questions

The project answers the following five research questions:

1. Which animal has the highest number of images?
2. What are the average image dimensions?
3. What is the average file size of each animal?
4. Which image format is most commonly used?
5. How are image sizes distributed among animals?

## 11. Key Findings

- **Highest Images:** Dog has the highest number of images (4,863).
- **Average Dimensions:** Cat images have the largest average dimensions (473.16 × 364.57 pixels).
- **Average File Size:** Cat images have the highest average file size (88.49 KB).
- **Most Common Format:** JPEG is the most commonly used image format (26,128 images).
- **Image Size Distribution:** Cat images have the widest file-size range.

## 12. Data Visualization Charts

Four different charts are generated to understand the dataset:

1. **Bar Chart:** Number of Images per Animal.
2. **Pie Chart:** Animal Image Distribution.
3. **Histogram:** Distribution of Image File Sizes.
4. **Box Plot:** Image File Size Comparison by Animal.

Charts are saved in the `charts/` folder.

## 13. Installation

First, install Python and the required libraries.

Run the following command in the VS Code terminal:

```bash
pip install pandas numpy matplotlib seaborn pillow scikit-learn tensorflow opencv-python
```

## 14. How to Run the Project

Run the following Python files from the project root directory:

```bash
python src/analysis.py
```

```bash
python src/cleaning.py
```

```bash
python src/questions.py
```

```bash
python src/visualization.py
```

```bash
python src/animal_analyzer.py
```

## 15. Team Contributions

### Wajeeha Khaliq (0364)

- Dataset downloading and organization.
- Dataset exploration and analysis.
- Data cleaning and preprocessing.
- Implementation of Python source files.
- Data visualization and chart preparation.
- README documentation.
- Project presentation preparation.
- Git and GitHub repository management.

### Amina Noreen (0327)

- Research questions preparation.
- Data analysis and interpretation.
- Reviewing project results.
- Testing project functionality.
- Understanding and reviewing Python code.

### Joint Contributions

- Project planning and development.
- Discussion of analysis results.
- Final project review.

## 16. Project Status

The following project activities have been completed:

- Dataset exploration.
- Data cleaning.
- Research question analysis.
- Data visualization.
- Object-Oriented Programming implementation.
- GitHub repository setup.
- Project documentation.

## 17. Future Work

- Develop a Machine Learning model.
- Train the model using animal images.
- Evaluate model accuracy.
- Identify animals from new uploaded images.
- Develop an image-based animal identification system.

---

**Project Name:** Animal Identification System

**Programming Language:** Python

**Dataset:** Animals-10

**Total Animal Categories:** 10

**Project Repository:** GitHub