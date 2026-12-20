# Animal Identification System

## 1. Project Introduction

Animal Identification System is a Python-based Machine Learning project designed to analyze animal image datasets and identify different animal categories.

The project uses the Animals-10 dataset, containing images of 10 animal categories. It includes dataset exploration, data cleaning, preprocessing, statistical analysis, data visualization, Object-Oriented Programming (OOP), and Machine Learning model development.

## 2. Group Members

| No. | Student Name | Roll Number |
|---|---|---|
| 1 | Wajeeha Khaliq | 0364 |
| 2 | Amina Noreen | 0327 |

## 3. Project Objectives

- Explore and analyze an animal image dataset.
- Identify 10 different animal categories.
- Perform data cleaning and preprocessing.
- Analyze image dimensions and file sizes.
- Develop five meaningful research questions.
- Generate attractive data visualization charts.
- Implement Object-Oriented Programming using a Python class.
- Train and evaluate Machine Learning models.
- Develop an interface for animal image identification.

## 4. Animal Categories

The project includes the following 10 categories:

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

### Dataset Source

https://www.kaggle.com/datasets/alessiocorrado99/animals10

### Dataset Location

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
- PyTorch
- Torchvision
- Tkinter
- Git
- GitHub

## 7. Project Structure

```text
Animal-Identification-System/
│
├── .venv/
├── .vscode/
├── assets/
│   └── logo.png
│
├── charts/
│   ├── animal_count.png
│   ├── animal_distribution.png
│   ├── animal_file_size_boxplot.png
│   ├── file_size_histogram.png
│   ├── Q1_animal_count.png
│   ├── Q2_dataset_balance.png
│   ├── Q3_file_size_comparison.png
│   ├── Q4_image_formats.png
│   ├── Q5_portrait_images.png
│   └── model comparison charts
│
├── data/
│   ├── raw.csv
│   └── clean.csv
│
├── dataset/
│   ├── raw-img/
│   └── detection/
│
├── models/
│   ├── animal_model.pkl
│   ├── animal_model_best.pkl
│   ├── animal_model_tuned.pkl
│   └── mobilenet_animal.pth
│
├── src/
│   ├── analysis.py
│   ├── animal_analyzer.py
│   ├── animal_gui.py
│   ├── cleaning.py
│   ├── compare_models.py
│   ├── copy_images.py
│   ├── evaluate_mobilenet.py
│   ├── mobilenet_training.py
│   ├── model_training.py
│   ├── prediction.py
│   ├── questions.py
│   ├── tune_models.py
│   └── visualization.py
│
├── .gitignore
├── ANALYSIS_REPORT.md
├── CONTRIBUTIONS.md
├── README.md
├── TESTING.md
├── Run Animal App.bat
└── test_dog.jpeg
```

## 8. Python Files Description

- **analysis.py:** Explores the dataset and answers five research questions using the DataAnalyzer class.
- **cleaning.py:** Performs dataset cleaning and preprocessing.
- **questions.py:** Contains research question analysis.
- **visualization.py:** Generates data visualization charts.
- **animal_analyzer.py:** Implements Object-Oriented Programming for dataset analysis.
- **mobilenet_training.py:** Trains the MobileNetV2 model.
- **evaluate_mobilenet.py:** Evaluates the MobileNetV2 model.
- **model_training.py:** Performs Machine Learning model training.
- **compare_models.py:** Compares different Machine Learning models.
- **tune_models.py:** Performs model tuning.
- **prediction.py:** Handles animal image prediction.
- **animal_gui.py:** Provides the graphical user interface.
- **copy_images.py:** Handles image copying for dataset preparation.

## 9. Data Analysis and Cleaning

The project performs the following activities:

- Dataset loading using Pandas.
- Dataset exploration using head(), shape, info() and describe().
- Checking missing values.
- Checking duplicate records.
- Analyzing animal categories.
- Cleaning and preprocessing image metadata.
- Handling duplicate filenames.
- Checking image dimensions and file sizes.
- Saving the cleaned dataset.

### Data Exploration Results

- Total Images: 26,179
- Total Columns: 6
- Missing Values: 0
- Duplicate Rows: 0
- Animal Categories: 10

The cleaned dataset is saved as `data/clean.csv`.

## 10. Research Questions

The DataAnalyzer class answers the following five research questions:

**Q1. Which animal has the highest number of images?**

This question compares the number of images available for each animal category.

**Q2. Is the dataset balanced across animal categories?**

This question examines the percentage distribution of images among the 10 categories.

**Q3. Does the largest average file size remain highest after excluding files above 100 KB?**

This question compares average file sizes before and after applying a file-size filter.

**Q4. Which image format is most common across animal categories?**

This question analyzes the distribution of image formats using category-wise grouping.

**Q5. Which animal has the highest percentage of portrait images?**

This question creates an image orientation column and compares portrait image percentages across animal categories.

## 11. Key Findings

The following findings are based on the available dataset analysis:

- **Highest Image Count:** Dog has the highest number of images, with 4,863 images.
- **Dataset Categories:** The dataset contains 10 different animal categories.
- **Dataset Quality:** The initial dataset contains no missing values or duplicate rows.
- **File Size Analysis:** File sizes are compared before and after applying the 100 KB filter.
- **Image Orientation:** Portrait image percentages are calculated for each animal category.

The final numerical findings for Q2, Q3 and Q5 are obtained from the latest DataAnalyzer execution.

## 12. Data Visualization

The project generates five research-question charts:

1. **Bar Chart:** Number of Images per Animal.
2. **Pie Chart:** Animal Dataset Distribution.
3. **Bar Chart:** Average File Size Comparison.
4. **Stacked Bar Chart:** Image Formats Across Animals.
5. **Horizontal Bar Chart:** Portrait Images by Animal.

Additional visualizations include:

- Animal distribution chart.
- File size histogram.
- File size box plot.
- Model accuracy comparison.
- Confusion matrices.

All generated charts are stored in the `charts/` folder.

## 13. Machine Learning Model Development

The project includes Machine Learning models for animal image classification.

The development process includes:

- Dataset preparation.
- Image preprocessing.
- Training and testing data preparation.
- MobileNetV2 model training.
- Model evaluation.
- Model comparison.
- Model tuning.
- Animal image prediction.

The trained model files are stored in the `models/` directory.

## 14. Graphical User Interface

The project includes a Tkinter-based graphical interface.

The interface provides:

- Animal image upload.
- Image preview.
- Animal identification.
- Prediction result display.
- Reset functionality.
- Project logo and interface design.

The application can be launched using the project interface script or the provided batch file.

## 15. Installation

Install Python and the required project libraries.

Run the following command in the VS Code terminal:

```bash
pip install pandas numpy matplotlib seaborn pillow scikit-learn torch torchvision
```

## 16. How to Run the Project

Open the project folder in VS Code.

Run the dataset analysis:

```bash
py -3.14 src/analysis.py
```

Run the graphical interface:

```bash
py -3.14 src/animal_gui.py
```

The project also includes `Run Animal App.bat` for launching the application.

## 17. Team Contributions

### Wajeeha Khaliq (0364)

- Dataset downloading and organization.
- Dataset exploration and analysis.
- Data cleaning and preprocessing.
- Python source code implementation.
- Machine Learning model development.
- Data visualization and chart preparation.
- Graphical interface development.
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

## 18. Future Work

- Improve animal image classification.
- Increase prediction reliability.
- Improve model performance on different image conditions.
- Extend the system with additional animal categories.
- Further improve the graphical user interface.

---

**Project Name:** Animal Identification System

**Programming Language:** Python

**Dataset:** Animals-10

**Total Animal Categories:** 10

**Project Type:** Machine Learning and Data Analysis

**Project Repository:** GitHub