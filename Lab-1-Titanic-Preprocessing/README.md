# Titanic-Preprocessing-Lab
# Lab 1: Data Preprocessing and Machine Learning Model Training (Titanic Dataset)

This repository contains the code and implementation details for Lab 1, focusing on data preprocessing techniques and baseline model training using the Titanic dataset.

---

## 📌 Lab Objectives
* Study and apply core data preprocessing techniques on a raw real-world dataset.
* Handle missing values using appropriate statistical imputation methods.
* Drop non-informative and redundant identifiers to reduce noise.
* Encode categorical variables into numerical formats suitable for machine learning algorithms.
* Perform feature scaling to normalize feature ranges.
* Train a supervised classification model (Logistic Regression) and evaluate its performance using accuracy metrics, a confusion matrix, and a classification report.

---

## 🛠️ Tools and Technologies Used
* **Programming Language:** Python
* **Environment:** Visual Studio Code (VS Code)
* **Libraries:** 
  * `pandas` (Data manipulation and CSV handling)
  * `numpy` (Numerical computations)
  * `scikit-learn` (Data preprocessing, scaling, encoding, model training, and metrics)
* **Version Control:** Git & GitHub

---

## 📂 Project Structure
```text
├── train.csv         # The raw Titanic dataset
├── Main.py           # Python script containing the end-to-end preprocessing and training pipeline
└── README.md         # Project documentation
## 🚀 Step-by-Step Implementation Procedure
Load Dataset: Read the Titanic dataset (train.csv) into a pandas DataFrame and inspect its dimensions and initial rows.

Exploratory Data Analysis (EDA) & Missing Value Handling: Analyze missing records across columns. Impute missing values for Age using the median and Embarked using the mode. Drop high-missingness or non-informative columns (Cabin, PassengerId, Name, Ticket).

Categorical Encoding: Convert categorical string features (Sex, Embarked) into numerical representations using LabelEncoder.

Feature Scaling: Standardize numerical columns (Age, Fare) using StandardScaler to have a mean of 0 and a standard deviation of 1.

Data Splitting: Separate the features (X) from the target label (Survived) and split the dataset into training (80%) and testing (20%) subsets using train_test_split.

Model Training & Evaluation: Fit a LogisticRegression model on the training data and evaluate performance using accuracy score, confusion matrix, and classification report.
**## 📊 Results and Performance**
Model Accuracy: ~81.01%

Evaluation Metrics: The confusion matrix and classification report validate that the preprocessing pipeline successfully cleaned the dataset, enabling the Logistic Regression classifier to effectively predict passenger survival with balanced precision and recall.
