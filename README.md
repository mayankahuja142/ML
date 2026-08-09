# Lab 2: Linear Regression Model for Price Prediction

This repository contains the code and implementation details for Lab 2, focusing on developing a supervised Linear Regression model to predict continuous target values (such as house or car prices) using a structured dataset.

---

## 📌 Lab Objectives
* Study and apply core concepts of Supervised Machine Learning and Linear Regression.
* Generate and structure a regression dataset featuring multiple independent predictor attributes.
* Perform exploratory data analysis and systematic missing value verification.
* Apply feature scaling via `StandardScaler` to normalize numerical ranges.
* Train a multiple linear regression model and evaluate its performance using MSE, RMSE, MAE, and the R-Squared ($R^2$) score.

---

## 🛠️ Tools and Technologies Used
* **Programming Language:** Python
* **Environment:** Visual Studio Code (VS Code)
* **Libraries:** 
  * `pandas` (Dataframe structuring and inspection)
  * `numpy` (High-performance numerical computations)
  * `scikit-learn` (Synthetic regression dataset generation, data scaling, splitting, linear regression modeling, and performance metrics)
* **Version Control:** Git & GitHub

---

## 📂 Project Structure
```text
├── Lab2_LinearRegression.py   # Python script containing the end-to-end regression pipeline
└── README.md                  # Project documentation
## 🚀 Step-by-Step Implementation ProcedureDataset Generation: Utilized scikit-learn's make_regression module to simulate a housing/price dataset comprising 2,000 samples and 5 predictive features (SqFootage, Rooms, Age, DistanceToCenter, and IncomeLevel) along with a continuous Price target.Data Inspection & Missing Value Check: Loaded the generated arrays into a pandas DataFrame, inspected the initial rows using .head(), and validated data completeness using .isnull.sum().Data Splitting: Partitioned the feature matrix (X) and target vector (y) into training (80%) and testing (20%) subsets using train_test_split with a fixed random seed for reproducibility.Feature Standardization: Standardized independent columns using StandardScaler to ensure zero mean and unit variance.Model Training: Fitted a LinearRegression estimator on the scaled training arrays to learn optimal weights and model intercept.Model Evaluation: Evaluated predictions on test data using Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and the R-Squared ($R^2$) coefficient of determination.
## 📊 Results and PerformanceR-Squared ($R^2$) Score: ~98.10%Evaluation Summary: The regression model achieved an exceptionally high $R^2$ score of 0.9810 with a low root mean squared error, validating that the linear regression pipeline accurately models and predicts continuous target valuations based on the feature inputs.
