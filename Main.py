# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the Dataset
df = pd.read_csv(r'D:\train.csv')  # Make sure train.csv is in your working directory
print("Original Data Shape:", df.shape)
print(df.head())

# 2. Exploratory Data Analysis & Handling Missing Values
# Check missing values
print("Missing values before cleaning:\n", df.isnull().sum())

# Fill missing 'Age' with the median age
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing 'Fare' with the median fare (prevents any hidden NaNs)
df['Fare'].fillna(df['Fare'].median(), inplace=True)

# Fill missing 'Embarked' with the most frequent value (mode)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop 'Cabin' due to excessive missing values, and 'PassengerId', 'Name', 'Ticket' as they are non-informative identifiers
df.drop(['Cabin', 'PassengerId', 'Name', 'Ticket'], axis=1, inplace=True, errors='ignore')

# Safety fallback: fill any other lingering missing values in numeric columns
df.fillna(df.select_dtypes(include=[np.number]).median(), inplace=True)

# Verify missing values are resolved
print("\nMissing values after cleaning:\n", df.isnull().sum())

# 3. Encoding Categorical Variables
# Convert 'Sex' and 'Embarked' into numerical values using LabelEncoder or Mapping
label_encoder = LabelEncoder()
df['Sex'] = label_encoder.fit_transform(df['Sex'])          # male: 1, female: 0
df['Embarked'] = label_encoder.fit_transform(df['Embarked']) # C, Q, S mapped to integers

# 4. Feature Scaling
# Scale numerical columns like 'Age' and 'Fare'
scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# 5. Splitting Dataset into Features (X) and Target (y)
X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training features shape: {X_train.shape}, Testing features shape: {X_test.shape}")

# 6. Train a Machine Learning Model (Logistic Regression)
model = LogisticRegression()
model.fit(X_train, y_train)

# 7. Evaluate Model Performance
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))