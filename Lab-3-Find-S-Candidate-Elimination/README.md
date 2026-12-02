# Find-S-and-Candidate-Elimination-Lab3
Implementation of Find-S and Candidate Elimination concept learning algorithms on the Enjoy Sports dataset in Python.
# Lab-3: Find-S and Candidate Elimination Algorithms

This repository contains the Python implementation of **Find-S** and **Candidate-Elimination** concept learning algorithms applied to the classic **Enjoy Sports** dataset as part of Machine Learning lab coursework.

---

## 📌 Objectives
* Implement the Find-S algorithm to find the most specific hypothesis consistent with positive training examples.
* Implement the Candidate-Elimination algorithm to output the Version Space bounded by Specific ($S$) and General ($G$) hypotheses.
* Compare and analyze the generated hypotheses from both algorithms.

---

## 📁 Dataset
The algorithms utilize the tabular **Enjoy Sports** dataset comprising 6 predictive attributes:
1. `Sky` (Sunny, Rainy)
2. `AirTemp` (Warm, Cold)
3. `Humidity` (Normal, High)
4. `Wind` (Strong)
5. `Water` (Warm, Cool)
6. `Forecast` (Same, Change)
* **Target Variable:** `EnjoySport` (Yes / No)

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.x installed along with the required libraries:
```bash
pip install numpy pandas
