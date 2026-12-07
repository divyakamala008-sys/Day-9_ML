# Day 9 - Machine Learning I: Regression with Scikit-learn

## Project Overview
This project demonstrates Machine Learning Regression techniques using Python and Scikit-learn.

The main objective is to predict students' final exam scores based on their study hours using Linear Regression and Polynomial Regression.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- VS Code
- Git and GitHub

## Dataset
**File:** `std_scores.csv`

The dataset contains:
- Study_Hours – Number of hours spent studying.
- Final_Score – Student's final exam score.

## Tasks Performed
1. Feature (X) and Target (y) selection.
2. Train-Test Split.
3. Linear Regression.
4. Polynomial Regression.
5. Model Training using Scikit-learn.
6. Model Evaluation using MAE, MSE, RMSE and R-squared.
7. Overfitting and Underfitting analysis.
8. Baseline Model Comparison.
9. Actual vs Predicted Values Visualization.

## Project Structure
```text
Day-9_ML/
│
├── regression.py
├── std_scores.csv
├── README.md
└── .gitignore
```

## How to Run the Project

### Step 1: Install Required Libraries
```bash
pip install pandas numpy matplotlib scikit-learn
```

### Step 2: Run the Python File
```bash
python regression.py
```

## Output
- Linear Regression evaluation metrics.
- Polynomial Regression evaluation metrics.
- Baseline Model comparison.
- Overfitting and Underfitting analysis.
- Actual vs Predicted Scores graph.

## Conclusion
Successfully implemented Linear Regression and Polynomial Regression using Scikit-learn and evaluated model performance using different regression metrics.