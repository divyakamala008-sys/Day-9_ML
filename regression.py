
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor


def load_dataset():
    data = pd.read_csv("std_scores.csv")

    X = data[["Study_Hours"]]
    y = data["Final_Score"]

    return X, y


def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("\nLinear Regression Results")
    print("------------------------")
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R-squared:", r2)

    return predictions


def compare_baseline(X_train, y_train, X_test, y_test):
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_mae = mean_absolute_error(y_test, baseline_predictions)

    print("\nBaseline Model")
    print("-------------")
    print("Baseline MAE:", baseline_mae)


def plot_results(y_test, predictions):
    plt.scatter(y_test, predictions, color="blue")

    plt.xlabel("Actual Scores")
    plt.ylabel("Predicted Scores")
    plt.title("Actual vs Predicted Scores")

    plt.show()

X, y = load_dataset()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

poly_model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

poly_model.fit(X_train, y_train)

poly_predictions = poly_model.predict(X_test)

print("\nPolynomial Regression Results")
print("MAE:", mean_absolute_error(y_test, poly_predictions))
print("MSE:", mean_squared_error(y_test, poly_predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, poly_predictions)))
print("R2 Score:", r2_score(y_test, poly_predictions))


model = train_model(X_train, y_train)

predictions = evaluate_model(model, X_test, y_test)

compare_baseline(X_train, y_train, X_test, y_test)

plot_results(y_test, predictions)


from sklearn.metrics import r2_score

train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

train_r2 = r2_score(y_train, train_predictions)
test_r2 = r2_score(y_test, test_predictions)

print("\nOverfitting vs Underfitting")
print("---------------------------")
print("Training R2 Score:", train_r2)
print("Testing R2 Score:", test_r2)

if train_r2 > test_r2 + 0.2:
    print("Model may be Overfitting")
elif train_r2 < 0.5 and test_r2 < 0.5:
    print("Model may be Underfitting")
else:
    print("Model has reasonable performance")

