"""
train.py - Student Score Predictor
Trains a Linear Regression model on study hours vs exam scores,
evaluates performance, and saves the model using pickle.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_scores.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "linear_model.pkl")


def load_data(path: str) -> pd.DataFrame:
    """Load CSV data and validate required columns."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    if "Hours" not in df.columns or "Scores" not in df.columns:
        raise ValueError("CSV must contain 'Hours' and 'Scores' columns.")
    print(f"✅ Loaded {len(df)} records from '{path}'")
    return df


def split_data(df: pd.DataFrame):
    """Split data into train/test sets (80/20)."""
    X = df[["Hours"]].values  # 2-D array required by sklearn
    y = df["Scores"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train) -> LinearRegression:
    """Fit a Linear Regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    print(f"   Coefficient (slope)  : {model.coef_[0]:.4f}")
    print(f"   Intercept            : {model.intercept_:.4f}")
    return model


def evaluate_model(model: LinearRegression, X_test, y_test) -> dict:
    """Return R² and MSE metrics."""
    y_pred = model.predict(X_test)
    r2  = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    print(f"\n📊 Model Evaluation")
    print(f"   R² Score  : {r2:.4f}  ({r2*100:.2f}%)")
    print(f"   MSE       : {mse:.4f}")
    print(f"   RMSE      : {rmse:.4f}")
    return {"r2": r2, "mse": mse, "rmse": rmse}


def save_model(model: LinearRegression, path: str):
    """Persist the trained model to disk using pickle."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n💾 Model saved → {path}")


def plot_regression(model: LinearRegression, df: pd.DataFrame):
    """Generate and save a regression plot."""
    X_all = df[["Hours"]].values
    y_all = df["Scores"].values
    y_line = model.predict(X_all)

    plt.figure(figsize=(9, 5))
    plt.scatter(df["Hours"], df["Scores"],
                color="#4f8ef7", alpha=0.75, edgecolors="white",
                linewidths=0.5, s=60, label="Actual Scores")
    plt.plot(df["Hours"], y_line,
             color="#f74f4f", linewidth=2.5, label="Regression Line")
    plt.xlabel("Study Hours / Day", fontsize=12)
    plt.ylabel("Exam Score", fontsize=12)
    plt.title("Student Score Predictor – Linear Regression", fontsize=14, fontweight="bold")
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join(BASE_DIR, "model", "regression_plot.png")
    plt.savefig(plot_path, dpi=150)
    print(f"📈 Plot saved → {plot_path}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  🎓 Student Score Predictor — Model Training")
    print("=" * 55)

    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(df)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    save_model(model, MODEL_PATH)
    plot_regression(model, df)

    print("\n✅ Training complete. Run the app with:  streamlit run app.py")
