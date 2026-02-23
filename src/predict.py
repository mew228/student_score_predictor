"""
predict.py - Student Score Predictor
Utility functions to load the trained model and make predictions.
"""

import os
import pickle
import numpy as np
from sklearn.linear_model import LinearRegression

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "linear_model.pkl")


def load_model(path: str = MODEL_PATH) -> LinearRegression:
    """Load and return the pickled Linear Regression model."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at '{path}'.\n"
            "Please run  python src/train.py  first."
        )
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model


def predict_score(hours: float, model: LinearRegression = None) -> float:
    """
    Predict exam score for a given number of study hours.

    Parameters
    ----------
    hours : float  – daily study hours (e.g. 6.5)
    model : LinearRegression (optional) – pass a pre-loaded model to avoid
            repeated disk I/O inside the Streamlit app.

    Returns
    -------
    float – predicted score, clipped to [0, 100]
    """
    if model is None:
        model = load_model()
    X = np.array([[hours]])
    score = model.predict(X)[0]
    return float(np.clip(score, 0, 100))


def get_confidence_range(hours: float, margin: float = 5.0) -> tuple[float, float]:
    """Return a ± margin confidence interval around the predicted score."""
    score = predict_score(hours)
    low  = max(0.0,   score - margin)
    high = min(100.0, score + margin)
    return round(low, 1), round(high, 1)


# ── Quick CLI demo ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    hours = float(input("Enter study hours: "))
    score = predict_score(hours)
    low, high = get_confidence_range(hours)
    print(f"\n📘 Predicted Score : {score:.1f}")
    print(f"📊 Expected Range  : {low} – {high}")
