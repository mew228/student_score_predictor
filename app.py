"""
app.py - Student Score Predictor
Streamlit web application for predicting exam scores based on study hours.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import r2_score, mean_squared_error

# ── Path Setup ─────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "linear_model.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "data", "student_scores.csv")
# Allow imports from src/
sys.path.insert(0, os.path.join(BASE_DIR, "src"))


# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Header banner ── */
.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
}
.hero h1 { color: #e2e8f0; font-size: 2.4rem; margin: 0; }
.hero p  { color: #94a3b8; font-size: 1.05rem; margin: 0.4rem 0 0; }

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    text-align: center;
}
.metric-card .label { color: #94a3b8; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase; }
.metric-card .value { color: #38bdf8; font-size: 1.9rem; font-weight: 700; }

/* ── Prediction box ── */
.prediction-box {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1.5px solid #10b981;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.prediction-box .score { color: #6ee7b7; font-size: 3.2rem; font-weight: 800; }
.prediction-box .range { color: #a7f3d0; font-size: 1rem; margin-top: 0.5rem; }

/* ── Info banner ── */
.info-banner {
    background: #1e293b;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 0.8rem 1.2rem;
    color: #cbd5e1;
    font-size: 0.9rem;
    margin-top: 0.6rem;
}

/* ── Button ── */
div.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.7rem 2rem;
    font-size: 1rem;
    font-weight: 600;
    width: 100%;
    transition: opacity 0.2s;
}
div.stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)


# ── Helper: load model (cached) ────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner=False)
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


def compute_metrics(model, df):
    """R² and RMSE on the full dataset."""
    X = df[["Hours"]].values
    y = df["Scores"].values
    y_pred = model.predict(X)
    r2   = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    return r2, rmse


def build_regression_plot(model, df, highlight_hours=None, highlight_score=None):
    """Return a matplotlib figure with scatter + regression line."""
    X_range = np.linspace(df["Hours"].min(), df["Hours"].max(), 200).reshape(-1, 1)
    y_line  = model.predict(X_range)

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    # Scatter
    ax.scatter(df["Hours"], df["Scores"],
               color="#38bdf8", alpha=0.65, edgecolors="#0f172a",
               linewidths=0.6, s=55, zorder=3, label="Student Data")

    # Regression line
    ax.plot(X_range, y_line, color="#f472b6", linewidth=2.5,
            zorder=4, label="Regression Line")

    # Highlight user prediction
    if highlight_hours is not None and highlight_score is not None:
        ax.scatter([highlight_hours], [highlight_score],
                   color="#facc15", s=160, zorder=5,
                   edgecolors="white", linewidths=1.5,
                   label=f"Your Input ({highlight_hours}h → {highlight_score:.1f})")
        ax.axvline(highlight_hours, color="#facc15", linestyle="--",
                   alpha=0.45, linewidth=1.2)
        ax.axhline(highlight_score, color="#facc15", linestyle="--",
                   alpha=0.45, linewidth=1.2)

    # Aesthetics
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.tick_params(colors="#94a3b8")
    ax.set_xlabel("Study Hours / Day", color="#cbd5e1", fontsize=11)
    ax.set_ylabel("Exam Score",        color="#cbd5e1", fontsize=11)
    ax.set_title("Linear Regression – Study Hours vs Exam Score",
                 color="#e2e8f0", fontsize=13, fontweight="bold", pad=12)
    ax.legend(facecolor="#1e293b", edgecolor="#334155",
              labelcolor="#e2e8f0", fontsize=9)
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.5)
    fig.tight_layout()
    return fig


# ── MAIN UI ───────────────────────────────────────────────────────────────────
def main():
    # ─ Hero ──────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
      <h1>🎓 Student Score Predictor</h1>
      <p>Estimate your exam score based on daily study hours using Linear Regression</p>
    </div>
    """, unsafe_allow_html=True)

    # ─ Load assets ───────────────────────────────────────────────────────────
    model = load_model()
    df    = load_data()

    # ─ Model not trained yet ─────────────────────────────────────────────────
    if model is None:
        st.error(
            "🚫 **No trained model found.**  \n"
            "Please run `python src/train.py` first, then refresh this page."
        )
        st.stop()

    # ─ Metrics row ───────────────────────────────────────────────────────────
    r2, rmse = compute_metrics(model, df) if df is not None else (None, None)

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">R² Accuracy</div>
          <div class="value">{r2*100:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with col_m2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">RMSE (points)</div>
          <div class="value">{rmse:.2f}</div>
        </div>""", unsafe_allow_html=True)
    with col_m3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Training Samples</div>
          <div class="value">{len(df) if df is not None else "—"}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ─ Two-column layout: Input | Result ─────────────────────────────────────
    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        st.subheader("📚 Enter Study Hours")
        hours = st.slider(
            "Daily study hours",
            min_value=0.5,
            max_value=10.0,
            value=5.0,
            step=0.5,
            help="Drag to select the number of hours you study per day"
        )
        st.caption(f"Selected: **{hours} hour{'s' if hours != 1 else ''} / day**")

        predict_clicked = st.button("🔮 Predict Score", use_container_width=True)

    with col_result:
        st.subheader("📊 Prediction Result")
        if predict_clicked or True:          # show live preview on slider move
            predicted = float(np.clip(model.predict([[hours]])[0], 0, 100))
            low  = max(0.0,   predicted - 5)
            high = min(100.0, predicted + 5)

            # Grade label
            if predicted >= 90:   grade = "🏆 Outstanding"
            elif predicted >= 75: grade = "🌟 Excellent"
            elif predicted >= 60: grade = "✅ Good"
            elif predicted >= 45: grade = "📖 Needs Improvement"
            else:                  grade = "⚠️ At Risk"

            st.markdown(f"""
            <div class="prediction-box">
              <div style="color:#a7f3d0;font-size:0.85rem;letter-spacing:0.08em;text-transform:uppercase;">
                Predicted Score
              </div>
              <div class="score">{predicted:.1f}</div>
              <div class="range">⟵ Expected range: {low:.0f} – {high:.0f} ⟶</div>
              <div style="margin-top:0.8rem;font-size:1.25rem;">{grade}</div>
            </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class="info-banner">
              📌 A student studying <strong>{hours}h/day</strong> is predicted to score 
              approximately <strong>{predicted:.1f} / 100</strong>.
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ─ Regression Plot ────────────────────────────────────────────────────────
    st.subheader("📈 Regression Visualization")
    if df is not None:
        predicted_val = float(np.clip(model.predict([[hours]])[0], 0, 100))
        fig = build_regression_plot(model, df,
                                    highlight_hours=hours,
                                    highlight_score=predicted_val)
        st.pyplot(fig, use_container_width=True)
    else:
        st.warning("Dataset not found – cannot draw plot.")

    # ─ Raw Data Expander ─────────────────────────────────────────────────────
    if df is not None:
        with st.expander("🗃️ View Training Dataset"):
            st.dataframe(
                df.style.highlight_max(axis=0, color="#064e3b")
                        .format({"Hours": "{:.1f}", "Scores": "{:.0f}"}),
                use_container_width=True,
                height=300,
            )

    # ─ Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
    <hr>
    <p style="text-align:center;color:#475569;font-size:0.8rem;">
      Built with <strong>scikit-learn</strong> • <strong>Streamlit</strong> • <strong>Matplotlib</strong> &nbsp;|&nbsp; Student Score Predictor
    </p>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
