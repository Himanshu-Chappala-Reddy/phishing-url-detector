
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Make the project root importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_url

METRICS_PATH = (
    PROJECT_ROOT / "results" / "metrics" / "evaluation.json"
)

st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Phishing URL Detection System")
st.write(
    "Enter a URL to analyse its characteristics and receive "
    "a machine-learning prediction."
)

st.info(
    "Educational cybersecurity project. Predictions are not "
    "a guarantee that a website is safe or malicious."
)

# URL prediction section
st.header("🔍 Analyse a URL")

url = st.text_input(
    "Enter URL",
    placeholder="https://example.com",
)

if st.button("Analyse URL", type="primary"):
    if not url.strip():
        st.warning("Please enter a URL.")
    else:
        try:
            result = predict_url(url)

            st.subheader("Prediction result")

            if result["prediction"] == "Phishing":
                st.error("⚠️ Potential phishing URL detected.")
            else:
                st.success("✅ Model classified this URL as legitimate.")

            col1, col2 = st.columns(2)

            col1.metric(
                "Phishing probability",
                f"{result['phishing_probability']:.2%}",
            )

            col2.metric(
                "Legitimate probability",
                f"{result['legitimate_probability']:.2%}",
            )

            probability_data = pd.DataFrame({
                "Classification": ["Legitimate", "Phishing"],
                "Probability": [
                    result["legitimate_probability"],
                    result["phishing_probability"],
                ],
            })

            fig = px.bar(
                probability_data,
                x="Classification",
                y="Probability",
                color="Classification",
                range_y=[0, 1],
                title="Prediction probabilities",
            )

            st.plotly_chart(fig, width="stretch")

        except (ValueError, TypeError, FileNotFoundError) as error:
            st.error(f"Unable to analyse URL: {error}")

# Model evaluation section
st.divider()
st.header("📊 Model Evaluation")

if METRICS_PATH.exists():
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['precision']:.2%}")
    col3.metric("Recall", f"{metrics['recall']:.2%}")
    col4.metric("F1-score", f"{metrics['f1_score']:.2%}")
    col5.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")

    st.subheader("Confusion Matrix")

    matrix = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual Legitimate", "Actual Phishing"],
        columns=["Predicted Legitimate", "Predicted Phishing"],
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        aspect="auto",
        title="Confusion Matrix",
        labels={
            "x": "Predicted classification",
            "y": "Actual classification",
            "color": "Number of URLs",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.warning(
        "Evaluation metrics not found. Run "
        "'python -m src.evaluation' first."
    )

st.divider()

st.caption(
    "Built with Python, Scikit-learn, Pandas, Plotly and Streamlit."
)
