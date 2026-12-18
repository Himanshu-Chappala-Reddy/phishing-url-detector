
import joblib
import pandas as pd
from pathlib import Path

from src.feature_extraction import extract_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at: {MODEL_PATH}. "
            "Run python -m src.train first."
        )

    return joblib.load(MODEL_PATH)


def predict_url(url: str):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please provide a valid URL.")

    model = load_model()

    features = extract_features(url)

    input_data = pd.DataFrame([features])

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    phishing_probability = float(probabilities[1])
    legitimate_probability = float(probabilities[0])

    result = {
        "url": url,
        "prediction": (
            "Phishing" if prediction == 1 else "Legitimate"
        ),
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability,
    }

    return result


if __name__ == "__main__":
    test_url = "https://secure-login-example.com/verify-account"

    result = predict_url(test_url)

    print("\nURL:", result["url"])
    print("Prediction:", result["prediction"])
    print(
        "Phishing probability:",
        f"{result['phishing_probability']:.2%}"
    )
    print(
        "Legitimate probability:",
        f"{result['legitimate_probability']:.2%}"
    )
