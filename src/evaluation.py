
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report,
)

from src.preprocessing import (
    validate_dataset,
    split_features_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.pkl"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "url_features.csv"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "evaluation.json"


def evaluate_model():
    data = pd.read_csv(DATASET_PATH)
    data = validate_dataset(data)

    X, y = split_features_target(data)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nMODEL EVALUATION RESULTS")
    print("------------------------")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions))

    print(f"\nMetrics saved to: {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    evaluate_model()
