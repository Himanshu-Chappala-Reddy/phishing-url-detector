
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from src.preprocessing import validate_dataset, split_features_target


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.pkl"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "url_features.csv"


def train_model(dataset_path=DATASET_PATH):
    """Train and save a Random Forest phishing URL classifier."""

    data = pd.read_csv(dataset_path)

    data = validate_dataset(data)
    X, y = split_features_target(data)

    if y.nunique() < 2:
        raise ValueError("Training requires both legitimate and phishing URLs.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("MODEL TRAINING COMPLETE")
    print("-" * 35)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print(f"Model saved to: {MODEL_PATH}")

    return model


if __name__ == "__main__":
    train_model()
