
import pytest

from src import predict


class FakeModel:
    def predict(self, data):
        return [1]

    def predict_proba(self, data):
        return [[0.1, 0.9]]


def test_predict_url_returns_phishing(monkeypatch):
    monkeypatch.setattr(
        predict,
        "load_model",
        lambda: FakeModel()
    )

    result = predict.predict_url(
        "https://example.com/login"
    )

    assert result["prediction"] == "Phishing"
    assert result["phishing_probability"] == 0.9
    assert result["legitimate_probability"] == 0.1


def test_predict_url_rejects_empty_input():
    with pytest.raises(ValueError):
        predict.predict_url("")
