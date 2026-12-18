
import pytest

from src.feature_extraction import extract_features


def test_extract_features_returns_dictionary():
    features = extract_features("https://example.com")

    assert isinstance(features, dict)
    assert "url_length" in features
    assert "has_ip_address" in features
    assert "uses_https" in features


def test_https_detection():
    features = extract_features("https://example.com")

    assert features["uses_https"] == 1


def test_ip_address_detection():
    features = extract_features("http://192.168.1.1/login")

    assert features["has_ip_address"] == 1


def test_suspicious_keyword_detection():
    features = extract_features(
        "https://example.com/verify-account"
    )

    assert features["has_suspicious_keyword"] == 1


def test_empty_url_raises_error():
    with pytest.raises(ValueError):
        extract_features("")


def test_non_string_url_raises_error():
    with pytest.raises(TypeError):
        extract_features(None)
