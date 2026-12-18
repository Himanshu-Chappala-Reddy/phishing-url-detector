
import re
import ipaddress
from urllib.parse import urlparse

import tldextract


SUSPICIOUS_KEYWORDS = [
    "login",
    "verify",
    "account",
    "secure",
    "update",
    "banking",
    "signin",
    "password",
    "confirm",
    "wallet",
    "free",
    "bonus",
]

SHORTENING_SERVICES = [
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "is.gd",
    "buff.ly",
    "ow.ly",
    "shorturl.at",
]


def extract_features(url: str) -> dict:
    """Extract numerical and categorical security features from a URL."""

    if not isinstance(url, str):
        raise TypeError("URL must be a string.")

    url = url.strip()

    if not url:
        raise ValueError("URL cannot be empty.")

    # Add a scheme when the user provides a bare domain.
    normalized_url = (
        url if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url)
        else "http://" + url
    )

    parsed = urlparse(normalized_url)
    hostname = parsed.hostname or ""

    if not hostname:
        raise ValueError("URL must contain a valid hostname.")

    extracted = tldextract.extract(hostname)

    try:
        ipaddress.ip_address(hostname)
        has_ip_address = 1
    except ValueError:
        has_ip_address = 0

    url_lower = url.lower()
    hostname_lower = hostname.lower()

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(parsed.path),
        "count_dots": url.count("."),
        "count_hyphens": url.count("-"),
        "count_underscores": url.count("_"),
        "count_slashes": url.count("/"),
        "count_at": url.count("@"),
        "count_question_marks": url.count("?"),
        "count_equal": url.count("="),
        "count_digits": sum(char.isdigit() for char in url),
        "has_ip_address": has_ip_address,
        "uses_https": int(parsed.scheme.lower() == "https"),
        "has_https_token": int("https" in hostname_lower),
        "subdomain_count": (
            len(extracted.subdomain.split("."))
            if extracted.subdomain else 0
        ),
        "has_suspicious_keyword": int(
            any(keyword in url_lower for keyword in SUSPICIOUS_KEYWORDS)
        ),
        "has_shortening_service": int(
            any(service in hostname_lower for service in SHORTENING_SERVICES)
        ),
        "has_double_slash_in_path": int("//" in parsed.path),
    }

    return features


if __name__ == "__main__":
    sample_url = "https://secure-login-example.com/verify-account"

    print("URL:", sample_url)
    print("\nExtracted Features:")

    for feature, value in extract_features(sample_url).items():
        print(f"{feature}: {value}")
