"""
utils.py
========
Helper functions for loading models, validating URLs,
mapping predictions to labels, and formatting output.
"""

import re
from typing import Optional, Tuple

import joblib
import numpy as np
import validators


# ---------------------------------------------------------------------------
# Model & Encoder I/O
# ---------------------------------------------------------------------------

def load_model(path: str = "model.pkl"):
    """Load a trained scikit-learn model from *path*."""
    return joblib.load(path)


def load_label_encoder(path: str = "label_encoder.pkl"):
    """Load a fitted LabelEncoder from *path*."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# URL Validation
# ---------------------------------------------------------------------------

def is_valid_url(url: str) -> bool:
    """Return True if *url* looks like a valid URL.

    Uses the ``validators`` library first; falls back to a simple regex
    check so that bare domains (``example.com``) are also accepted.
    """
    if not url or not url.strip():
        return False

    # Accept URLs with scheme
    if validators.url(url):
        return True

    # Accept bare domains / IPs
    prefixed = "http://" + url
    if validators.url(prefixed):
        return True

    # Last-resort regex for edge cases
    pattern = re.compile(
        r"^(?:https?://)?(?:\d{1,3}\.){3}\d{1,3}(?:[:/].*)?$"
    )
    return bool(pattern.match(url))


# ---------------------------------------------------------------------------
# Prediction Mapping
# ---------------------------------------------------------------------------

# Label definitions
LABEL_MAP = {
    0: "Safe",
    1: "Suspicious",
    2: "Phishing",
}

# Colours used in the Streamlit UI
COLOR_MAP = {
    "Safe":       "#00e676",   # neon green
    "Suspicious": "#ff9100",   # vivid orange
    "Phishing":   "#ff1744",   # vivid red
}

EXPLANATION_MAP = {
    "Safe":       "This URL appears legitimate.",
    "Suspicious": "Some characteristics are unusual — proceed carefully.",
    "Phishing":   "This URL strongly resembles a phishing attempt.",
}

ICON_MAP = {
    "Safe":       "✅",
    "Suspicious": "⚠️",
    "Phishing":   "🚨",
}


def map_prediction(pred_class: int) -> str:
    """Map an integer prediction to a human-readable label."""
    return LABEL_MAP.get(pred_class, "Unknown")


def get_risk_color(label: str) -> str:
    """Return the hex colour string for *label*."""
    return COLOR_MAP.get(label, "#ffffff")


def get_explanation(label: str) -> str:
    """Return the explanation text for *label*."""
    return EXPLANATION_MAP.get(label, "")


def get_icon(label: str) -> str:
    """Return the icon for *label*."""
    return ICON_MAP.get(label, "")


def format_confidence(probability: float) -> str:
    """Format a probability value as a percentage string."""
    return f"{probability * 100:.1f}%"


# ---------------------------------------------------------------------------
# Feature Explanation (rule-based)
# ---------------------------------------------------------------------------

def explain_features(features: list) -> list[str]:
    """Return a list of human-readable warnings based on raw feature values.

    Parameters
    ----------
    features : list
        The 11-element feature vector from ``extract_features()``.

    Returns
    -------
    list[str]
        Plain-English explanations of why the URL may be risky.
    """
    (
        url_length, dot_count, hyphen_count, slash_count, digit_count,
        subdomain_count, has_at, has_https, has_ip, has_kw, uses_short,
    ) = features

    explanations: list[str] = []

    if url_length > 75:
        explanations.append(f"⚠ URL is unusually long ({url_length} characters)")
    if dot_count > 4:
        explanations.append(f"⚠ High number of dots ({dot_count})")
    if hyphen_count > 3:
        explanations.append(f"⚠ Many hyphens in the URL ({hyphen_count})")
    if subdomain_count > 2:
        explanations.append(f"⚠ Uses too many subdomains ({subdomain_count})")
    if has_at:
        explanations.append("⚠ Contains '@' symbol (often used to deceive)")
    if not has_https:
        explanations.append("⚠ Does not use HTTPS")
    if has_ip:
        explanations.append("⚠ Uses an IP address instead of a domain name")
    if has_kw:
        explanations.append("⚠ Contains suspicious keyword (e.g. login, verify, bank)")
    if uses_short:
        explanations.append("⚠ Uses a known URL-shortening service")
    if digit_count > 10:
        explanations.append(f"⚠ High number of digits ({digit_count})")

    if not explanations:
        explanations.append("✓ No suspicious indicators detected")

    return explanations
