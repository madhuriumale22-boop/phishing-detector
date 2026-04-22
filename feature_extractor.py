"""
feature_extractor.py
====================
Extracts numerical features from a given URL for phishing detection.

Features extracted:
  1. url_length          – Total length of the URL
  2. dot_count           – Number of '.' characters
  3. hyphen_count        – Number of '-' characters
  4. slash_count         – Number of '/' characters
  5. digit_count         – Number of digit characters
  6. subdomain_count     – Number of subdomains (e.g. a.b.example.com → 2)
  7. has_at_symbol       – 1 if '@' is present, else 0
  8. has_https           – 1 if scheme is https, else 0
  9. has_ip_address      – 1 if the host looks like an IP address, else 0
 10. has_suspicious_kw   – 1 if URL contains suspicious keywords, else 0
 11. uses_shortener      – 1 if the domain is a known URL shortener, else 0
"""

import re
from urllib.parse import urlparse

import tldextract

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUSPICIOUS_KEYWORDS = [
    "login", "verify", "bank", "secure", "update", "account",
    "confirm", "password", "signin", "ebayisapi", "webscr",
    "submit", "suspend", "restricted", "unlock",
]

SHORTENING_SERVICES = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "is.gd", "buff.ly", "adf.ly", "rebrand.ly", "cutt.ly",
    "shorturl.at", "tiny.cc", "lnkd.in",
]

# Regex pattern that matches IPv4 addresses
_IP_PATTERN = re.compile(
    r"^(?:\d{1,3}\.){3}\d{1,3}$"
)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_features(url: str) -> list:
    """Return a list of 11 numerical features extracted from *url*.

    Parameters
    ----------
    url : str
        The full URL to analyse (e.g. ``https://www.example.com/path``).

    Returns
    -------
    list[int | float]
        A fixed-length list of features used by the ML model.
    """

    # Normalise: add scheme when missing so urlparse works correctly
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed = urlparse(url)
    extracted = tldextract.extract(url)

    # 1. URL length
    url_length = len(url)

    # 2. Dot count
    dot_count = url.count(".")

    # 3. Hyphen count
    hyphen_count = url.count("-")

    # 4. Slash count (exclude the two after scheme)
    slash_count = url.count("/") - 2  # subtract "://"
    slash_count = max(slash_count, 0)

    # 5. Digit count
    digit_count = sum(c.isdigit() for c in url)

    # 6. Subdomain count
    subdomain = extracted.subdomain
    if subdomain:
        subdomain_count = subdomain.count(".") + 1
    else:
        subdomain_count = 0

    # 7. Has '@' symbol
    has_at_symbol = 1 if "@" in url else 0

    # 8. Has HTTPS
    has_https = 1 if parsed.scheme == "https" else 0

    # 9. Has IP address as hostname
    hostname = parsed.hostname or ""
    has_ip_address = 1 if _IP_PATTERN.match(hostname) else 0

    # 10. Contains suspicious keywords
    url_lower = url.lower()
    has_suspicious_kw = 1 if any(kw in url_lower for kw in SUSPICIOUS_KEYWORDS) else 0

    # 11. Uses URL shortening service
    domain_full = f"{extracted.domain}.{extracted.suffix}".lower()
    uses_shortener = 1 if domain_full in SHORTENING_SERVICES else 0

    return [
        url_length,
        dot_count,
        hyphen_count,
        slash_count,
        digit_count,
        subdomain_count,
        has_at_symbol,
        has_https,
        has_ip_address,
        has_suspicious_kw,
        uses_shortener,
    ]


# Feature names (in the same order) — used for display / DataFrame columns
FEATURE_NAMES = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "slash_count",
    "digit_count",
    "subdomain_count",
    "has_at_symbol",
    "has_https",
    "has_ip_address",
    "has_suspicious_kw",
    "uses_shortener",
]
