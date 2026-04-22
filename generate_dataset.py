"""
generate_dataset.py
===================
Generates a synthetic phishing-website dataset (``phishing_dataset.csv``)
that contains URL-level features and a ternary label:

    0 = Safe
    1 = Suspicious
    2 = Phishing

Run once before ``train.py`` to create the CSV:

    python generate_dataset.py
"""

import random
import string
import csv

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_SAFE        = 4000
NUM_SUSPICIOUS  = 2500
NUM_PHISHING    = 3500
TOTAL           = NUM_SAFE + NUM_SUSPICIOUS + NUM_PHISHING

OUTPUT_FILE     = "phishing_dataset.csv"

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
    "label",
]

# ---------------------------------------------------------------------------
# Generators for each class
# ---------------------------------------------------------------------------

def _rand_int(low, high):
    return random.randint(low, high)

def _rand_choice(p):
    return 1 if random.random() < p else 0


def generate_safe() -> list:
    """Feature vector typical of a legitimate / safe URL."""
    return [
        _rand_int(15, 50),    # url_length (short)
        _rand_int(1, 3),      # dot_count
        _rand_int(0, 1),      # hyphen_count
        _rand_int(0, 3),      # slash_count
        _rand_int(0, 4),      # digit_count
        _rand_int(0, 1),      # subdomain_count
        0,                    # has_at_symbol  (almost never)
        1,                    # has_https      (almost always)
        0,                    # has_ip_address (no)
        _rand_choice(0.02),   # has_suspicious_kw (rare)
        0,                    # uses_shortener
        0,                    # label
    ]


def generate_suspicious() -> list:
    """Feature vector that sits between safe and phishing."""
    return [
        _rand_int(40, 80),    # url_length (medium)
        _rand_int(2, 5),      # dot_count
        _rand_int(1, 4),      # hyphen_count
        _rand_int(1, 5),      # slash_count
        _rand_int(2, 8),      # digit_count
        _rand_int(1, 3),      # subdomain_count
        _rand_choice(0.10),   # has_at_symbol
        _rand_choice(0.50),   # has_https
        _rand_choice(0.15),   # has_ip_address
        _rand_choice(0.40),   # has_suspicious_kw
        _rand_choice(0.10),   # uses_shortener
        1,                    # label
    ]


def generate_phishing() -> list:
    """Feature vector typical of a phishing URL."""
    return [
        _rand_int(60, 150),   # url_length (long)
        _rand_int(3, 10),     # dot_count
        _rand_int(2, 8),      # hyphen_count
        _rand_int(2, 8),      # slash_count
        _rand_int(5, 20),     # digit_count
        _rand_int(2, 6),      # subdomain_count
        _rand_choice(0.25),   # has_at_symbol
        _rand_choice(0.15),   # has_https
        _rand_choice(0.40),   # has_ip_address
        _rand_choice(0.75),   # has_suspicious_kw
        _rand_choice(0.20),   # uses_shortener
        2,                    # label
    ]

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    random.seed(42)
    np.random.seed(42)

    rows: list[list] = []

    for _ in range(NUM_SAFE):
        rows.append(generate_safe())

    for _ in range(NUM_SUSPICIOUS):
        rows.append(generate_suspicious())

    for _ in range(NUM_PHISHING):
        rows.append(generate_phishing())

    # Shuffle so classes aren't in contiguous blocks
    random.shuffle(rows)

    # Write to CSV
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_NAMES)
        writer.writerows(rows)

    print(f"[OK] Dataset saved to '{OUTPUT_FILE}'  ({TOTAL} rows)")
    print(f"     Safe: {NUM_SAFE}  |  Suspicious: {NUM_SUSPICIOUS}  |  Phishing: {NUM_PHISHING}")


if __name__ == "__main__":
    main()
