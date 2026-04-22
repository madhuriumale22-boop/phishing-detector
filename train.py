"""
train.py
========
Trains a Random Forest classifier on the phishing dataset and saves
the model + label encoder to disk.

Usage:
    python train.py

Outputs:
    model.pkl           – trained RandomForestClassifier
    label_encoder.pkl   – fitted LabelEncoder (maps 0/1/2 → Safe/Suspicious/Phishing)
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASET_PATH       = "phishing_dataset.csv"
MODEL_PATH         = "model.pkl"
ENCODER_PATH       = "label_encoder.pkl"
TEST_SIZE          = 0.20
RANDOM_STATE       = 42

# Feature columns (must match what feature_extractor.py produces)
FEATURE_COLUMNS = [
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

TARGET_COLUMN = "label"

# Human-readable class names
CLASS_NAMES = ["Safe", "Suspicious", "Phishing"]

# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------


def main():
    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    if not os.path.exists(DATASET_PATH):
        print(f"[ERROR] Dataset not found at '{DATASET_PATH}'.")
        print("    Run  python generate_dataset.py  first.")
        sys.exit(1)

    print(f"[INFO] Loading dataset from '{DATASET_PATH}' ...")
    df = pd.read_csv(DATASET_PATH)
    print(f"    Rows: {len(df)}  |  Columns: {list(df.columns)}")

    # ------------------------------------------------------------------
    # 2. Clean missing values
    # ------------------------------------------------------------------
    missing_before = df.isnull().sum().sum()
    df.dropna(inplace=True)
    missing_after = df.isnull().sum().sum()
    if missing_before:
        print(f"    Dropped rows with missing values: {missing_before - missing_after}")

    # ------------------------------------------------------------------
    # 3. Separate features and target
    # ------------------------------------------------------------------
    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    print(f"\n[INFO] Class distribution:")
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        count = (y == cls_id).sum()
        print(f"    {cls_name} ({cls_id}): {count}")

    # ------------------------------------------------------------------
    # 4. Encode labels (LabelEncoder — also useful if labels are strings)
    # ------------------------------------------------------------------
    le = LabelEncoder()
    le.fit(CLASS_NAMES)          # Fit on ordered class names
    # The raw labels are already integers 0/1/2; LabelEncoder stores the mapping

    # ------------------------------------------------------------------
    # 5. Train/Test split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\n[INFO] Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    # ------------------------------------------------------------------
    # 6. Train RandomForestClassifier
    # ------------------------------------------------------------------
    print("\n[TRAIN] Training Random Forest Classifier ...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # 7. Evaluate
    # ------------------------------------------------------------------
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n[OK] Accuracy: {accuracy:.4f}  ({accuracy * 100:.2f}%)")

    print("\n[REPORT] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    print("[REPORT] Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # ------------------------------------------------------------------
    # 8. Save artefacts
    # ------------------------------------------------------------------
    joblib.dump(model, MODEL_PATH)
    print(f"\n[SAVE] Model saved to '{MODEL_PATH}'")

    joblib.dump(le, ENCODER_PATH)
    print(f"[SAVE] Label encoder saved to '{ENCODER_PATH}'")

    # Save accuracy to a small text file for the Streamlit sidebar
    with open("model_accuracy.txt", "w") as f:
        f.write(f"{accuracy:.4f}")
    print(f"[SAVE] Accuracy written to 'model_accuracy.txt'")

    print("\n[DONE] Training complete.  Run  streamlit run app.py  to start the app.")


if __name__ == "__main__":
    main()
