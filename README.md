# 🛡️ Phishing Website Detection System

A production-ready machine-learning web application that analyses website URLs and predicts whether they are **Safe**, **Suspicious**, or **Phishing** — built with **Streamlit** and **scikit-learn**.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-orange?logo=scikit-learn)

---

## 📋 Table of Contents

- [Features](#-features)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Feature Extraction](#-feature-extraction)
- [Installation](#-installation)
- [Training the Model](#-training-the-model)
- [Running Locally](#-running-locally)
- [Deployment](#-deployment)
- [Example URLs](#-example-urls)
- [Screenshots](#-screenshots)
- [License](#-license)

---

## ✨ Features

| Capability | Description |
|---|---|
| **URL Analysis** | Extracts 11 structural features from any URL |
| **ML Prediction** | Random Forest classifier with ternary output |
| **Risk Indicators** | Rule-based explanations of why a URL is flagged |
| **Probability Chart** | Visual breakdown of Safe / Suspicious / Phishing scores |
| **Domain Parsing** | Shows domain, subdomain, and TLD info |
| **Copyable Report** | One-click copy of the full analysis |
| **Cyber-sec Theme** | Dark SOC-style dashboard with neon accents |

---

## 📂 Project Structure

```
phishing-detector/
│
├── app.py                  # Streamlit dashboard
├── train.py                # Model training pipeline
├── generate_dataset.py     # Synthetic dataset generator
├── feature_extractor.py    # URL → feature vector
├── utils.py                # Helper functions
├── model.pkl               # Trained model (generated)
├── label_encoder.pkl       # Label encoder (generated)
├── model_accuracy.txt      # Accuracy metric (generated)
├── phishing_dataset.csv    # Training data (generated)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── .gitignore
└── .streamlit/
    └── config.toml         # Streamlit configuration
```

---

## 📊 Dataset

The project uses a **synthetically generated dataset** with 10,000 samples across three classes:

| Class | Label | Count |
|---|---|---|
| Safe | 0 | 4,000 |
| Suspicious | 1 | 2,500 |
| Phishing | 2 | 3,500 |

Feature distributions are modelled after real-world phishing URL characteristics. Run `python generate_dataset.py` to create the CSV.

> **Tip:** You can replace `phishing_dataset.csv` with a real dataset from [Kaggle](https://www.kaggle.com/) or [UCI](https://archive.ics.uci.edu/) — just ensure the column names match the 11 features + `label`.

---

## 🔬 Feature Extraction

The `extract_features(url)` function in `feature_extractor.py` converts any URL into an 11-dimensional feature vector:

| # | Feature | Description |
|---|---|---|
| 1 | `url_length` | Total character count of the URL |
| 2 | `dot_count` | Number of `.` characters |
| 3 | `hyphen_count` | Number of `-` characters |
| 4 | `slash_count` | Number of `/` (excluding scheme) |
| 5 | `digit_count` | Count of digit characters |
| 6 | `subdomain_count` | Number of subdomains |
| 7 | `has_at_symbol` | 1 if `@` is present |
| 8 | `has_https` | 1 if scheme is HTTPS |
| 9 | `has_ip_address` | 1 if host is an IP address |
| 10 | `has_suspicious_kw` | 1 if URL contains keywords like *login*, *verify*, *bank* |
| 11 | `uses_shortener` | 1 if domain is a known URL shortener |

Libraries used: `urllib.parse`, `re`, `tldextract`

---

## 🚀 Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/phishing-detector.git
cd phishing-detector

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

```bash
# Step 1 — Generate the dataset
python generate_dataset.py

# Step 2 — Train the model
python train.py
```

This will produce:
- `phishing_dataset.csv` — training data
- `model.pkl` — trained Random Forest model
- `label_encoder.pkl` — label encoder
- `model_accuracy.txt` — test-set accuracy

---

## 🖥️ Running Locally

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push the project to a **GitHub** repository
2. Include `model.pkl`, `label_encoder.pkl`, and `model_accuracy.txt` in the repo (or add a setup script)
3. Go to [share.streamlit.io](https://share.streamlit.io/)
4. Click **New app** → connect your repository
5. Set **Main file path** to `app.py`
6. Click **Deploy** 🚀

> **Note:** Since `.gitignore` excludes model files by default, you'll need to either remove those lines or use [Git LFS](https://git-lfs.com/) for the `.pkl` files.

---

## 🔗 Example URLs

### Safe
- `https://www.google.com`
- `https://github.com`
- `https://openai.com`

### Suspicious / Phishing
- `http://paypal-login-security-update.com`
- `http://verify-bank-account-now.net`
- `http://192.168.1.1/login`
- `http://sub1.sub2.sub3.example-verify-account.com/login?id=123`

---

## 📸 Screenshots

<!-- Add screenshots here after running the app -->

| Dashboard | Analysis Result |
|---|---|
| *screenshot_dashboard.png* | *screenshot_result.png* |

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ using <b>Streamlit</b> &amp; <b>scikit-learn</b>
</p>
