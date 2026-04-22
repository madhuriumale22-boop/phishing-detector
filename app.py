"""
app.py
======
Streamlit dashboard for the Phishing Website Detection System.

Features a cyber-security SOC-style dark theme with neon highlights,
probability charts, feature tables, and detailed risk explanations.

Usage:
    streamlit run app.py
"""

import os
import pathlib

import numpy as np
import pandas as pd
import streamlit as st
import tldextract

from feature_extractor import extract_features, FEATURE_NAMES
from utils import (
    load_model,
    is_valid_url,
    map_prediction,
    get_risk_color,
    get_explanation,
    get_icon,
    format_confidence,
    explain_features,
    COLOR_MAP,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Phishing Website Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Cyber-security dark theme with neon accents
# ---------------------------------------------------------------------------

st.markdown("""
<style>
/* ---------- Import Google Font ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* ---------- Root variables ---------- */
:root {
    --bg-primary:    #0a0e17;
    --bg-secondary:  #111827;
    --bg-card:       #1a1f2e;
    --border-color:  #2a3042;
    --text-primary:  #e2e8f0;
    --text-secondary:#94a3b8;
    --neon-blue:     #00d4ff;
    --neon-green:    #00e676;
    --neon-orange:   #ff9100;
    --neon-red:      #ff1744;
    --neon-purple:   #b388ff;
}

/* ---------- Global overrides ---------- */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stSidebar"] {
    background-color: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-color) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}

header[data-testid="stHeader"] {
    background-color: var(--bg-primary) !important;
}

/* ---------- Hide default Streamlit branding ---------- */
#MainMenu, footer, header {visibility: hidden;}

/* ---------- Styled title ---------- */
.main-title {
    font-family: 'Inter', sans-serif;
    font-weight: 800;
    font-size: 2.6rem;
    background: linear-gradient(135deg, var(--neon-blue), var(--neon-purple));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0;
    letter-spacing: -0.5px;
}
.sub-title {
    text-align: center;
    color: var(--text-secondary);
    font-size: 1.1rem;
    margin-top: 4px;
    margin-bottom: 2rem;
}

/* ---------- Result card ---------- */
.result-card {
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    margin: 1.5rem auto;
    max-width: 640px;
    box-shadow: 0 0 30px rgba(0,0,0,.5);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,.06);
}
.result-card h2 {
    font-size: 2rem;
    margin: 0 0 8px 0;
    font-family: 'Inter', sans-serif;
    font-weight: 700;
}
.result-card p {
    font-size: 1.05rem;
    margin: 0;
    opacity: .9;
}

/* ---------- Stat pill ---------- */
.stat-pill {
    display: inline-block;
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 12px 20px;
    margin: 6px;
    min-width: 120px;
    text-align: center;
}
.stat-pill .label {
    font-size: .78rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1px;
}
.stat-pill .value {
    font-size: 1.4rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
}

/* ---------- Info panels ---------- */
.info-panel {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 14px;
}
.info-panel h4 {
    margin: 0 0 10px 0;
    color: var(--neon-blue);
    font-weight: 600;
}

/* ---------- Feature table ---------- */
.feature-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', monospace;
    font-size: .88rem;
}
.feature-table th {
    text-align: left;
    padding: 10px 14px;
    background: rgba(0,212,255,.08);
    color: var(--neon-blue);
    border-bottom: 1px solid var(--border-color);
}
.feature-table td {
    padding: 9px 14px;
    border-bottom: 1px solid rgba(255,255,255,.04);
    color: var(--text-primary);
}
.feature-table tr:hover td {
    background: rgba(255,255,255,.03);
}

/* ---------- Probability bars ---------- */
.prob-bar-wrap {
    margin-bottom: 10px;
}
.prob-bar-label {
    font-size: .85rem;
    margin-bottom: 4px;
    font-weight: 500;
}
.prob-bar-outer {
    background: var(--bg-card);
    border-radius: 8px;
    height: 26px;
    overflow: hidden;
    border: 1px solid var(--border-color);
}
.prob-bar-inner {
    height: 100%;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: .78rem;
    font-weight: 600;
    color: #fff;
    transition: width .5s ease;
}

/* ---------- Warning list ---------- */
.warning-item {
    padding: 8px 14px;
    margin-bottom: 6px;
    border-radius: 8px;
    background: rgba(255,145,0,.06);
    border-left: 3px solid var(--neon-orange);
    font-size: .92rem;
}
.safe-item {
    border-left-color: var(--neon-green);
    background: rgba(0,230,118,.06);
}

/* ---------- Sidebar styling ---------- */
.sidebar-section {
    background: rgba(0,212,255,.04);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    border: 1px solid rgba(0,212,255,.12);
}
.sidebar-section h4 {
    color: var(--neon-blue);
    margin: 0 0 8px 0;
    font-size: .95rem;
}
.sidebar-section p, .sidebar-section li {
    font-size: .85rem;
    color: var(--text-secondary);
    line-height: 1.6;
}

/* ---------- URL Preview Card ---------- */
.url-preview {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 12px 0;
    font-family: 'JetBrains Mono', monospace;
}
.url-preview .scheme { color: var(--neon-green); }
.url-preview .domain { color: var(--neon-blue); font-weight: 600; }
.url-preview .path   { color: var(--text-secondary); }

/* ---------- Streamlit widget overrides ---------- */
[data-testid="stTextInput"] input {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: .95rem !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--neon-blue) !important;
    box-shadow: 0 0 0 2px rgba(0,212,255,.2) !important;
}

button[kind="primary"], .stButton > button {
    background: linear-gradient(135deg, #0066ff, #00d4ff) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 28px !important;
    font-weight: 600 !important;
    font-size: .95rem !important;
    transition: transform .15s, box-shadow .15s !important;
}
button[kind="primary"]:hover, .stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(0,212,255,.35) !important;
}

div[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
}

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border-color); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load model (cached)
# ---------------------------------------------------------------------------

@st.cache_resource
def _load_model():
    model_path = pathlib.Path(__file__).parent / "model.pkl"
    if not model_path.exists():
        return None
    return load_model(str(model_path))


@st.cache_data
def _load_accuracy():
    acc_path = pathlib.Path(__file__).parent / "model_accuracy.txt"
    if acc_path.exists():
        return float(acc_path.read_text().strip())
    return None

model = _load_model()
accuracy = _load_accuracy()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div class="sidebar-section">
        <h4>🛡️ About</h4>
        <p>
        This system uses a <b>Random Forest</b> machine-learning model trained
        on URL-based features to classify websites as
        <span style="color:#00e676"><b>Safe</b></span>,
        <span style="color:#ff9100"><b>Suspicious</b></span>, or
        <span style="color:#ff1744"><b>Phishing</b></span>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if accuracy is not None:
        st.markdown(f"""
        <div class="sidebar-section">
            <h4>📊 Model Performance</h4>
            <p style="font-size:1.8rem;font-weight:800;color:#00e676;margin:4px 0;
                      font-family:'JetBrains Mono',monospace;">
                {accuracy * 100:.1f}%
            </p>
            <p>Test-set accuracy</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <h4>📋 Instructions</h4>
        <ol>
            <li>Enter a full URL in the input box</li>
            <li>Click <b>Analyze URL</b></li>
            <li>Review the prediction, confidence, and risk details</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <h4>🔗 Example URLs</h4>
        <p><b style="color:#00e676">Safe:</b></p>
        <ul>
            <li>https://www.google.com</li>
            <li>https://github.com</li>
            <li>https://openai.com</li>
        </ul>
        <p><b style="color:#ff1744">Phishing-like:</b></p>
        <ul>
            <li>http://paypal-login-security-update.com</li>
            <li>http://verify-bank-account-now.net</li>
            <li>http://192.168.1.1/login</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown('<h1 class="main-title">🛡️ Phishing Website Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Analyze whether a website URL may be malicious or phishing.</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Check if model is available
# ---------------------------------------------------------------------------

if model is None:
    st.error(
        "⚠️ **Model not found.** Please run the training pipeline first:\n\n"
        "```bash\n"
        "python generate_dataset.py\n"
        "python train.py\n"
        "```"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Main input
# ---------------------------------------------------------------------------

col_input, col_btn = st.columns([4, 1])

with col_input:
    url_input = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com",
        label_visibility="collapsed",
    )

with col_btn:
    analyze_clicked = st.button("🔍  Analyze URL", use_container_width=True)

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

if analyze_clicked:
    # Validate
    if not url_input or not url_input.strip():
        st.warning("Please enter a URL to analyze.")
        st.stop()

    if not is_valid_url(url_input.strip()):
        st.error("❌ The URL you entered doesn't appear to be valid. Please check and try again.")
        st.stop()

    url = url_input.strip()

    # Extract features
    features = extract_features(url)

    # Predict
    features_arr = np.array(features).reshape(1, -1)
    prediction = model.predict(features_arr)[0]
    probabilities = model.predict_proba(features_arr)[0]

    label = map_prediction(prediction)
    color = get_risk_color(label)
    explanation = get_explanation(label)
    icon = get_icon(label)
    confidence = probabilities[prediction]

    # Parse domain info
    ext = tldextract.extract(url)

    # ---- Result Card ----
    st.markdown(f"""
    <div class="result-card" style="background: linear-gradient(135deg,
         {color}15, {color}08); border: 1px solid {color}40;">
        <h2 style="color:{color};">{icon}  {label}</h2>
        <p>{explanation}</p>
    </div>
    """, unsafe_allow_html=True)

    # ---- Stat pills ----
    st.markdown(f"""
    <div style="text-align:center; margin-bottom: 1.5rem;">
        <div class="stat-pill">
            <div class="label">Prediction</div>
            <div class="value" style="color:{color}">{label}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Confidence</div>
            <div class="value" style="color:{color}">{format_confidence(confidence)}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Features</div>
            <div class="value" style="color:var(--neon-blue)">{len(features)}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---- Two-column layout ----
    col_left, col_right = st.columns(2)

    # -- Probability bars --
    with col_left:
        st.markdown('<div class="info-panel"><h4>📊 Class Probabilities</h4>', unsafe_allow_html=True)
        class_names = ["Safe", "Suspicious", "Phishing"]
        class_colors = [COLOR_MAP[c] for c in class_names]
        for i, (name, prob, clr) in enumerate(zip(class_names, probabilities, class_colors)):
            pct = prob * 100
            st.markdown(f"""
            <div class="prob-bar-wrap">
                <div class="prob-bar-label" style="color:{clr}">{name}</div>
                <div class="prob-bar-outer">
                    <div class="prob-bar-inner" style="width:{max(pct, 2):.1f}%;background:{clr};">
                        {pct:.1f}%
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # -- Warnings / Explanations --
    with col_right:
        st.markdown('<div class="info-panel"><h4>🔎 Risk Indicators</h4>', unsafe_allow_html=True)
        warnings = explain_features(features)
        for w in warnings:
            css_class = "safe-item" if w.startswith("✓") else "warning-item"
            st.markdown(f'<div class="{css_class}">{w}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- URL Preview Card ----
    st.markdown("---")
    from urllib.parse import urlparse
    parsed = urlparse(url if url.startswith("http") else f"http://{url}")
    st.markdown(f"""
    <div class="url-preview">
        <span class="scheme">{parsed.scheme}://</span><span class="domain">{parsed.netloc}</span><span class="path">{parsed.path}{('?' + parsed.query) if parsed.query else ''}</span>
    </div>
    """, unsafe_allow_html=True)

    # ---- Domain info pills ----
    st.markdown(f"""
    <div style="text-align:center; margin: 1rem 0;">
        <div class="stat-pill">
            <div class="label">Domain</div>
            <div class="value" style="color:var(--neon-blue);font-size:1rem">{ext.domain or 'N/A'}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Subdomain</div>
            <div class="value" style="color:var(--neon-purple);font-size:1rem">{ext.subdomain or '—'}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Suffix</div>
            <div class="value" style="color:var(--neon-orange);font-size:1rem">{ext.suffix or '—'}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---- Feature table (Technical Details) ----
    with st.expander("🔬  Show Technical Details"):
        feature_descriptions = {
            "url_length":       "Total URL character count",
            "dot_count":        "Number of '.' characters",
            "hyphen_count":     "Number of '-' characters",
            "slash_count":      "Number of '/' (excl. scheme)",
            "digit_count":      "Number of digit characters",
            "subdomain_count":  "Number of subdomains",
            "has_at_symbol":    "Contains '@'",
            "has_https":        "Uses HTTPS",
            "has_ip_address":   "Host is an IP address",
            "has_suspicious_kw":"Contains suspicious keyword",
            "uses_shortener":   "Uses URL shortener",
        }
        rows_html = ""
        for name, val in zip(FEATURE_NAMES, features):
            desc = feature_descriptions.get(name, "")
            display_val = "Yes" if (name.startswith("has_") or name.startswith("uses_")) and val == 1 else \
                          "No"  if (name.startswith("has_") or name.startswith("uses_")) and val == 0 else str(val)
            rows_html += f"<tr><td>{name}</td><td>{desc}</td><td><b>{display_val}</b></td></tr>"

        st.markdown(f"""
        <table class="feature-table">
            <thead>
                <tr><th>Feature</th><th>Description</th><th>Value</th></tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        """, unsafe_allow_html=True)

    # ---- Copyable report ----
    with st.expander("📋  Copyable Report Summary"):
        report_lines = [
            f"Phishing Detection Report",
            f"{'=' * 40}",
            f"URL:         {url}",
            f"Prediction:  {label}",
            f"Confidence:  {format_confidence(confidence)}",
            f"Domain:      {ext.domain}.{ext.suffix}",
            f"Subdomain:   {ext.subdomain or 'None'}",
            f"",
            f"Risk Indicators:",
        ]
        for w in warnings:
            report_lines.append(f"  {w}")
        report_lines += [
            f"",
            f"Feature Vector:",
        ]
        for name, val in zip(FEATURE_NAMES, features):
            report_lines.append(f"  {name}: {val}")

        report_text = "\n".join(report_lines)
        st.code(report_text, language="text")
