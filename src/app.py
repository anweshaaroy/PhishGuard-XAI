"""
PhishGuard-XAI: Interactive Streamlit Demo Application.

Provides live phishing email classification, calibrated risk scoring,
LIME token-level HTML highlighting, and SHAP URL/metadata feature breakdown.
Supports both Fast CPU Mode (`TF-IDF + URL + LR`) and `DistilBERT + URL Late Fusion`
when `models/distilbert_best/` is present locally.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.url_features import FEATURE_NAMES, extract_email_features  # noqa: E402
from src.explainer import (  # noqa: E402
    PhishLIMEExplainer,
    URLSHAPExplainer,
    get_top_suspicious_tokens,
    highlight_email_html,
)

st.set_page_config(
    page_title="PhishGuard-XAI",
    page_icon="🛡️",
    layout="wide",
)

SAMPLE_EMAILS = {
    "phishing": {
        "subject": "URGENT: Your Account Has Been Suspended - Verify Immediately!",
        "sender": "security-alert@account-verify-now.xyz",
        "body": (
            "Dear Customer,\n\n"
            "We detected unauthorized login attempts on your banking account. "
            "Your access has been temporarily limited. Please verify your password and "
            "billing details immediately at http://192.168.45.12/login@secure-bank.xyz/verify-now "
            "or your account will be permanently locked within 24 hours!\n\n"
            "Click here to confirm: http://bit.ly/3xPhishTest\n"
            "Security Support Team"
        ),
    },
    "legitimate": {
        "subject": "Q4 Architecture Review & Meeting Notes",
        "sender": "alice.johnson@company.com",
        "body": (
            "Hi Team,\n\n"
            "Thanks for joining today's architecture review. I have uploaded the updated "
            "slides and action items to our internal portal: https://docs.company.com/q4-review.\n\n"
            "Please add your comments before Friday afternoon.\n\n"
            "Best regards,\nAlice"
        ),
    },
    "evasion": {
        "subject": "Action Required: V\u200be\u200br\u200bi\u200bf\u200by your p@ssw0rd u r g e n t l y",
        "sender": "support@billing-update.top",
        "body": (
            "H\u0435llo User,\n\n"
            "Your @cc0unt s\u0435curity certificate is about to 3xp1r3. "
            "To avoid service interruption, c\u043enf1rm your l0g1n credentials at "
            "https://portal-update-auth.top/confirm-session?id=84920.\n\n"
            "Thank you,\nAccount Services"
        ),
    },
}


@st.cache_resource
def load_config() -> dict:
    with open(ROOT_DIR / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_resource
def load_baseline_artifacts():
    models_dir = ROOT_DIR / "models"
    tfidf = joblib.load(models_dir / "tfidf_vectorizer.pkl")
    url_scaler = joblib.load(models_dir / "url_scaler.pkl")
    clf_comb_lr = joblib.load(models_dir / "baseline_tfidf_url_lr.pkl")
    return tfidf, url_scaler, clf_comb_lr


@st.cache_resource
def load_distilbert_artifacts():
    ckpt_dir = ROOT_DIR / "models" / "distilbert_best"
    fusion_path = ROOT_DIR / "models" / "fusion_model.pkl"
    if not (ckpt_dir.exists() and fusion_path.exists()):
        return None
    fusion_bundle = joblib.load(fusion_path)
    if fusion_bundle.get("text_source") != "DistilBERT":
        return None
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    model.eval()
    return tokenizer, model, device, fusion_bundle


@st.cache_resource
def load_explainers(_cfg: dict):
    url_cfg = _cfg.get("url_features", {})
    lime_exp = PhishLIMEExplainer(models_dir="models", max_tfidf_chars=1000, seed=42)
    shap_exp = URLSHAPExplainer(
        models_dir="models",
        suspicious_tlds=url_cfg.get("suspicious_tlds"),
        urgency_keywords=url_cfg.get("urgency_keywords"),
    )
    return lime_exp, shap_exp


def predict_email(
    subject: str,
    body: str,
    sender: str,
    use_distilbert: bool,
    cfg: dict,
) -> tuple[float, dict[str, float], str, float]:
    """Run inference and return `(phishing_prob, url_features_dict, model_used, latency_ms)`."""
    url_cfg = cfg.get("url_features", {})
    feat_dict = extract_email_features(
        subject=subject,
        body=body,
        sender=sender,
        suspicious_tlds=url_cfg.get("suspicious_tlds"),
        urgency_keywords=url_cfg.get("urgency_keywords"),
    )
    raw_url = np.asarray([[feat_dict[k] for k in FEATURE_NAMES]], dtype=np.float32)
    full_text = f"{subject} {body}".strip()

    t0 = time.perf_counter()
    db_artifacts = load_distilbert_artifacts() if use_distilbert else None

    if db_artifacts is not None:
        import torch

        tokenizer, db_model, device, fusion_bundle = db_artifacts
        enc = tokenizer(
            full_text,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = db_model(**enc).logits
            p_text = float(torch.softmax(logits, dim=-1)[0, 1].cpu().item())

        t_logit = np.array([[logit(np.clip(p_text, 1e-6, 1.0 - 1e-6))]], dtype=np.float32)
        u_scaled = fusion_bundle["url_scaler"].transform(raw_url).astype(np.float32)
        X_meta = np.hstack([t_logit, u_scaled])
        T = float(fusion_bundle.get("temperature", 1.0))
        prob = float(expit(fusion_bundle["meta_clf"].decision_function(X_meta)[0] / T))
        model_used = f"DistilBERT + URL Late Fusion (T={T:.2f})"
    else:
        tfidf, url_scaler, clf_comb_lr = load_baseline_artifacts()
        X_tf = tfidf.transform([full_text[:1000]])
        X_u = url_scaler.transform(raw_url).astype(np.float32)
        X_comb = hstack([X_tf, csr_matrix(X_u)], format="csr")
        # Apply temperature scaling T=0.5573 measured in RQ4
        raw_logit = float(clf_comb_lr.decision_function(X_comb)[0])
        prob = float(expit(raw_logit / 0.5573))
        model_used = "TF-IDF + URL + LogisticRegression (Calibrated)"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return prob, feat_dict, model_used, latency_ms


def risk_badge(prob: float) -> tuple[str, str]:
    if prob >= 0.70:
        return "HIGH RISK", "#dc2626"
    if prob >= 0.30:
        return "MEDIUM RISK", "#d97706"
    return "LOW RISK", "#16a34a"


def main() -> None:
    cfg = load_config()
    lime_exp, shap_exp = load_explainers(cfg)
    db_available = (ROOT_DIR / "models" / "distilbert_best").exists()

    st.title("🛡️ PhishGuard-XAI: Explainable Phishing Email Classifier")
    st.caption(
        "Multi-modal phishing detection combining text representations, `tldextract` URL/sender "
        "metadata, LIME/SHAP explainability, and Temperature-Scaled uncertainty calibration."
    )

    with st.sidebar:
        st.header("⚙️ Model & XAI Settings")
        fast_cpu_mode = st.toggle(
            "Fast CPU Mode (TF-IDF + URL + LR)",
            value=not db_available,
            help="Uses TF-IDF + URL + LR (~2 ms/email). Turn off to use DistilBERT + URL Fusion if available.",
        )
        if not db_available and not fast_cpu_mode:
            st.warning("Local DistilBERT checkpoint not found; falling back to TF-IDF + URL + LR.")

        lime_samples = st.slider("LIME Perturbation Samples", min_value=100, max_value=600, value=300, step=50)
        top_k_tokens = st.slider("Top-k Suspicious Tokens", min_value=3, max_value=15, value=8, step=1)
        st.markdown("---")
        st.markdown("**Risk Tiers (Calibrated Prob):**")
        st.markdown("- 🟢 **Low:** `< 0.30`\n- 🟠 **Medium:** `0.30 – 0.70`\n- 🔴 **High:** `≥ 0.70`")

    # Initialize session state for preset loading
    if "subject" not in st.session_state:
        st.session_state.subject = SAMPLE_EMAILS["phishing"]["subject"]
        st.session_state.sender = SAMPLE_EMAILS["phishing"]["sender"]
        st.session_state.body = SAMPLE_EMAILS["phishing"]["body"]

    st.subheader("📧 Email Input & Presets")
    c1, c2, c3 = st.columns(3)
    if c1.button("🚨 Load Phishing Example", use_container_width=True):
        st.session_state.subject = SAMPLE_EMAILS["phishing"]["subject"]
        st.session_state.sender = SAMPLE_EMAILS["phishing"]["sender"]
        st.session_state.body = SAMPLE_EMAILS["phishing"]["body"]
    if c2.button("✅ Load Legitimate Example", use_container_width=True):
        st.session_state.subject = SAMPLE_EMAILS["legitimate"]["subject"]
        st.session_state.sender = SAMPLE_EMAILS["legitimate"]["sender"]
        st.session_state.body = SAMPLE_EMAILS["legitimate"]["body"]
    if c3.button("🕵️ Load Obfuscated Evasion Example", use_container_width=True):
        st.session_state.subject = SAMPLE_EMAILS["evasion"]["subject"]
        st.session_state.sender = SAMPLE_EMAILS["evasion"]["sender"]
        st.session_state.body = SAMPLE_EMAILS["evasion"]["body"]

    col_subj, col_snd = st.columns([2, 1])
    subject = col_subj.text_input("Email Subject", key="subject")
    sender = col_snd.text_input("Sender Address (Optional)", key="sender")
    body = st.text_area("Email Body", height=180, key="body")

    if st.button("🔍 Analyze Email", type="primary", use_container_width=True):
        if not (subject.strip() or body.strip()):
            st.error("Please enter an email subject or body to analyze.")
            return

        with st.spinner("Running multi-modal inference and LIME/SHAP explanations..."):
            prob, feat_dict, model_used, latency_ms = predict_email(
                subject=subject,
                body=body,
                sender=sender,
                use_distilbert=not fast_cpu_mode,
                cfg=cfg,
            )
            full_text = f"{subject} {body}".strip()
            token_weights = lime_exp.explain_text(
                full_text, num_features=max(12, top_k_tokens), num_samples=lime_samples
            )
            shap_items = shap_exp.explain_email(subject=subject, body=body, sender=sender)

        label_str = "PHISHING" if prob >= 0.5 else "SAFE"
        tier_label, tier_color = risk_badge(prob)

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediction", label_str)
        m2.metric("Calibrated Phishing Prob", f"{prob:.2%}")
        m3.markdown(
            f"**Risk Level**<br><span style='background:{tier_color}; color:white; "
            f"padding:4px 10px; border-radius:6px; font-weight:600;'>{tier_label}</span>",
            unsafe_allow_html=True,
        )
        m4.metric("Inference Latency", f"{latency_ms:.1f} ms")
        st.caption(f"Active Model: **{model_used}**")
        st.progress(min(max(prob, 0.0), 1.0))

        left_col, right_col = st.columns([1.25, 1.0])

        with left_col:
            st.subheader("🔎 LIME Token-Level Explanation")
            st.caption("Red highlights push toward **Phishing**; green highlights push toward **Safe**.")
            html_view = highlight_email_html(full_text, token_weights)
            st.markdown(html_view, unsafe_allow_html=True)

            top_sus = get_top_suspicious_tokens(token_weights, k=top_k_tokens, positive_only=True)
            if top_sus:
                st.markdown("**Top Suspicious Tokens:**")
                tok_df = pd.DataFrame(top_sus, columns=["Token", "LIME Weight"])
                st.dataframe(tok_df, use_container_width=True, hide_index=True)

        with right_col:
            st.subheader("🌐 URL & Metadata Risk Breakdown (SHAP)")
            shap_df = pd.DataFrame(shap_items)
            shap_df.columns = ["Feature", "Value", "SHAP Contribution"]
            st.dataframe(
                shap_df.style.format({"Value": "{:.3f}", "SHAP Contribution": "{:+.4f}"}),
                use_container_width=True,
                hide_index=True,
                height=420,
            )


if __name__ == "__main__":
    main()
