"""
Explainable AI (LIME & SHAP) Wrappers for PhishGuard-XAI.

Provides:
  - `PhishLIMEExplainer`: Token-level LIME explanations for text classifiers
    (defaulting to saved `TF-IDF + LR`, or any custom `predict_proba` callable).
  - `URLSHAPExplainer`: Feature-level SHAP explanations for the 14 `URL/Metadata`
    features using `models/baseline_url_xgb.pkl` (or `baseline_url_lr.pkl`).
  - `get_top_suspicious_tokens` & `highlight_email_html`: Helpers for RQ3
    faithfulness evaluation and the Phase 7 Streamlit UI.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import shap
from lime.lime_text import LimeTextExplainer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.url_features import FEATURE_NAMES, URLFeatureExtractor  # noqa: E402


class PhishLIMEExplainer:
    """LIME text explainer returning token attributions toward Phishing (class 1)."""

    def __init__(
        self,
        models_dir: str | Path = "models",
        max_tfidf_chars: int = 1000,
        seed: int = 42,
        predict_proba_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.models_dir = ROOT_DIR / models_dir if not Path(models_dir).is_absolute() else Path(models_dir)
        self.max_tfidf_chars = max_tfidf_chars
        self.seed = seed

        if predict_proba_fn is not None:
            self._predict_proba_fn = predict_proba_fn
        else:
            self.tfidf = joblib.load(self.models_dir / "tfidf_vectorizer.pkl")
            self.clf = joblib.load(self.models_dir / "baseline_tfidf_lr.pkl")
            self._predict_proba_fn = self._default_predict_proba

        self.explainer = LimeTextExplainer(
            class_names=["Safe", "Phishing"],
            random_state=self.seed,
        )

    def _default_predict_proba(self, texts: list[str]) -> np.ndarray:
        sliced = [str(t)[: self.max_tfidf_chars] for t in texts]
        X = self.tfidf.transform(sliced)
        return self.clf.predict_proba(X)

    def predict_phishing_prob(self, text: str) -> float:
        """Return scalar phishing probability P(y=1 | text)."""
        return float(self._predict_proba_fn([text])[0, 1])

    def explain_text(
        self,
        text: str,
        num_features: int = 15,
        num_samples: int = 400,
    ) -> list[tuple[str, float]]:
        """
        Return list of `(token, weight)` sorted by absolute contribution.
        Positive weight pushes toward Phishing (1); negative pushes toward Safe (0).
        """
        exp = self.explainer.explain_instance(
            text_instance=text[: self.max_tfidf_chars],
            classifier_fn=self._predict_proba_fn,
            num_features=num_features,
            num_samples=num_samples,
            labels=(1,),
        )
        return [(tok, float(w)) for tok, w in exp.as_list(label=1)]


class URLSHAPExplainer:
    """SHAP explainer for the 14 URL & email metadata features."""

    def __init__(
        self,
        models_dir: str | Path = "models",
        suspicious_tlds: list[str] | None = None,
        urgency_keywords: list[str] | None = None,
    ) -> None:
        self.models_dir = ROOT_DIR / models_dir if not Path(models_dir).is_absolute() else Path(models_dir)
        self.url_scaler = joblib.load(self.models_dir / "url_scaler.pkl")
        self.url_extractor = URLFeatureExtractor(
            suspicious_tlds=suspicious_tlds,
            urgency_keywords=urgency_keywords,
        )

        xgb_path = self.models_dir / "baseline_url_xgb.pkl"
        lr_path = self.models_dir / "baseline_url_lr.pkl"
        if xgb_path.exists():
            self.model = joblib.load(xgb_path)
            self.explainer = shap.TreeExplainer(self.model)
            self.model_type = "xgboost"
        elif lr_path.exists():
            self.model = joblib.load(lr_path)
            self.explainer = shap.LinearExplainer(
                self.model,
                np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32),
            )
            self.model_type = "logistic_regression"
        else:
            raise FileNotFoundError("Neither baseline_url_xgb.pkl nor baseline_url_lr.pkl found.")

    def explain_email(
        self,
        subject: str = "",
        body: str = "",
        sender: str = "",
        text_combined: str | None = None,
    ) -> list[dict]:
        """Return per-feature raw values and SHAP contributions sorted by |SHAP|."""
        if text_combined is not None and not subject and not body:
            raw_vec = self.url_extractor.transform([text_combined])
        else:
            import pandas as pd

            df = pd.DataFrame([{"subject": subject, "body": body, "sender": sender}])
            raw_vec = self.url_extractor.transform(df)

        scaled_vec = self.url_scaler.transform(raw_vec).astype(np.float32)
        shap_vals = self.explainer.shap_values(scaled_vec)

        if isinstance(shap_vals, list):
            sv = np.asarray(shap_vals[1][0], dtype=np.float64)
        else:
            sv = np.asarray(shap_vals[0], dtype=np.float64)

        items = [
            {
                "feature": fname,
                "raw_value": float(raw_vec[0, idx]),
                "shap_value": float(sv[idx]),
            }
            for idx, fname in enumerate(FEATURE_NAMES)
        ]
        items.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        return items


def get_top_suspicious_tokens(
    token_weights: list[tuple[str, float]],
    k: int = 5,
    positive_only: bool = True,
) -> list[tuple[str, float]]:
    """Extract top-k tokens pushing toward Phishing (weight > 0)."""
    filtered = [
        (tok, w)
        for tok, w in token_weights
        if (w > 0.0 if positive_only else True)
    ]
    filtered.sort(key=lambda x: x[1], reverse=True)
    return filtered[:k]


def highlight_email_html(
    text: str,
    token_weights: list[tuple[str, float]],
    max_chars: int = 2500,
) -> str:
    """
    Render HTML-highlighted email text where phishing-indicative tokens are
    highlighted in red/orange and safe-indicative tokens in green/blue.
    """
    display_text = text[:max_chars]
    weight_map = {tok.lower(): w for tok, w in token_weights}
    max_abs = max((abs(w) for w in weight_map.values()), default=1.0) or 1.0

    # Split preserving whitespace and punctuation
    parts = re.split(r"(\b\w+\b)", display_text)
    rendered: list[str] = []
    for part in parts:
        w = weight_map.get(part.lower())
        escaped = html.escape(part)
        if w is None or abs(w) < 1e-6:
            rendered.append(escaped)
            continue

        intensity = min(0.85, 0.20 + 0.65 * (abs(w) / max_abs))
        if w > 0:
            bg = f"rgba(239, 68, 68, {intensity:.2f})"  # Red tint for phishing
        else:
            bg = f"rgba(34, 197, 94, {intensity:.2f})"  # Green tint for safe
        rendered.append(
            f'<span style="background-color:{bg}; padding:1px 3px; border-radius:3px;" '
            f'title="weight={w:+.4f}">{escaped}</span>'
        )

    return (
        '<div style="font-family:monospace; white-space:pre-wrap; line-height:1.6; '
        'padding:12px; border:1px solid #e5e7eb; border-radius:6px; background:#fafafa;">'
        + "".join(rendered)
        + "</div>"
    )
