"""
URL & Metadata Feature Extraction for PhishGuard-XAI.

Extracts 14 structured URL and lexical/metadata features from email text
(`subject` + `body` + optional `sender` or `text_combined`) using
`tldextract` (offline bundled PSL) and regular expressions.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import tldextract

# Offline-safe tldextract instance (uses bundled Public Suffix List without network calls)
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

DEFAULT_SUSPICIOUS_TLDS: tuple[str, ...] = (
    ".xyz",
    ".top",
    ".ru",
    ".tk",
    ".ml",
    ".ga",
    ".cf",
    ".gq",
    ".zip",
    ".click",
    ".loan",
)

DEFAULT_URGENCY_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "immediately",
    "verify",
    "suspended",
    "suspend",
    "account",
    "password",
    "security",
    "alert",
    "confirm",
    "update",
    "expire",
    "expired",
    "unauthorized",
    "limited",
    "click",
    "login",
    "bank",
    "invoice",
    "locked",
)

FEATURE_NAMES: list[str] = [
    "url_count",
    "avg_url_len",
    "max_url_len",
    "max_subdomain_depth",
    "has_ip_url",
    "has_at_symbol",
    "has_suspicious_tld",
    "num_digits_in_urls",
    "num_hyphens_in_urls",
    "urgency_keyword_count",
    "subject_len",
    "body_len",
    "uppercase_ratio",
    "exclamation_count",
]

# Matches http(s)://... or www.... URLs
_URL_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\)\]]+",
    re.IGNORECASE,
)

# Matches IPv4 host inside URL (e.g., http://192.168.1.1/login)
_IPV4_REGEX = re.compile(
    r"^(?:https?://)?(?:\d{1,3}\.){3}\d{1,3}(?:[:/]|$)"
)


def _normalize_tld_set(suspicious_tlds: Iterable[str] | None) -> set[str]:
    tlds = suspicious_tlds if suspicious_tlds is not None else DEFAULT_SUSPICIOUS_TLDS
    return {t.lower().lstrip(".") for t in tlds if t}


def _compile_urgency_regex(urgency_keywords: Iterable[str] | None) -> re.Pattern[str]:
    kws = list(urgency_keywords) if urgency_keywords is not None else list(DEFAULT_URGENCY_KEYWORDS)
    escaped = [re.escape(k.strip().lower()) for k in kws if k and k.strip()]
    if not escaped:
        return re.compile(r"(?!)")
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


def extract_urls(text: str) -> list[str]:
    """Extract URLs from raw email text."""
    if not text:
        return []
    return [u.rstrip(".,;:!?") for u in _URL_REGEX.findall(text)]


def extract_email_features(
    subject: str = "",
    body: str = "",
    sender: str = "",
    text_combined: str | None = None,
    suspicious_tlds: Iterable[str] | None = None,
    urgency_keywords: Iterable[str] | None = None,
    _tld_set: set[str] | None = None,
    _urgency_re: re.Pattern[str] | None = None,
) -> dict[str, float]:
    """
    Extract 14 structured URL and metadata features from a single email.

    Supports either separate (`subject`, `body`, `sender`) fields or a unified
    `text_combined` string.
    """
    subj = "" if subject is None else str(subject)
    bdy = "" if body is None else str(body)
    snd = "" if sender is None else str(sender)

    if text_combined is not None and not subj and not bdy:
        full_text = str(text_combined)
        subject_len = 0
        body_len = len(full_text)
    else:
        full_text = f"{subj} {bdy}".strip()
        subject_len = len(subj)
        body_len = len(bdy)

    # Scan URLs across subject, body, and optional sender
    scan_text = f"{full_text} {snd}".strip() if snd else full_text
    urls = extract_urls(scan_text)

    tld_set = _tld_set if _tld_set is not None else _normalize_tld_set(suspicious_tlds)
    urgency_re = _urgency_re if _urgency_re is not None else _compile_urgency_regex(urgency_keywords)

    url_count = len(urls)
    if url_count > 0:
        url_lens = [len(u) for u in urls]
        avg_url_len = float(sum(url_lens) / url_count)
        max_url_len = float(max(url_lens))

        max_subdomain_depth = 0
        has_ip_url = 0
        has_at_symbol = 0
        has_suspicious_tld = 0
        num_digits_in_urls = 0
        num_hyphens_in_urls = 0

        for url in urls:
            if _IPV4_REGEX.match(url):
                has_ip_url = 1
            if "@" in url:
                has_at_symbol = 1
            num_digits_in_urls += sum(ch.isdigit() for ch in url)
            num_hyphens_in_urls += url.count("-")

            ext = _TLD_EXTRACTOR(url)
            if ext.subdomain:
                depth = len([part for part in ext.subdomain.split(".") if part])
                if depth > max_subdomain_depth:
                    max_subdomain_depth = depth
            if ext.suffix:
                suffix_parts = ext.suffix.lower().split(".")
                if ext.suffix.lower() in tld_set or any(p in tld_set for p in suffix_parts):
                    has_suspicious_tld = 1
    else:
        avg_url_len = 0.0
        max_url_len = 0.0
        max_subdomain_depth = 0
        has_ip_url = 0
        has_at_symbol = 0
        has_suspicious_tld = 0
        num_digits_in_urls = 0
        num_hyphens_in_urls = 0

    urgency_keyword_count = len(urgency_re.findall(full_text))
    alpha_chars = [ch for ch in full_text if ch.isalpha()]
    uppercase_ratio = (
        float(sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars))
        if alpha_chars
        else 0.0
    )
    exclamation_count = full_text.count("!")

    return {
        "url_count": float(url_count),
        "avg_url_len": avg_url_len,
        "max_url_len": max_url_len,
        "max_subdomain_depth": float(max_subdomain_depth),
        "has_ip_url": float(has_ip_url),
        "has_at_symbol": float(has_at_symbol),
        "has_suspicious_tld": float(has_suspicious_tld),
        "num_digits_in_urls": float(num_digits_in_urls),
        "num_hyphens_in_urls": float(num_hyphens_in_urls),
        "urgency_keyword_count": float(urgency_keyword_count),
        "subject_len": float(subject_len),
        "body_len": float(body_len),
        "uppercase_ratio": uppercase_ratio,
        "exclamation_count": float(exclamation_count),
    }


class URLFeatureExtractor:
    """Scikit-learn compatible transformer for URL & metadata features."""

    def __init__(
        self,
        suspicious_tlds: Sequence[str] | None = None,
        urgency_keywords: Sequence[str] | None = None,
    ) -> None:
        self.suspicious_tlds = (
            list(suspicious_tlds) if suspicious_tlds is not None else list(DEFAULT_SUSPICIOUS_TLDS)
        )
        self.urgency_keywords = (
            list(urgency_keywords) if urgency_keywords is not None else list(DEFAULT_URGENCY_KEYWORDS)
        )
        self._tld_set = _normalize_tld_set(self.suspicious_tlds)
        self._urgency_re = _compile_urgency_regex(self.urgency_keywords)

    def fit(self, X: pd.DataFrame | Sequence[str], y=None) -> "URLFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame | Sequence[str]) -> np.ndarray:
        """Transform a DataFrame or sequence of text strings into an (N, 14) float32 array."""
        if isinstance(X, pd.DataFrame):
            has_subj = "subject" in X.columns
            has_body = "body" in X.columns
            has_snd = "sender" in X.columns
            has_comb = "text_combined" in X.columns

            subjects = X["subject"].fillna("").astype(str).tolist() if has_subj else [""] * len(X)
            bodies = X["body"].fillna("").astype(str).tolist() if has_body else [""] * len(X)
            senders = X["sender"].fillna("").astype(str).tolist() if has_snd else [""] * len(X)
            combined = X["text_combined"].fillna("").astype(str).tolist() if has_comb else [None] * len(X)

            rows = [
                list(
                    extract_email_features(
                        subject=s,
                        body=b,
                        sender=snd,
                        text_combined=c if not (has_subj or has_body) else None,
                        _tld_set=self._tld_set,
                        _urgency_re=self._urgency_re,
                    ).values()
                )
                for s, b, snd, c in zip(subjects, bodies, senders, combined)
            ]
        else:
            rows = [
                list(
                    extract_email_features(
                        text_combined=str(text) if text is not None else "",
                        _tld_set=self._tld_set,
                        _urgency_re=self._urgency_re,
                    ).values()
                )
                for text in X
            ]

        if not rows:
            return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)

    def get_feature_names_out(self) -> list[str]:
        return list(FEATURE_NAMES)


def extract_url_features_df(
    df: pd.DataFrame,
    suspicious_tlds: Sequence[str] | None = None,
    urgency_keywords: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Convenience helper returning a DataFrame of extracted URL/metadata features."""
    extractor = URLFeatureExtractor(
        suspicious_tlds=suspicious_tlds,
        urgency_keywords=urgency_keywords,
    )
    arr = extractor.transform(df)
    return pd.DataFrame(arr, columns=FEATURE_NAMES, index=df.index)


if __name__ == "__main__":
    # Quick self-test on synthetic phishing vs. ham examples
    sample_df = pd.DataFrame(
        [
            {
                "subject": "URGENT: Verify your account immediately!",
                "body": "Click http://192.168.1.50/login@bank.xyz/verify-now to avoid suspension!",
                "sender": "security@fake-support.top",
            },
            {
                "subject": "Team meeting notes",
                "body": "Hi all, see the agenda at https://docs.company.com/q4-notes.",
                "sender": "alice@company.com",
            },
        ]
    )
    feats = extract_url_features_df(sample_df)
    print(feats.to_string())
