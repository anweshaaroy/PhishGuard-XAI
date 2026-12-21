"""
Adversarial Evasion Stress Testing (RQ2) for PhishGuard-XAI.

Samples 200 correctly classified phishing emails from `data/processed/test.csv`
(seed=42), applies 4 character-level evasion perturbations:
  1. Spacing (`"urgent"` -> `"u r g e n t"`)
  2. Leetspeak (`a->@`, `e->3`, `i->1`, `o->0`, `s->5`)
  3. Homoglyph (Latin -> Cyrillic lookalikes: `a->а`, `e->е`, `o->о`, etc.)
  4. Zero-Width Space (`\u200b` injected inside phishing keywords)

Evaluates Attack Success Rate (ASR %) and confidence drop on saved baseline
models (`TF-IDF + LR`, `TF-IDF + URL + LR`, `TF-IDF + URL + XGBoost`) and
optionally `DistilBERT` / `DistilBERT + URL Late Fusion` if `models/distilbert_best/`
exists locally.

Saves `results/evasion_asr.csv` and `results/evasion_asr.png`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.url_features import URLFeatureExtractor  # noqa: E402

PHISHING_TARGET_WORDS: tuple[str, ...] = (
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
    "paypal",
    "payment",
    "billing",
    "wallet",
    "claim",
    "winner",
    "prize",
    "reset",
    "signin",
)

LEET_MAP = str.maketrans({
    "a": "@",
    "A": "@",
    "e": "3",
    "E": "3",
    "i": "1",
    "I": "1",
    "o": "0",
    "O": "0",
    "s": "5",
    "S": "5",
})

HOMOGLYPH_MAP = str.maketrans({
    "a": "\u0430",  # Cyrillic а
    "A": "\u0410",  # Cyrillic А
    "e": "\u0435",  # Cyrillic е
    "E": "\u0415",  # Cyrillic Е
    "o": "\u043e",  # Cyrillic о
    "O": "\u041e",  # Cyrillic О
    "c": "\u0441",  # Cyrillic с
    "C": "\u0421",  # Cyrillic С
    "p": "\u0440",  # Cyrillic р
    "P": "\u0420",  # Cyrillic Р
    "x": "\u0445",  # Cyrillic х
    "X": "\u0425",  # Cyrillic Х
})


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _perturb_word(word: str, attack_type: str) -> str:
    if len(word) < 2:
        return word
    if attack_type == "Spacing":
        return " ".join(list(word))
    if attack_type == "Leetspeak":
        return word.translate(LEET_MAP)
    if attack_type == "Homoglyph":
        return word.translate(HOMOGLYPH_MAP)
    if attack_type == "Zero-Width":
        return "\u200b".join(list(word))
    raise ValueError(f"Unknown attack type: {attack_type}")


def apply_perturbation(text: str, attack_type: str, target_re: re.Pattern[str]) -> str:
    """
    Perturb phishing keywords in `text`. If no target keyword is present,
    perturbs the top-5 longest alphabetic tokens so every sample is attacked.
    """
    if target_re.search(text):
        return target_re.sub(lambda m: _perturb_word(m.group(0), attack_type), text)

    # Fallback: perturb top 5 longest alphabetic words
    words = re.findall(r"\b[a-zA-Z]{5,}\b", text)
    top_words = sorted(set(words), key=len, reverse=True)[:5]
    if not top_words:
        return text
    fallback_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in top_words) + r")\b")
    return fallback_re.sub(lambda m: _perturb_word(m.group(0), attack_type), text)


def predict_baselines_batch(
    texts: list[str],
    tfidf,
    url_scaler,
    url_extractor: URLFeatureExtractor,
    models: dict,
    max_tfidf_chars: int = 1000,
) -> dict[str, np.ndarray]:
    """Compute phishing probabilities for all baseline models on a batch of texts."""
    sliced = [t[:max_tfidf_chars] for t in texts]
    X_tf = tfidf.transform(sliced)
    X_url = url_scaler.transform(url_extractor.transform(texts)).astype(np.float32)
    X_comb = hstack([X_tf, csr_matrix(X_url)], format="csr")

    probs: dict[str, np.ndarray] = {}
    probs["TF-IDF + LR"] = models["tfidf_lr"].predict_proba(X_tf)[:, 1]
    probs["TF-IDF + URL + LR"] = models["tfidf_url_lr"].predict_proba(X_comb)[:, 1]
    probs["TF-IDF + URL + XGBoost"] = models["tfidf_url_xgb"].predict_proba(X_comb)[:, 1]
    return probs


def predict_distilbert_batch(
    texts: list[str],
    ckpt_dir: Path,
    batch_size: int = 32,
    max_length: int = 256,
) -> np.ndarray:
    """Run batched DistilBERT inference (CPU or CUDA if available)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    model.eval()

    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def plot_asr_chart(df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing ASR (%) across attacks and models."""
    attacks = df["Attack"].unique().tolist()
    models = df["Model"].unique().tolist()

    x = np.arange(len(attacks))
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    palette = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#dc2626"]

    for idx, model_name in enumerate(models):
        sub = df[df["Model"] == model_name].set_index("Attack").reindex(attacks)
        offset = (idx - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            sub["ASR_pct"],
            width,
            label=model_name,
            color=palette[idx % len(palette)],
            alpha=0.9,
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Attack Success Rate (ASR %)")
    ax.set_title("RQ2: Adversarial Evasion Stress Test (200 Phishing Test Emails)")
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, fontsize=10)
    ax.set_ylim(0, min(108, max(20.0, float(df["ASR_pct"].max()) * 1.2 + 8)))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def run_adversarial_evasion(
    config_path: Path,
    include_distilbert: bool = True,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    n_samples = int(cfg.get("experiments", {}).get("adversarial_num_samples", 200))
    processed_dir = ROOT_DIR / cfg["data"]["processed_dir"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    results_dir = ROOT_DIR / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading test set phishing emails...")
    test_df = pd.read_csv(processed_dir / "test.csv", usecols=["text_combined", "label"])
    phish_df = test_df[test_df["label"] == 1].copy()
    phish_texts = phish_df["text_combined"].fillna("").astype(str).tolist()

    # Load saved baseline artifacts
    tfidf = joblib.load(models_dir / "tfidf_vectorizer.pkl")
    url_scaler = joblib.load(models_dir / "url_scaler.pkl")
    baseline_models = {
        "tfidf_lr": joblib.load(models_dir / "baseline_tfidf_lr.pkl"),
        "tfidf_url_lr": joblib.load(models_dir / "baseline_tfidf_url_lr.pkl"),
        "tfidf_url_xgb": joblib.load(models_dir / "baseline_tfidf_url_xgb.pkl"),
    }
    url_cfg = cfg.get("url_features", {})
    url_extractor = URLFeatureExtractor(
        suspicious_tlds=url_cfg.get("suspicious_tlds"),
        urgency_keywords=url_cfg.get("urgency_keywords"),
    )

    # Identify phishing emails correctly classified by all baseline models
    clean_probs_all = predict_baselines_batch(
        phish_texts, tfidf, url_scaler, url_extractor, baseline_models
    )
    correct_mask = np.ones(len(phish_texts), dtype=bool)
    for arr in clean_probs_all.values():
        correct_mask &= arr >= 0.5

    correct_indices = np.where(correct_mask)[0]
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(
        correct_indices, size=min(n_samples, len(correct_indices)), replace=False
    )
    sample_texts = [phish_texts[i] for i in chosen_idx]
    print(f"Selected {len(sample_texts)} correctly classified phishing test emails (seed={seed}).")

    # Clean baseline probabilities for the 200 sampled emails
    clean_probs: dict[str, np.ndarray] = {
        m_name: arr[chosen_idx] for m_name, arr in clean_probs_all.items()
    }

    # Optional DistilBERT + Late Fusion evaluation if checkpoint exists locally
    db_ckpt = models_dir / "distilbert_best"
    fusion_path = models_dir / "fusion_model.pkl"
    has_db = include_distilbert and db_ckpt.exists()
    fusion_bundle = None

    if has_db:
        print("Detected local DistilBERT checkpoint; evaluating clean DistilBERT probabilities...")
        db_clean = predict_distilbert_batch(sample_texts, db_ckpt)
        clean_probs["DistilBERT"] = db_clean
        if fusion_path.exists():
            fusion_bundle = joblib.load(fusion_path)
            if fusion_bundle.get("text_source") == "DistilBERT":
                u_clean = fusion_bundle["url_scaler"].transform(
                    url_extractor.transform(sample_texts)
                ).astype(np.float32)
                t_logit = logit(np.clip(db_clean, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
                X_meta = np.hstack([t_logit, u_clean]).astype(np.float32)
                T = float(fusion_bundle.get("temperature", 1.0))
                clean_probs["DistilBERT + URL Fusion"] = expit(
                    fusion_bundle["meta_clf"].decision_function(X_meta) / T
                )
    else:
        print("Note: Skipping DistilBERT (not requested or models/distilbert_best/ not found).")

    keywords = sorted(set(PHISHING_TARGET_WORDS) | set(url_cfg.get("urgency_keywords", [])))
    target_re = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in keywords) + r")\b",
        re.IGNORECASE,
    )

    attacks = ["Spacing", "Leetspeak", "Homoglyph", "Zero-Width"]
    rows = []

    for attack in attacks:
        print(f"\nApplying '{attack}' perturbation...")
        adv_texts = [apply_perturbation(t, attack, target_re) for t in sample_texts]
        adv_probs = predict_baselines_batch(
            adv_texts, tfidf, url_scaler, url_extractor, baseline_models
        )

        if has_db:
            db_adv = predict_distilbert_batch(adv_texts, db_ckpt)
            adv_probs["DistilBERT"] = db_adv
            if fusion_bundle is not None and fusion_bundle.get("text_source") == "DistilBERT":
                u_adv = fusion_bundle["url_scaler"].transform(
                    url_extractor.transform(adv_texts)
                ).astype(np.float32)
                t_logit = logit(np.clip(db_adv, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
                X_meta = np.hstack([t_logit, u_adv]).astype(np.float32)
                T = float(fusion_bundle.get("temperature", 1.0))
                adv_probs["DistilBERT + URL Fusion"] = expit(
                    fusion_bundle["meta_clf"].decision_function(X_meta) / T
                )

        for model_name, p_adv in adv_probs.items():
            p_clean = clean_probs[model_name]
            asr_pct = float(np.mean(p_adv < 0.5) * 100.0)
            conf_drop = float(np.mean(p_clean - p_adv))
            rows.append(
                {
                    "Model": model_name,
                    "Attack": attack,
                    "N_Samples": len(sample_texts),
                    "ASR_pct": round(asr_pct, 2),
                    "Mean_Clean_Prob": round(float(np.mean(p_clean)), 4),
                    "Mean_Adv_Prob": round(float(np.mean(p_adv)), 4),
                    "Mean_Confidence_Drop": round(conf_drop, 4),
                }
            )
            print(
                f"  {model_name:24s} | ASR={asr_pct:6.2f}% | "
                f"Clean={np.mean(p_clean):.4f} -> Adv={np.mean(p_adv):.4f} "
                f"(drop={conf_drop:+.4f})"
            )

    res_df = pd.DataFrame(rows)
    csv_path = results_dir / "evasion_asr.csv"
    png_path = results_dir / "evasion_asr.png"
    res_df.to_csv(csv_path, index=False)
    plot_asr_chart(res_df, png_path)

    print("\n=== RQ2 Adversarial Evasion Summary ===")
    print(res_df.to_string(index=False))
    print(f"\nSaved ASR table to: {csv_path}")
    print(f"Saved ASR plot to:  {png_path}")
    return res_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RQ2 adversarial evasion stress testing.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--no-distilbert",
        action="store_true",
        help="Skip DistilBERT evaluation even if models/distilbert_best/ exists.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_adversarial_evasion(ROOT_DIR / args.config, include_distilbert=not args.no_distilbert)
