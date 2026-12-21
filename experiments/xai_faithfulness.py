"""
XAI Faithfulness Evaluation (RQ3) for PhishGuard-XAI.

Samples 50 correctly classified phishing test emails (seed=42), computes LIME
top-k (k=5) phishing-indicative tokens per email, and measures:
  - Comprehensiveness: P(y=1 | x) - P(y=1 | x \\ x_{1:k})   [Higher is better]
  - Sufficiency:       P(y=1 | x) - P(y=1 | x_{1:k})        [Lower is better]

Benchmarks LIME against a Random-k token baseline to verify causal faithfulness.
Saves `results/xai_faithfulness.csv` and `results/xai_faithfulness.png`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.explainer import PhishLIMEExplainer, get_top_suspicious_tokens  # noqa: E402

_WORD_RE = re.compile(r"\b\w+\b")


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def remove_tokens(text: str, tokens_to_remove: set[str]) -> str:
    """Delete specified tokens (case-insensitive) from `text`."""
    lowered = {t.lower() for t in tokens_to_remove}
    kept = [tok for tok in _WORD_RE.findall(text) if tok.lower() not in lowered]
    return " ".join(kept)


def keep_only_tokens(text: str, tokens_to_keep: set[str]) -> str:
    """Retain only the specified tokens (preserving order) from `text`."""
    lowered = {t.lower() for t in tokens_to_keep}
    kept = [tok for tok in _WORD_RE.findall(text) if tok.lower() in lowered]
    return " ".join(kept)


def plot_faithfulness(df: pd.DataFrame, out_path: Path, k: int) -> None:
    """Plot Comprehensiveness and Sufficiency comparison (LIME vs Random-k)."""
    methods = df["Method"].tolist()
    x = np.arange(len(methods))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bars_comp = ax.bar(
        x - width / 2,
        df["Comprehensiveness"],
        width,
        label="Comprehensiveness (Higher = Better)",
        color="#2563eb",
        alpha=0.9,
    )
    bars_suff = ax.bar(
        x + width / 2,
        df["Sufficiency"],
        width,
        label="Sufficiency (Lower = Better)",
        color="#dc2626",
        alpha=0.9,
    )

    for bar in list(bars_comp) + list(bars_suff):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -12),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_ylabel("Probability Change")
    ax.set_title(f"RQ3: XAI Faithfulness Evaluation (Top-k={k}, N={int(df['N_Samples'].iloc[0])} Emails)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def run_faithfulness(
    config_path: Path,
    n_samples: int = 50,
    top_k: int = 5,
    lime_num_samples: int = 350,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    processed_dir = ROOT_DIR / cfg["data"]["processed_dir"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    results_dir = ROOT_DIR / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    explainer = PhishLIMEExplainer(models_dir=models_dir, max_tfidf_chars=1000, seed=seed)

    print("Loading phishing test emails...")
    test_df = pd.read_csv(processed_dir / "test.csv", usecols=["text_combined", "label"])
    phish_texts = test_df[test_df["label"] == 1]["text_combined"].fillna("").astype(str).tolist()

    # Filter to correctly classified phishing emails (prob >= 0.5)
    probs = np.array([explainer.predict_phishing_prob(t) for t in phish_texts])
    correct_idx = np.where(probs >= 0.5)[0]

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(correct_idx, size=min(n_samples, len(correct_idx)), replace=False)
    sample_texts = [phish_texts[i][:1000] for i in chosen_idx]
    print(f"Evaluating XAI Faithfulness on {len(sample_texts)} phishing emails (top-k={top_k})...")

    lime_comp, lime_suff, lime_orig, lime_del, lime_keep = [], [], [], [], []
    rand_comp, rand_suff, rand_del, rand_keep = [], [], [], []

    for idx, text in enumerate(sample_texts, start=1):
        p_orig = explainer.predict_phishing_prob(text)
        weights = explainer.explain_text(text, num_features=15, num_samples=lime_num_samples)
        top_tokens = [tok for tok, _ in get_top_suspicious_tokens(weights, k=top_k, positive_only=True)]

        # Fallback if fewer than 1 positive token found
        if not top_tokens:
            top_tokens = [tok for tok, _ in sorted(weights, key=lambda x: abs(x[1]), reverse=True)[:top_k]]

        top_set = set(top_tokens)
        p_lime_del = explainer.predict_phishing_prob(remove_tokens(text, top_set))
        p_lime_keep = explainer.predict_phishing_prob(keep_only_tokens(text, top_set))

        lime_orig.append(p_orig)
        lime_del.append(p_lime_del)
        lime_keep.append(p_lime_keep)
        lime_comp.append(p_orig - p_lime_del)
        lime_suff.append(p_orig - p_lime_keep)

        # Random-k baseline from unique tokens in the email
        unique_words = list(dict.fromkeys(_WORD_RE.findall(text)))
        k_actual = min(len(top_set), len(unique_words))
        if k_actual > 0:
            rand_tokens = set(rng.choice(unique_words, size=k_actual, replace=False).tolist())
        else:
            rand_tokens = set()

        p_rand_del = explainer.predict_phishing_prob(remove_tokens(text, rand_tokens))
        p_rand_keep = explainer.predict_phishing_prob(keep_only_tokens(text, rand_tokens))

        rand_del.append(p_rand_del)
        rand_keep.append(p_rand_keep)
        rand_comp.append(p_orig - p_rand_del)
        rand_suff.append(p_orig - p_rand_keep)

        if idx % 10 == 0 or idx == len(sample_texts):
            print(f"  Processed {idx}/{len(sample_texts)} emails...")

    summary_rows = [
        {
            "Method": f"LIME (Top-{top_k})",
            "N_Samples": len(sample_texts),
            "Top_K": top_k,
            "Mean_Orig_Prob": round(float(np.mean(lime_orig)), 4),
            "Mean_Deleted_Prob": round(float(np.mean(lime_del)), 4),
            "Mean_Retained_Prob": round(float(np.mean(lime_keep)), 4),
            "Comprehensiveness": round(float(np.mean(lime_comp)), 4),
            "Sufficiency": round(float(np.mean(lime_suff)), 4),
        },
        {
            "Method": f"Random-{top_k} Baseline",
            "N_Samples": len(sample_texts),
            "Top_K": top_k,
            "Mean_Orig_Prob": round(float(np.mean(lime_orig)), 4),
            "Mean_Deleted_Prob": round(float(np.mean(rand_del)), 4),
            "Mean_Retained_Prob": round(float(np.mean(rand_keep)), 4),
            "Comprehensiveness": round(float(np.mean(rand_comp)), 4),
            "Sufficiency": round(float(np.mean(rand_suff)), 4),
        },
    ]

    res_df = pd.DataFrame(summary_rows)
    csv_path = results_dir / "xai_faithfulness.csv"
    png_path = results_dir / "xai_faithfulness.png"
    res_df.to_csv(csv_path, index=False)
    plot_faithfulness(res_df, png_path, k=top_k)

    print("\n=== RQ3 XAI Faithfulness Summary ===")
    print(res_df.to_string(index=False))
    print(f"\nSaved faithfulness table to: {csv_path}")
    print(f"Saved faithfulness plot to:  {png_path}")
    return res_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RQ3 XAI faithfulness evaluation.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--n-samples", type=int, default=50, help="Number of phishing test emails.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top tokens to evaluate.")
    parser.add_argument("--lime-samples", type=int, default=350, help="LIME perturbation samples per email.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_faithfulness(
        ROOT_DIR / args.config,
        n_samples=args.n_samples,
        top_k=args.top_k,
        lime_num_samples=args.lime_samples,
    )
