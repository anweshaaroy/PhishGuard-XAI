"""
Classical ML Baselines & Modality Ablation (RQ1) for PhishGuard-XAI.

Trains and evaluates 5 baseline configurations on `data/processed/`:
  1. TF-IDF (word+char) + LogisticRegression
  2. URL/Metadata + LogisticRegression
  3. URL/Metadata + XGBoost
  4. TF-IDF + URL/Metadata + LogisticRegression
  5. TF-IDF + URL/Metadata + XGBoost

Computes Macro-F1, ROC-AUC, PR-AUC, Recall @ 1% FPR (threshold tuned on val),
and single-email CPU inference latency (ms/email) on the test set.
Saves models (`.pkl` inside `models/`), ablation table (`results/model_ablation.csv`),
and plots (`results/baseline_ablation.png`, `results/roc_curves.png`).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Callable

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.url_features import URLFeatureExtractor  # noqa: E402


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_processed_splits(processed_dir: Path) -> dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]]:
    """Load train/val/test CSVs and cached URL feature `.npz` matrices."""
    splits: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(processed_dir / f"{name}.csv")
        df["text_combined"] = df["text_combined"].fillna("").astype(str)
        npz = np.load(processed_dir / f"{name}_url_features.npz", allow_pickle=False)
        X_url = npz["X"].astype(np.float32)
        y = npz["y"].astype(np.int64)
        splits[name] = (df, X_url, y)
    return splits


def build_tfidf_vectorizer(tfidf_cfg: dict) -> FeatureUnion:
    """Build combined word + character n-gram TF-IDF vectorizer (memory-bounded)."""
    word_vec = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg.get("word_ngram_range", [1, 2])),
        max_features=min(int(tfidf_cfg.get("max_features_word", 50000)), 30000),
        min_df=max(int(tfidf_cfg.get("min_df", 2)), 3),
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        max_features=min(int(tfidf_cfg.get("max_features_char", 50000)), 25000),
        min_df=5,
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        dtype=np.float32,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def threshold_at_target_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Find the lowest probability threshold on validation set achieving FPR <= target_fpr."""
    fpr, _, thresholds = roc_curve(y_true, y_prob)
    valid_idx = np.where(fpr <= target_fpr)[0]
    if len(valid_idx) == 0:
        return 1.0
    thr = float(thresholds[valid_idx[-1]])
    return min(max(thr, 0.0), 1.0)


def evaluate_predictions(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    y_test: np.ndarray,
    test_prob: np.ndarray,
) -> dict[str, float]:
    """Compute Macro-F1, ROC-AUC, PR-AUC, and Recall @ 1% FPR on test set."""
    thr_1pct = threshold_at_target_fpr(y_val, val_prob, target_fpr=0.01)
    y_pred_05 = (test_prob >= 0.5).astype(np.int64)
    y_pred_1pct = (test_prob >= thr_1pct).astype(np.int64)

    return {
        "Macro-F1": float(f1_score(y_test, y_pred_05, average="macro")),
        "ROC-AUC": float(roc_auc_score(y_test, test_prob)),
        "PR-AUC": float(average_precision_score(y_test, test_prob)),
        "Recall@1%FPR": float(recall_score(y_test, y_pred_1pct)),
        "Val_Thr@1%FPR": thr_1pct,
    }


def benchmark_single_email_latency(
    predict_one_fn: Callable[[pd.Series], float],
    test_df: pd.DataFrame,
    n_samples: int = 200,
) -> float:
    """Measure end-to-end single-email CPU inference latency in ms/email."""
    subset = test_df.iloc[: min(n_samples, len(test_df))]
    # Warmup
    for i in range(min(5, len(subset))):
        predict_one_fn(subset.iloc[i])

    start = time.perf_counter()
    for i in range(len(subset)):
        predict_one_fn(subset.iloc[i])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return float(elapsed_ms / len(subset))


def plot_ablation_bar(results_df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing Macro-F1, ROC-AUC, and Recall@1%FPR."""
    metrics = ["Macro-F1", "ROC-AUC", "Recall@1%FPR"]
    x = np.arange(len(results_df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = ["#2563eb", "#16a34a", "#dc2626"]
    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, results_df[metric], width, label=metric, color=color, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Score")
    ax.set_title("RQ1: Classical Baseline Modality Ablation (Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_roc_curves(roc_data: list[tuple[str, np.ndarray, np.ndarray, float]], out_path: Path) -> None:
    """Save test-set ROC curves with 1% FPR reference line."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, fpr, tpr, auc_val in roc_data:
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Random")
    ax.axvline(0.01, color="#dc2626", linestyle=":", linewidth=1.3, label="1% FPR Operating Point")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Test-Set ROC Curves — Baseline Modality Ablation")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.35, linestyle="--")
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def run_baselines(config_path: Path) -> pd.DataFrame:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    processed_dir = ROOT_DIR / cfg["data"]["processed_dir"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    results_dir = ROOT_DIR / cfg["paths"]["results_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading processed splits and URL feature matrices...")
    splits = load_processed_splits(processed_dir)
    train_df, X_url_train, y_train = splits["train"]
    val_df, X_url_val, y_val = splits["val"]
    test_df, X_url_test, y_test = splits["test"]

    # Bound per-email text length for TF-IDF to prevent outlier emails from spiking RAM
    max_tfidf_chars = 4000
    train_texts = train_df["text_combined"].str.slice(0, max_tfidf_chars).tolist()
    val_texts = val_df["text_combined"].str.slice(0, max_tfidf_chars).tolist()
    test_texts = test_df["text_combined"].str.slice(0, max_tfidf_chars).tolist()
    latency_df = test_df.iloc[:200][["text_combined"]].copy()

    # Free full DataFrames before sparse matrix allocation
    del splits, train_df, val_df, test_df
    gc.collect()

    print("Fitting TF-IDF (word + char_wb) vectorizer...")
    tfidf = build_tfidf_vectorizer(cfg.get("tfidf", {}))
    X_tfidf_train = tfidf.fit_transform(train_texts)
    del train_texts
    gc.collect()
    X_tfidf_val = tfidf.transform(val_texts)
    del val_texts
    X_tfidf_test = tfidf.transform(test_texts)
    del test_texts
    gc.collect()

    print("Fitting URL/Metadata StandardScaler...")
    scaler = StandardScaler()
    X_url_train_s = scaler.fit_transform(X_url_train).astype(np.float32)
    X_url_val_s = scaler.transform(X_url_val).astype(np.float32)
    X_url_test_s = scaler.transform(X_url_test).astype(np.float32)

    X_comb_train = hstack([X_tfidf_train, csr_matrix(X_url_train_s)], format="csr")
    X_comb_val = hstack([X_tfidf_val, csr_matrix(X_url_val_s)], format="csr")
    X_comb_test = hstack([X_tfidf_test, csr_matrix(X_url_test_s)], format="csr")

    joblib.dump(tfidf, models_dir / "tfidf_vectorizer.pkl")
    joblib.dump(scaler, models_dir / "url_scaler.pkl")

    url_cfg = cfg.get("url_features", {})
    live_url_extractor = URLFeatureExtractor(
        suspicious_tlds=url_cfg.get("suspicious_tlds"),
        urgency_keywords=url_cfg.get("urgency_keywords"),
    )

    def make_lr() -> LogisticRegression:
        return LogisticRegression(
            C=1.0,
            solver="liblinear",
            max_iter=1000,
            random_state=seed,
        )

    def make_xgb() -> XGBClassifier:
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )

    configs = [
        {
            "name": "TF-IDF (word+char) + LogisticRegression",
            "slug": "baseline_tfidf_lr",
            "modality": "Text only",
            "model": make_lr(),
            "X_train": X_tfidf_train,
            "X_val": X_tfidf_val,
            "X_test": X_tfidf_test,
            "mode": "tfidf",
        },
        {
            "name": "URL/Metadata + LogisticRegression",
            "slug": "baseline_url_lr",
            "modality": "Tabular only",
            "model": make_lr(),
            "X_train": X_url_train_s,
            "X_val": X_url_val_s,
            "X_test": X_url_test_s,
            "mode": "url",
        },
        {
            "name": "URL/Metadata + XGBoost",
            "slug": "baseline_url_xgb",
            "modality": "Tabular only",
            "model": make_xgb(),
            "X_train": X_url_train_s,
            "X_val": X_url_val_s,
            "X_test": X_url_test_s,
            "mode": "url",
        },
        {
            "name": "TF-IDF + URL/Metadata + LogisticRegression",
            "slug": "baseline_tfidf_url_lr",
            "modality": "Combined (Text + URL)",
            "model": make_lr(),
            "X_train": X_comb_train,
            "X_val": X_comb_val,
            "X_test": X_comb_test,
            "mode": "combined",
        },
        {
            "name": "TF-IDF + URL/Metadata + XGBoost",
            "slug": "baseline_tfidf_url_xgb",
            "modality": "Combined (Text + URL)",
            "model": make_xgb(),
            "X_train": X_comb_train,
            "X_val": X_comb_val,
            "X_test": X_comb_test,
            "mode": "combined",
        },
    ]

    rows = []
    roc_data = []

    for cfg_item in configs:
        name = cfg_item["name"]
        clf = cfg_item["model"]
        mode = cfg_item["mode"]
        print(f"\nTraining: {name} ...")
        t0 = time.perf_counter()
        clf.fit(cfg_item["X_train"], y_train)
        train_sec = time.perf_counter() - t0

        val_prob = clf.predict_proba(cfg_item["X_val"])[:, 1]
        test_prob = clf.predict_proba(cfg_item["X_test"])[:, 1]
        metrics = evaluate_predictions(y_val, val_prob, y_test, test_prob)

        def _predict_one(row: pd.Series, _clf=clf, _mode=mode) -> float:
            txt = [str(row["text_combined"])]
            if _mode == "tfidf":
                feat = tfidf.transform(txt)
            elif _mode == "url":
                u = live_url_extractor.transform(txt)
                feat = scaler.transform(u).astype(np.float32)
            else:
                tf = tfidf.transform(txt)
                u = scaler.transform(live_url_extractor.transform(txt)).astype(np.float32)
                feat = hstack([tf, csr_matrix(u)], format="csr")
            return float(_clf.predict_proba(feat)[0, 1])

        latency_ms = benchmark_single_email_latency(_predict_one, latency_df, n_samples=200)
        joblib.dump(clf, models_dir / f"{cfg_item['slug']}.pkl")

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        roc_data.append((name, fpr, tpr, metrics["ROC-AUC"]))

        row_record = {
            "Model": name,
            "Modality": cfg_item["modality"],
            "Macro-F1": round(metrics["Macro-F1"], 4),
            "ROC-AUC": round(metrics["ROC-AUC"], 4),
            "PR-AUC": round(metrics["PR-AUC"], 4),
            "Recall@1%FPR": round(metrics["Recall@1%FPR"], 4),
            "Val_Thr@1%FPR": round(metrics["Val_Thr@1%FPR"], 4),
            "Latency_ms_per_email": round(latency_ms, 3),
            "Train_sec": round(train_sec, 2),
        }
        rows.append(row_record)
        print(
            f"  Macro-F1={row_record['Macro-F1']:.4f} | "
            f"ROC-AUC={row_record['ROC-AUC']:.4f} | "
            f"PR-AUC={row_record['PR-AUC']:.4f} | "
            f"Recall@1%FPR={row_record['Recall@1%FPR']:.4f} | "
            f"Latency={row_record['Latency_ms_per_email']:.2f} ms/email"
        )

    results_df = pd.DataFrame(rows)
    ablation_csv = results_dir / "model_ablation.csv"
    results_df.to_csv(ablation_csv, index=False)

    plot_ablation_bar(results_df, results_dir / "baseline_ablation.png")
    plot_roc_curves(roc_data, results_dir / "roc_curves.png")

    print("\n=== RQ1 Baseline Ablation Summary ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved ablation table to: {ablation_csv}")
    print(f"Saved plots to: {results_dir / 'baseline_ablation.png'} and {results_dir / 'roc_curves.png'}")
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate classical baselines (RQ1).")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    run_baselines(ROOT_DIR / args.config)


if __name__ == "__main__":
    main()
