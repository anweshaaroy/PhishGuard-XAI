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
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit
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


def load_split_texts(processed_dir: Path, split_name: str, max_chars: int = 1500) -> list[str]:
    """Stream `text_combined` in chunks for a single split, truncated to `max_chars`."""
    texts: list[str] = []
    for chunk in pd.read_csv(
        processed_dir / f"{split_name}.csv",
        usecols=["text_combined"],
        chunksize=5000,
    ):
        texts.extend(
            chunk["text_combined"].fillna("").astype(str).str.slice(0, max_chars).tolist()
        )
    gc.collect()
    return texts


def load_url_split(processed_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load cached URL feature matrix and labels for a single split."""
    npz = np.load(processed_dir / f"{split_name}_url_features.npz", allow_pickle=False)
    return npz["X"].astype(np.float32), npz["y"].astype(np.int64)


def _transform_in_chunks(
    vec: TfidfVectorizer,
    texts: list[str],
    chunk_size: int = 2500,
) -> csr_matrix:
    """Transform texts in bounded chunks to keep peak RAM low."""
    chunks = [
        vec.transform(texts[i : i + chunk_size])
        for i in range(0, len(texts), chunk_size)
    ]
    return vstack(chunks, format="csr")


def fit_and_transform_tfidf(
    processed_dir: Path,
    y_train: np.ndarray,
    tfidf_cfg: dict,
    seed: int,
    max_tfidf_chars: int = 1500,
) -> tuple[FeatureUnion, csr_matrix, csr_matrix, csr_matrix, list[str]]:
    """
    Fit word and char_wb TF-IDF vectorizers sequentially, loading one split at a time
    to keep peak RAM minimal on memory-constrained laptops.
    """
    train_texts = load_split_texts(processed_dir, "train", max_chars=max_tfidf_chars)

    vocab_n = min(10000, len(train_texts))
    if vocab_n < len(train_texts):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=vocab_n, random_state=seed)
        sub_idx, _ = next(sss.split(np.zeros(len(y_train)), y_train))
        vocab_texts = [train_texts[i] for i in sub_idx]
    else:
        vocab_texts = train_texts

    word_vec = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg.get("word_ngram_range", [1, 2])),
        max_features=min(int(tfidf_cfg.get("max_features_word", 50000)), 15000),
        min_df=max(int(tfidf_cfg.get("min_df", 2)), 3),
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        dtype=np.float32,
    )
    word_vec.fit(vocab_texts)

    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(4, 5),
        max_features=min(int(tfidf_cfg.get("max_features_char", 50000)), 3000),
        min_df=20,
        max_df=0.4,
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        dtype=np.float32,
    )
    char_vec.fit(vocab_texts[: min(8000, len(vocab_texts))])
    del vocab_texts
    gc.collect()

    X_w_tr = _transform_in_chunks(word_vec, train_texts)
    X_c_tr = _transform_in_chunks(char_vec, train_texts)
    del train_texts
    gc.collect()
    X_tfidf_train = hstack([X_w_tr, X_c_tr], format="csr")
    del X_w_tr, X_c_tr
    gc.collect()

    val_texts = load_split_texts(processed_dir, "val", max_chars=max_tfidf_chars)
    X_w_va = _transform_in_chunks(word_vec, val_texts)
    X_c_va = _transform_in_chunks(char_vec, val_texts)
    del val_texts
    gc.collect()
    X_tfidf_val = hstack([X_w_va, X_c_va], format="csr")
    del X_w_va, X_c_va
    gc.collect()

    test_texts = load_split_texts(processed_dir, "test", max_chars=max_tfidf_chars)
    latency_texts = test_texts[:200]
    X_w_te = _transform_in_chunks(word_vec, test_texts)
    X_c_te = _transform_in_chunks(char_vec, test_texts)
    del test_texts
    gc.collect()
    X_tfidf_test = hstack([X_w_te, X_c_te], format="csr")
    del X_w_te, X_c_te
    gc.collect()

    tfidf_union = FeatureUnion([("word", word_vec), ("char", char_vec)])
    return tfidf_union, X_tfidf_train, X_tfidf_val, X_tfidf_test, latency_texts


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

    print("Loading URL feature matrices...")
    X_url_train, y_train = load_url_split(processed_dir, "train")
    X_url_val, y_val = load_url_split(processed_dir, "val")
    X_url_test, y_test = load_url_split(processed_dir, "test")

    max_tfidf_chars = 1000
    print("Fitting TF-IDF (word + char_wb) vectorizer...")
    tfidf, X_tfidf_train, X_tfidf_val, X_tfidf_test, latency_texts = fit_and_transform_tfidf(
        processed_dir=processed_dir,
        y_train=y_train,
        tfidf_cfg=cfg.get("tfidf", {}),
        seed=seed,
        max_tfidf_chars=max_tfidf_chars,
    )
    latency_df = pd.DataFrame({"text_combined": latency_texts})

    print("Fitting URL/Metadata StandardScaler...")
    scaler = StandardScaler()
    X_url_train_s = scaler.fit_transform(X_url_train).astype(np.float32)
    X_url_val_s = scaler.transform(X_url_val).astype(np.float32)
    X_url_test_s = scaler.transform(X_url_test).astype(np.float32)

    joblib.dump(tfidf, models_dir / "tfidf_vectorizer.pkl")
    joblib.dump(scaler, models_dir / "url_scaler.pkl")

    url_cfg = cfg.get("url_features", {})
    live_url_extractor = URLFeatureExtractor(
        suspicious_tlds=url_cfg.get("suspicious_tlds"),
        urgency_keywords=url_cfg.get("urgency_keywords"),
    )

    def make_lr() -> LogisticRegression:
        return LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )

    def make_xgb() -> XGBClassifier:
        return XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            max_bin=16,
            eval_metric="logloss",
            n_jobs=1,
            random_state=seed,
        )

    rows = []
    roc_data = []

    def _run_one(name: str, slug: str, modality: str, clf, X_tr, X_va, X_te, mode: str) -> None:
        print(f"\nTraining: {name} ...")
        t0 = time.perf_counter()
        clf.fit(X_tr, y_train)
        train_sec = time.perf_counter() - t0

        val_prob = clf.predict_proba(X_va)[:, 1]
        test_prob = clf.predict_proba(X_te)[:, 1]
        metrics = evaluate_predictions(y_val, val_prob, y_test, test_prob)

        def _predict_one(row: pd.Series, _clf=clf, _mode=mode) -> float:
            txt = [str(row["text_combined"])[:max_tfidf_chars]]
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
        joblib.dump(clf, models_dir / f"{slug}.pkl")

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        roc_data.append((name, fpr, tpr, metrics["ROC-AUC"]))

        row_record = {
            "Model": name,
            "Modality": modality,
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

    # 1. TF-IDF only + LR
    _run_one(
        "TF-IDF (word+char) + LogisticRegression",
        "baseline_tfidf_lr",
        "Text only",
        make_lr(),
        X_tfidf_train,
        X_tfidf_val,
        X_tfidf_test,
        "tfidf",
    )

    # 2. URL/Metadata only + LR
    _run_one(
        "URL/Metadata + LogisticRegression",
        "baseline_url_lr",
        "Tabular only",
        make_lr(),
        X_url_train_s,
        X_url_val_s,
        X_url_test_s,
        "url",
    )

    # 3. URL/Metadata only + XGBoost
    _run_one(
        "URL/Metadata + XGBoost",
        "baseline_url_xgb",
        "Tabular only",
        make_xgb(),
        X_url_train_s,
        X_url_val_s,
        X_url_test_s,
        "url",
    )

    # Build combined matrices and free standalone TF-IDF matrices to save RAM
    X_comb_train = hstack([X_tfidf_train, csr_matrix(X_url_train_s)], format="csr")
    del X_tfidf_train, X_url_train_s
    X_comb_val = hstack([X_tfidf_val, csr_matrix(X_url_val_s)], format="csr")
    del X_tfidf_val, X_url_val_s
    X_comb_test = hstack([X_tfidf_test, csr_matrix(X_url_test_s)], format="csr")
    del X_tfidf_test, X_url_test_s
    gc.collect()

    # 4. Combined + LR
    _run_one(
        "TF-IDF + URL/Metadata + LogisticRegression",
        "baseline_tfidf_url_lr",
        "Combined (Text + URL)",
        make_lr(),
        X_comb_train,
        X_comb_val,
        X_comb_test,
        "combined",
    )

    # 5. Combined + XGBoost
    _run_one(
        "TF-IDF + URL/Metadata + XGBoost",
        "baseline_tfidf_url_xgb",
        "Combined (Text + URL)",
        make_xgb(),
        X_comb_train,
        X_comb_val,
        X_comb_test,
        "combined",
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
