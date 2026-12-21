"""
Uncertainty Calibration Evaluation (RQ4) for PhishGuard-XAI.

Evaluates Expected Calibration Error (ECE, 10 bins) and Brier Score before vs.
after post-hoc Temperature Scaling (fit on validation logits, evaluated on test)
for:
  - TF-IDF + LR
  - TF-IDF + URL + LR
  - DistilBERT (if `models/distilbert_{val,test}_probs.npy` exist)
  - DistilBERT + URL Fusion (if `models/fusion_model.pkl` uses DistilBERT)

Saves `results/calibration_summary.csv` and `results/reliability_diagram.png`.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split_texts(processed_dir: Path, split_name: str, max_chars: int = 1000) -> list[str]:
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
    npz = np.load(processed_dir / f"{split_name}_url_features.npz", allow_pickle=False)
    return npz["X"].astype(np.float32), npz["y"].astype(np.int64)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over `n_bins` uniform bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def reliability_curve_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean predicted confidence and empirical accuracy per non-empty bin."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs = [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            confs.append(float(np.mean(y_prob[mask])))
            accs.append(float(np.mean(y_true[mask])))
    return np.asarray(confs), np.asarray(accs)


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing validation NLL."""

    def nll_loss(T: float) -> float:
        probs = np.clip(expit(val_logits / T), 1e-7, 1.0 - 1e-7)
        return float(log_loss(y_val, probs))

    res = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def plot_reliability_diagrams(
    curves: list[dict],
    out_path: Path,
    n_bins: int = 10,
) -> None:
    """Save side-by-side Reliability Diagrams (Uncalibrated vs Temperature-Scaled)."""
    n_models = len(curves)
    fig, axes = plt.subplots(1, n_models, figsize=(5.0 * n_models, 4.8), squeeze=False)

    for idx, item in enumerate(curves):
        ax = axes[0, idx]
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, alpha=0.7, label="Perfect Calibration")
        ax.plot(
            item["conf_before"],
            item["acc_before"],
            "o-",
            color="#dc2626",
            linewidth=1.8,
            markersize=5,
            label=f"Before (ECE={item['ece_before']:.4f})",
        )
        ax.plot(
            item["conf_after"],
            item["acc_after"],
            "s-",
            color="#2563eb",
            linewidth=1.8,
            markersize=5,
            label=f"After T={item['T']:.2f} (ECE={item['ece_after']:.4f})",
        )
        ax.set_title(item["model"], fontsize=10)
        ax.set_xlabel("Mean Predicted Probability")
        if idx == 0:
            ax.set_ylabel("Empirical Phishing Fraction")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.35, linestyle="--")
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"RQ4: Reliability Diagrams ({n_bins} Bins) — Before vs. After Temperature Scaling", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def run_calibration_eval(config_path: Path, n_bins: int = 10) -> pd.DataFrame:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    processed_dir = ROOT_DIR / cfg["data"]["processed_dir"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    results_dir = ROOT_DIR / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading validation and test splits...")
    X_url_val, y_val = load_url_split(processed_dir, "val")
    X_url_test, y_test = load_url_split(processed_dir, "test")

    tfidf = joblib.load(models_dir / "tfidf_vectorizer.pkl")
    url_scaler = joblib.load(models_dir / "url_scaler.pkl")
    clf_tfidf_lr = joblib.load(models_dir / "baseline_tfidf_lr.pkl")
    clf_comb_lr = joblib.load(models_dir / "baseline_tfidf_url_lr.pkl")

    val_texts = load_split_texts(processed_dir, "val", max_chars=1000)
    X_tf_val = tfidf.transform(val_texts)
    del val_texts
    gc.collect()

    test_texts = load_split_texts(processed_dir, "test", max_chars=1000)
    X_tf_test = tfidf.transform(test_texts)
    del test_texts
    gc.collect()

    X_url_val_s = url_scaler.transform(X_url_val).astype(np.float32)
    X_url_test_s = url_scaler.transform(X_url_test).astype(np.float32)
    X_comb_val = hstack([X_tf_val, csr_matrix(X_url_val_s)], format="csr")
    X_comb_test = hstack([X_tf_test, csr_matrix(X_url_test_s)], format="csr")

    model_logits: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "TF-IDF + LR",
            clf_tfidf_lr.decision_function(X_tf_val),
            clf_tfidf_lr.decision_function(X_tf_test),
        ),
        (
            "TF-IDF + URL + LR",
            clf_comb_lr.decision_function(X_comb_val),
            clf_comb_lr.decision_function(X_comb_test),
        ),
    ]

    del X_tf_val, X_tf_test, X_comb_val, X_comb_test
    gc.collect()

    # Include DistilBERT and DistilBERT + URL Fusion if available
    db_val_path = models_dir / "distilbert_val_probs.npy"
    db_test_path = models_dir / "distilbert_test_probs.npy"
    if db_val_path.exists() and db_test_path.exists():
        db_val_p = np.load(db_val_path).astype(np.float64)
        db_test_p = np.load(db_test_path).astype(np.float64)
        db_val_l = logit(np.clip(db_val_p, 1e-6, 1.0 - 1e-6))
        db_test_l = logit(np.clip(db_test_p, 1e-6, 1.0 - 1e-6))
        model_logits.append(("DistilBERT", db_val_l, db_test_l))

        fusion_path = models_dir / "fusion_model.pkl"
        if fusion_path.exists():
            fusion_bundle = joblib.load(fusion_path)
            if fusion_bundle.get("text_source") == "DistilBERT":
                X_meta_val = np.hstack([db_val_l.reshape(-1, 1), X_url_val_s]).astype(np.float32)
                X_meta_test = np.hstack([db_test_l.reshape(-1, 1), X_url_test_s]).astype(np.float32)
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                oof_meta_val_l = cross_val_predict(
                    LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed),
                    X_meta_val,
                    y_val,
                    cv=cv,
                    method="decision_function",
                )
                raw_meta_test_l = fusion_bundle["meta_clf"].decision_function(X_meta_test)
                model_logits.append(("DistilBERT + URL Fusion", oof_meta_val_l, raw_meta_test_l))

    rows = []
    curves = []

    for name, val_l, test_l in model_logits:
        p_before = expit(test_l)
        ece_before = compute_ece(y_test, p_before, n_bins=n_bins)
        brier_before = float(brier_score_loss(y_test, p_before))

        T = fit_temperature(val_l, y_val)
        p_after = expit(test_l / T)
        ece_after = compute_ece(y_test, p_after, n_bins=n_bins)
        brier_after = float(brier_score_loss(y_test, p_after))

        conf_b, acc_b = reliability_curve_points(y_test, p_before, n_bins=n_bins)
        conf_a, acc_a = reliability_curve_points(y_test, p_after, n_bins=n_bins)

        rows.append(
            {
                "Model": name,
                "Temperature_T": round(T, 4),
                "ECE_Before": round(ece_before, 5),
                "ECE_After": round(ece_after, 5),
                "Brier_Before": round(brier_before, 5),
                "Brier_After": round(brier_after, 5),
            }
        )
        curves.append(
            {
                "model": name,
                "T": T,
                "ece_before": ece_before,
                "ece_after": ece_after,
                "conf_before": conf_b,
                "acc_before": acc_b,
                "conf_after": conf_a,
                "acc_after": acc_a,
            }
        )
        print(
            f"  {name:24s} | T={T:.3f} | "
            f"ECE: {ece_before:.5f} -> {ece_after:.5f} | "
            f"Brier: {brier_before:.5f} -> {brier_after:.5f}"
        )

    res_df = pd.DataFrame(rows)
    csv_path = results_dir / "calibration_summary.csv"
    png_path = results_dir / "reliability_diagram.png"
    res_df.to_csv(csv_path, index=False)
    plot_reliability_diagrams(curves, png_path, n_bins=n_bins)

    print("\n=== RQ4 Uncertainty Calibration Summary ===")
    print(res_df.to_string(index=False))
    print(f"\nSaved calibration table to:    {csv_path}")
    print(f"Saved reliability diagram to:  {png_path}")
    return res_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RQ4 uncertainty calibration evaluation.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--bins", type=int, default=10, help="Number of calibration bins for ECE.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_calibration_eval(ROOT_DIR / args.config, n_bins=args.bins)
