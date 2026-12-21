"""
Multi-Modal Late Fusion & Optional Temperature Scaling (RQ1 & RQ4) for PhishGuard-XAI.

Combines text classifier probabilities (using `models/distilbert_{val,test}_probs.npy`
when available, or gracefully falling back to `models/baseline_tfidf_lr.pkl`) with the
14 scaled `URL/Metadata` features via a `LogisticRegression` meta-classifier trained
strictly on validation features (out-of-fold calibrated for threshold & temperature).

Saves:
  - `models/fusion_model.pkl`
  - `results/fusion_ablation.csv`
  - Updates `results/model_ablation.csv` cleanly without duplicating model rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_url_split(processed_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    npz = np.load(processed_dir / f"{split_name}_url_features.npz", allow_pickle=False)
    return npz["X"].astype(np.float32), npz["y"].astype(np.int64)


def load_split_texts(processed_dir: Path, split_name: str, max_chars: int = 1500) -> list[str]:
    texts: list[str] = []
    for chunk in pd.read_csv(
        processed_dir / f"{split_name}.csv",
        usecols=["text_combined"],
        chunksize=5000,
    ):
        texts.extend(
            chunk["text_combined"].fillna("").astype(str).str.slice(0, max_chars).tolist()
        )
    return texts


def threshold_at_target_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    fpr, _, thresholds = roc_curve(y_true, y_prob)
    valid_idx = np.where(fpr <= target_fpr)[0]
    if len(valid_idx) == 0:
        return 1.0
    thr = float(thresholds[valid_idx[-1]])
    return min(max(thr, 0.0), 1.0)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE)."""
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


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T > 0 by minimizing validation NLL."""

    def nll_loss(T: float) -> float:
        scaled_probs = expit(val_logits / T)
        scaled_probs = np.clip(scaled_probs, 1e-7, 1.0 - 1e-7)
        return float(log_loss(y_val, scaled_probs))

    res = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def get_text_probabilities(
    models_dir: Path,
    processed_dir: Path,
) -> tuple[np.ndarray, np.ndarray, str, float]:
    """
    Load DistilBERT val/test probabilities if present; otherwise fall back to
    the saved `TF-IDF (word+char) + LogisticRegression` baseline.
    """
    db_val_path = models_dir / "distilbert_val_probs.npy"
    db_test_path = models_dir / "distilbert_test_probs.npy"
    if db_val_path.exists() and db_test_path.exists():
        val_probs = np.load(db_val_path).astype(np.float32)
        test_probs = np.load(db_test_path).astype(np.float32)
        # Check if DistilBERT metrics JSON has measured latency
        db_metrics_path = ROOT_DIR / "results" / "distilbert_metrics.json"
        text_latency_ms = 0.0
        if db_metrics_path.exists():
            with open(db_metrics_path, "r", encoding="utf-8") as f:
                text_latency_ms = float(json.load(f).get("Latency_ms_per_email", 0.0))
        return val_probs, test_probs, "DistilBERT", text_latency_ms

    # Graceful fallback to saved TF-IDF + LogisticRegression
    tfidf_path = models_dir / "tfidf_vectorizer.pkl"
    clf_path = models_dir / "baseline_tfidf_lr.pkl"
    if not (tfidf_path.exists() and clf_path.exists()):
        raise FileNotFoundError(
            "Neither DistilBERT predictions nor baseline TF-IDF+LR artifacts found in models/."
        )

    print("DistilBERT predictions not found; falling back to saved TF-IDF + LogisticRegression...")
    tfidf = joblib.load(tfidf_path)
    clf = joblib.load(clf_path)

    val_texts = load_split_texts(processed_dir, "val")
    test_texts = load_split_texts(processed_dir, "test")

    val_probs = clf.predict_proba(tfidf.transform(val_texts))[:, 1].astype(np.float32)
    test_probs = clf.predict_proba(tfidf.transform(test_texts))[:, 1].astype(np.float32)

    # Benchmark text fallback latency on 200 samples
    t0 = time.perf_counter()
    for txt in test_texts[:200]:
        _ = clf.predict_proba(tfidf.transform([txt]))[0, 1]
    text_latency_ms = ((time.perf_counter() - t0) * 1000.0) / min(200, len(test_texts))
    return val_probs, test_probs, "TF-IDF+LR (Fallback)", float(text_latency_ms)


def update_ablation_csv(ablation_path: Path, new_rows: list[dict]) -> pd.DataFrame:
    """Upsert rows by `Model` name into `results/model_ablation.csv`."""
    if ablation_path.exists():
        df = pd.read_csv(ablation_path)
    else:
        df = pd.DataFrame()

    for row in new_rows:
        if not df.empty and "Model" in df.columns:
            df = df[df["Model"] != row["Model"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

    df.to_csv(ablation_path, index=False)
    return df


def run_fusion(config_path: Path, use_temp_scaling: bool = True) -> pd.DataFrame:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    processed_dir = ROOT_DIR / cfg["data"]["processed_dir"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    results_dir = ROOT_DIR / cfg["paths"]["results_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    X_url_val, y_val = load_url_split(processed_dir, "val")
    X_url_test, y_test = load_url_split(processed_dir, "test")

    val_text_probs, test_text_probs, text_source, text_latency_ms = get_text_probabilities(
        models_dir, processed_dir
    )

    if len(val_text_probs) != len(y_val) or len(test_text_probs) != len(y_test):
        raise ValueError(
            f"Length mismatch between text probs ({len(val_text_probs)}, {len(test_text_probs)}) "
            f"and labels ({len(y_val)}, {len(y_test)}). Ensure full splits were evaluated."
        )

    # Load existing URL scaler or fit on val if missing
    scaler_path = models_dir / "url_scaler.pkl"
    if scaler_path.exists():
        url_scaler = joblib.load(scaler_path)
        X_url_val_s = url_scaler.transform(X_url_val).astype(np.float32)
        X_url_test_s = url_scaler.transform(X_url_test).astype(np.float32)
    else:
        url_scaler = StandardScaler()
        X_url_val_s = url_scaler.fit_transform(X_url_val).astype(np.float32)
        X_url_test_s = url_scaler.transform(X_url_test).astype(np.float32)

    # Use clipped log-odds of text probability + probability + scaled URL features
    val_text_logit = logit(np.clip(val_text_probs, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    test_text_logit = logit(np.clip(test_text_probs, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)

    X_meta_val = np.hstack([val_text_logit, X_url_val_s]).astype(np.float32)
    X_meta_test = np.hstack([test_text_logit, X_url_test_s]).astype(np.float32)

    fusion_cfg = cfg.get("fusion", {})
    C_val = float(fusion_cfg.get("C", 1.0))

    lr_kwargs = {"solver": "lbfgs", "max_iter": 1000, "random_state": seed}
    if C_val != 1.0:
        lr_kwargs["C"] = C_val
    meta_clf = LogisticRegression(**lr_kwargs)

    # Out-of-fold predictions on val for unbiased threshold & temperature fitting
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_val_logits = cross_val_predict(
        meta_clf, X_meta_val, y_val, cv=cv, method="decision_function"
    )
    oof_val_probs = expit(oof_val_logits)

    t0 = time.perf_counter()
    meta_clf.fit(X_meta_val, y_val)
    train_sec = time.perf_counter() - t0

    raw_test_logits = meta_clf.decision_function(X_meta_test)
    raw_test_probs = expit(raw_test_logits)

    # Optional Temperature Scaling
    n_bins = int(cfg.get("experiments", {}).get("calibration_bins", 15))
    ece_before = compute_ece(y_test, raw_test_probs, n_bins=n_bins)
    brier_before = float(brier_score_loss(y_test, raw_test_probs))

    if use_temp_scaling:
        T = fit_temperature(oof_val_logits, y_val)
        cal_val_probs = expit(oof_val_logits / T)
        cal_test_probs = expit(raw_test_logits / T)
        ece_after = compute_ece(y_test, cal_test_probs, n_bins=n_bins)
        brier_after = float(brier_score_loss(y_test, cal_test_probs))
        eval_val_probs, eval_test_probs = cal_val_probs, cal_test_probs
    else:
        T = 1.0
        ece_after, brier_after = ece_before, brier_before
        eval_val_probs, eval_test_probs = oof_val_probs, raw_test_probs

    thr_1pct = threshold_at_target_fpr(y_val, eval_val_probs, target_fpr=0.01)
    y_pred_05 = (eval_test_probs >= 0.5).astype(np.int64)
    y_pred_1pct = (eval_test_probs >= thr_1pct).astype(np.int64)

    # Measure meta-classifier overhead per email
    t_lat = time.perf_counter()
    for i in range(min(200, len(X_meta_test))):
        _ = meta_clf.decision_function(X_meta_test[i : i + 1])
    meta_latency_ms = ((time.perf_counter() - t_lat) * 1000.0) / min(200, len(X_meta_test))
    total_latency_ms = text_latency_ms + meta_latency_ms

    model_label = f"{text_source} + URL Late Fusion"
    fusion_row = {
        "Model": model_label,
        "Modality": "Late Fusion (Text + URL)",
        "Macro-F1": round(float(f1_score(y_test, y_pred_05, average="macro")), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, eval_test_probs)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, eval_test_probs)), 4),
        "Recall@1%FPR": round(float(recall_score(y_test, y_pred_1pct)), 4),
        "Val_Thr@1%FPR": round(thr_1pct, 4),
        "Latency_ms_per_email": round(total_latency_ms, 3),
        "Train_sec": round(train_sec, 3),
    }

    # Save fusion bundle
    fusion_bundle = {
        "meta_clf": meta_clf,
        "url_scaler": url_scaler,
        "temperature": T,
        "text_source": text_source,
        "val_thr_1pct_fpr": thr_1pct,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
    }
    joblib.dump(fusion_bundle, models_dir / "fusion_model.pkl")

    # Save dedicated fusion_ablation.csv and update model_ablation.csv
    fusion_df = pd.DataFrame([fusion_row])
    fusion_df.to_csv(results_dir / "fusion_ablation.csv", index=False)

    upsert_rows = [fusion_row]
    db_metrics_path = results_dir / "distilbert_metrics.json"
    if text_source == "DistilBERT" and db_metrics_path.exists():
        with open(db_metrics_path, "r", encoding="utf-8") as f:
            db_m = json.load(f)
        upsert_rows.insert(
            0,
            {k: db_m[k] for k in fusion_row.keys() if k in db_m},
        )

    ablation_df = update_ablation_csv(results_dir / "model_ablation.csv", upsert_rows)

    print(f"\n=== Late Fusion ({text_source}) Results ===")
    print(
        f"  Macro-F1={fusion_row['Macro-F1']:.4f} | ROC-AUC={fusion_row['ROC-AUC']:.4f} | "
        f"PR-AUC={fusion_row['PR-AUC']:.4f} | Recall@1%FPR={fusion_row['Recall@1%FPR']:.4f}"
    )
    print(
        f"  Calibration (T={T:.3f}): ECE {ece_before:.4f} -> {ece_after:.4f} | "
        f"Brier {brier_before:.4f} -> {brier_after:.4f}"
    )
    print(f"Saved fusion bundle to: {models_dir / 'fusion_model.pkl'}")
    print(f"Updated ablation table: {results_dir / 'model_ablation.csv'}")
    return ablation_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Late Fusion meta-classifier.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--no-temp-scaling", action="store_true", help="Disable Temperature Scaling.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_fusion(ROOT_DIR / args.config, use_temp_scaling=not args.no_temp_scaling)
