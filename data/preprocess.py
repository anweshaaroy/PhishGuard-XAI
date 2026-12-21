"""
Data Ingestion, Deduplication, Stratified Splitting & Feature Caching for PhishGuard-XAI.

Loads the primary dataset configured in `configs/config.yaml`, normalizes schema,
drops nulls, removes exact and normalized duplicates BEFORE splitting (to prevent
train/val/test leakage), produces stratified train/val/test CSVs in `data/processed/`,
and caches extracted URL & metadata feature matrices.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

# Allow running both as `python data/preprocess.py` and `python -m data.preprocess`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.url_features import FEATURE_NAMES, URLFeatureExtractor  # noqa: E402

_WHITESPACE_RE = re.compile(r"\s+")


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_text_for_dedup(text: str) -> str:
    """Lowercase and collapse whitespace for near-exact duplicate detection."""
    return _WHITESPACE_RE.sub(" ", str(text).lower()).strip()


def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize varying dataset schemas into a unified DataFrame with:
    `text_combined`, `subject`, `body`, `sender`, `label`.
    """
    col_map = {c.lower().strip(): c for c in df.columns}

    # Resolve label column
    label_col = None
    for candidate in ("label", "email type", "target", "class", "is_phishing"):
        if candidate in col_map:
            label_col = col_map[candidate]
            break
    if label_col is None:
        raise ValueError(f"Could not locate label column in {list(df.columns)}")

    out = pd.DataFrame(index=df.index)

    # Extract optional structured text columns
    subj_col = col_map.get("subject")
    body_col = col_map.get("body") or col_map.get("email text") or col_map.get("text")
    sender_col = col_map.get("sender")
    comb_col = col_map.get("text_combined")

    out["subject"] = df[subj_col] if subj_col else ""
    out["body"] = df[body_col] if body_col else ""
    out["sender"] = df[sender_col] if sender_col else ""

    if comb_col:
        out["text_combined"] = df[comb_col]
    elif subj_col or body_col:
        s = out["subject"].fillna("").astype(str)
        b = out["body"].fillna("").astype(str)
        out["text_combined"] = (s + " " + b).str.strip()
    else:
        raise ValueError(f"Could not locate text column(s) in {list(df.columns)}")

    out["label"] = df[label_col]
    return out


def clean_and_deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop nulls/empty texts and remove exact + normalized duplicate emails."""
    raw_rows = len(df)

    # Coerce labels (handles 0/1 or string labels if any)
    if df["label"].dtype == object:
        label_str = df["label"].astype(str).str.strip().str.lower()
        mapping = {
            "1": 1,
            "0": 0,
            "phishing": 1,
            "phishing email": 1,
            "spam": 1,
            "ham": 0,
            "safe": 0,
            "safe email": 0,
            "legitimate": 0,
        }
        df = df.copy()
        df["label"] = label_str.map(mapping)

    df = df.dropna(subset=["text_combined", "label"]).copy()
    df["text_combined"] = df["text_combined"].astype(str)
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["sender"] = df["sender"].fillna("").astype(str)
    df = df[df["text_combined"].str.strip().str.len() > 0].copy()
    df["label"] = df["label"].astype(int)
    after_null_rows = len(df)

    # Exact duplicate removal
    df = df.drop_duplicates(subset=["text_combined"]).copy()
    after_exact_dedup = len(df)

    # Normalized duplicate removal (prevents whitespace/case leakage across splits)
    df["_norm_text"] = df["text_combined"].map(normalize_text_for_dedup)
    df = df[df["_norm_text"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["_norm_text"]).drop(columns=["_norm_text"]).reset_index(drop=True)
    after_norm_dedup = len(df)

    stats = {
        "raw_rows": raw_rows,
        "null_or_empty_dropped": raw_rows - after_null_rows,
        "exact_duplicates_removed": after_null_rows - after_exact_dedup,
        "normalized_duplicates_removed": after_exact_dedup - after_norm_dedup,
        "total_duplicates_removed": after_null_rows - after_norm_dedup,
        "clean_rows": after_norm_dedup,
    }
    return df, stats


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic stratified train / val / test splits."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["label"],
        random_state=seed,
    )
    rel_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def extract_and_save_url_features(
    splits: dict[str, pd.DataFrame],
    processed_dir: Path,
    suspicious_tlds: list[str] | None = None,
    urgency_keywords: list[str] | None = None,
) -> None:
    """Extract URL/metadata features for each split and save compressed `.npz` matrices."""
    extractor = URLFeatureExtractor(
        suspicious_tlds=suspicious_tlds,
        urgency_keywords=urgency_keywords,
    )
    for split_name, split_df in splits.items():
        X_url = extractor.transform(split_df)
        out_path = processed_dir / f"{split_name}_url_features.npz"
        np.savez_compressed(
            out_path,
            X=X_url,
            y=split_df["label"].to_numpy(dtype=np.int64),
            feature_names=np.asarray(FEATURE_NAMES),
        )


def load_url_features(npz_path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Helper to load cached URL feature matrices saved by `extract_and_save_url_features`."""
    data = np.load(npz_path, allow_pickle=False)
    return data["X"], data["y"], data["feature_names"].tolist()


def run_preprocessing(config_path: str | Path) -> dict:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    data_cfg = cfg["data"]
    url_cfg = cfg.get("url_features", {})

    primary_path = ROOT_DIR / data_cfg["primary_dataset"]
    processed_dir = ROOT_DIR / data_cfg["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT_DIR / cfg.get("paths", {}).get("results_dir", "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading primary dataset: {primary_path}")
    raw_df = pd.read_csv(primary_path)
    std_df = standardize_dataframe(raw_df)
    clean_df, dedup_stats = clean_and_deduplicate(std_df)

    split_cfg = data_cfg["splits"]
    train_df, val_df, test_df = stratified_split(
        clean_df,
        train_ratio=float(split_cfg["train"]),
        val_ratio=float(split_cfg["val"]),
        test_ratio=float(split_cfg["test"]),
        seed=seed,
    )

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, sdf in splits.items():
        sdf.to_csv(processed_dir / f"{name}.csv", index=False)

    print("Extracting URL & metadata features...")
    extract_and_save_url_features(
        splits=splits,
        processed_dir=processed_dir,
        suspicious_tlds=url_cfg.get("suspicious_tlds"),
        urgency_keywords=url_cfg.get("urgency_keywords"),
    )

    class_counts = clean_df["label"].value_counts().sort_index().to_dict()
    class_balance = {
        str(k): {"count": int(v), "ratio": round(float(v) / len(clean_df), 4)}
        for k, v in class_counts.items()
    }
    split_sizes = {
        name: {
            "rows": len(sdf),
            "phishing": int((sdf["label"] == 1).sum()),
            "ham": int((sdf["label"] == 0).sum()),
        }
        for name, sdf in splits.items()
    }

    summary = {
        "primary_dataset": str(data_cfg["primary_dataset"]),
        "seed": seed,
        **dedup_stats,
        "class_balance": class_balance,
        "splits": split_sizes,
        "url_feature_count": len(FEATURE_NAMES),
        "url_feature_names": FEATURE_NAMES,
    }

    stats_path = results_dir / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Preprocessing Summary ===")
    print(f"Total raw rows:           {summary['raw_rows']:,}")
    print(f"Null/empty dropped:       {summary['null_or_empty_dropped']:,}")
    print(f"Duplicates removed:       {summary['total_duplicates_removed']:,} "
          f"(exact={summary['exact_duplicates_removed']:,}, "
          f"normalized={summary['normalized_duplicates_removed']:,})")
    print(f"Final clean rows:         {summary['clean_rows']:,}")
    print(f"Class balance:            {class_balance}")
    print(f"Split sizes:              train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")
    print(f"Saved processed CSVs & URL feature matrices to: {processed_dir}")
    print(f"Saved dataset stats to:   {stats_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess phishing email dataset.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    run_preprocessing(ROOT_DIR / args.config)


if __name__ == "__main__":
    main()
