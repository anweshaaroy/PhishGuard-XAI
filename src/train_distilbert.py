"""
DistilBERT Fine-Tuning Script (Colab T4 GPU-ready & CPU-compatible) for PhishGuard-XAI.

Fine-tunes `distilbert-base-uncased` on `data/processed/train.csv`, selects the best
checkpoint on `val.csv` by ROC-AUC, saves the model to `models/distilbert_best/`,
and exports `distilbert_{val,test}_{probs,logits}.npy` to `models/` so downstream
late fusion and calibration run on CPU without requiring a GPU.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class EmailTextDataset(Dataset):
    """Lightweight dataset holding raw text strings and binary labels."""

    def __init__(self, texts: list[str], labels: np.ndarray) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], int(self.labels[idx])


def make_collate_fn(tokenizer, max_length: int):
    def collate_fn(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    return collate_fn


def load_split(
    processed_dir: Path,
    split_name: str,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(
        processed_dir / f"{split_name}.csv",
        usecols=["text_combined", "label"],
    )
    if max_samples is not None and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    texts = df["text_combined"].fillna("").astype(str).tolist()
    labels = df["label"].to_numpy(dtype=np.int64)
    return texts, labels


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


@torch.no_grad()
def predict_logits(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
    use_fp16: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs.logits.detach().cpu().float().numpy())
    logits = np.concatenate(all_logits, axis=0)
    # Positive class (label=1) logit difference and softmax probability
    probs = torch.softmax(torch.from_numpy(logits), dim=-1)[:, 1].numpy()
    pos_logits = (logits[:, 1] - logits[:, 0]).astype(np.float32)
    return pos_logits, probs.astype(np.float32)


@torch.no_grad()
def benchmark_latency(
    model: AutoModelForSequenceClassification,
    tokenizer,
    texts: list[str],
    max_length: int,
    device: torch.device,
    n_samples: int = 100,
) -> float:
    model.eval()
    sample_texts = texts[: min(n_samples, len(texts))]
    for txt in sample_texts[:5]:
        enc = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        _ = model(**enc)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for txt in sample_texts:
        enc = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        _ = model(**enc)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(elapsed_ms / len(sample_texts))


def train_distilbert(args: argparse.Namespace) -> dict:
    cfg = load_config(ROOT_DIR / args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    distil_cfg = cfg.get("distilbert", {})
    model_name = distil_cfg.get("model_name", "distilbert-base-uncased")
    max_length = args.max_length or 256
    batch_size = args.batch_size or int(distil_cfg.get("batch_size", 16))
    eval_batch_size = int(distil_cfg.get("eval_batch_size", 32))
    epochs = args.epochs or int(distil_cfg.get("epochs", 3))
    lr = args.lr or float(distil_cfg.get("learning_rate", 2e-5))
    weight_decay = float(distil_cfg.get("weight_decay", 0.01))

    processed_dir = ROOT_DIR / cfg["data"]["processed_dir"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    results_dir = ROOT_DIR / cfg["paths"]["results_dir"]
    best_ckpt_dir = models_dir / "distilbert_best"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_fp16 = bool(device.type == "cuda" and distil_cfg.get("fp16", True))
    print(f"Using device: {device} | fp16={use_fp16} | max_length={max_length} | epochs={epochs}")

    train_texts, y_train = load_split(processed_dir, "train", args.max_train_samples, seed)
    val_texts, y_val = load_split(processed_dir, "val", args.max_eval_samples, seed)
    test_texts, y_test = load_split(processed_dir, "test", args.max_eval_samples, seed)
    print(f"Loaded splits: train={len(train_texts):,}, val={len(val_texts):,}, test={len(test_texts):,}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    collate_fn = make_collate_fn(tokenizer, max_length=max_length)

    train_loader = DataLoader(
        EmailTextDataset(train_texts, y_train),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        EmailTextDataset(val_texts, y_val),
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        EmailTextDataset(test_texts, y_test),
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_val_auc = -1.0
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        val_logits, val_probs = predict_logits(model, val_loader, device, use_fp16)
        val_auc = float(roc_auc_score(y_val, val_probs))
        val_f1 = float(f1_score(y_val, (val_probs >= 0.5).astype(np.int64), average="macro"))
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | val_Macro-F1={val_f1:.4f} | val_ROC-AUC={val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            model.save_pretrained(best_ckpt_dir)
            tokenizer.save_pretrained(best_ckpt_dir)
            np.save(models_dir / "distilbert_val_probs.npy", val_probs)
            np.save(models_dir / "distilbert_val_logits.npy", val_logits)

    train_sec = time.perf_counter() - train_start

    # Reload best checkpoint for final test evaluation & export
    best_model = AutoModelForSequenceClassification.from_pretrained(best_ckpt_dir).to(device)
    val_probs = np.load(models_dir / "distilbert_val_probs.npy")
    test_logits, test_probs = predict_logits(best_model, test_loader, device, use_fp16)
    np.save(models_dir / "distilbert_test_probs.npy", test_probs)
    np.save(models_dir / "distilbert_test_logits.npy", test_logits)

    thr_1pct = threshold_at_target_fpr(y_val, val_probs, target_fpr=0.01)
    y_pred_05 = (test_probs >= 0.5).astype(np.int64)
    y_pred_1pct = (test_probs >= thr_1pct).astype(np.int64)
    latency_ms = benchmark_latency(best_model, tokenizer, test_texts, max_length, device, n_samples=100)

    metrics = {
        "Model": "DistilBERT (Text only)",
        "Modality": "Text only",
        "Macro-F1": round(float(f1_score(y_test, y_pred_05, average="macro")), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, test_probs)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, test_probs)), 4),
        "Recall@1%FPR": round(float(recall_score(y_test, y_pred_1pct)), 4),
        "Val_Thr@1%FPR": round(thr_1pct, 4),
        "Latency_ms_per_email": round(latency_ms, 3),
        "Train_sec": round(train_sec, 2),
        "Device": str(device),
        "Max_length": max_length,
        "Epochs": epochs,
    }

    metrics_path = results_dir / "distilbert_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== DistilBERT Test Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"Saved best checkpoint to: {best_ckpt_dir}")
    print(f"Saved val/test probs & logits to: {models_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for phishing detection.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--max-length", type=int, default=256, help="Max token sequence length.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for quick smoke tests.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap for val/test smoke tests.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


if __name__ == "__main__":
    train_distilbert(parse_args())
