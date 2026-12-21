<div align="center">

# 🛡️ PhishGuard-XAI

**Multi-Modal Phishing Email Detection with Explainable AI, Adversarial Robustness, and Uncertainty Calibration**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-DistilBERT-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189FDD?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

</div>

---

## 📌 Overview

**PhishGuard-XAI** is a research-grade, multi-modal phishing email classifier combining **lexical & transformer text representations** (`TF-IDF` word/char n-grams + fine-tuned `DistilBERT`) with **URL & sender metadata features** (`tldextract` + regex). Beyond raw accuracy, the framework systematically evaluates **operational Recall @ 1% FPR**, **adversarial evasion robustness**, **XAI causal faithfulness**, and **post-hoc probability calibration**, paired with an interactive **Streamlit** application.

### 🔬 Core Research Questions

| RQ | Focus | Evaluation Protocol |
| :---: | :--- | :--- |
| **RQ1** | **Modality Ablation** | Compare `TF-IDF`, `URL/Metadata`, `DistilBERT`, and `Late Fusion` on Macro-F1, ROC-AUC, PR-AUC, **Recall @ 1% FPR**, and latency (`ms/email`). |
| **RQ2** | **Adversarial Robustness** | Measure **Attack Success Rate (ASR %)** on 200 phishing emails under Spacing, Leetspeak, Cyrillic Homoglyph, and Zero-Width (`\u200b`) perturbations. |
| **RQ3** | **XAI Faithfulness** | Evaluate `LIME` top-$k$ ($k=5$) tokens via **Comprehensiveness** and **Sufficiency** against a Random-$k$ baseline. |
| **RQ4** | **Uncertainty Calibration** | Measure **ECE** (10 bins) and **Brier Score** before vs. after **Temperature Scaling** with Reliability Diagrams. |

---

## 🏗️ System Architecture

```text
                       +------------------------------+
                       |   Raw Email (Subject/Body)   |
                       +--------------+---------------+
                                      |
              +-----------------------+-----------------------+
              v                                               v
+---------------------------+                   +----------------------------+
|   Text Representations    |                   | URL & Metadata Extractor   |
| - TF-IDF (word + char_wb) |                   | - tldextract + regex       |
| - DistilBERT (256 tokens) |                   | - 14 structural & urgency  |
+-------------+-------------+                   +-------------+--------------+
              |                                               |
              +-----------------------+-----------------------+
                                      v
                 +-----------------------------------------+
                 |  Late Fusion + Temperature Scaling (T)  |
                 +--------------------+--------------------+
                                      |
         +----------------------------+----------------------------+
         v                            v                            v
+-----------------+        +---------------------+       +-------------------+
|  LIME & SHAP    |        | Adversarial Evasion |       |  Streamlit Demo   |
| (RQ3 Faithfulness)       |     (RQ2 ASR)       |       |   (src/app.py)    |
+-----------------+        +---------------------+       +-------------------+
```

---

## 📊 Dataset & Leakage-Free Pipeline

- **Primary Dataset:** `data/phishing_email.csv` (`82,486` raw emails)
- **Deduplication:** Dropped `1` null/empty row and removed `408` exact duplicates *before* splitting to prevent train/val/test leakage.
- **Stratified Splits (`seed=42`, `70/15/15`):** `82,077` clean emails (`47.8%` ham / `52.2%` phishing)
  - `train`: **57,453** | `val`: **12,312** | `test`: **12,312**
- **14 URL & Metadata Features:** `url_count`, `avg_url_len`, `max_url_len`, `max_subdomain_depth`, `has_ip_url`, `has_at_symbol`, `has_suspicious_tld`, `num_digits_in_urls`, `num_hyphens_in_urls`, `urgency_keyword_count`, `subject_len`, `body_len`, `uppercase_ratio`, `exclamation_count`.

---

## 📈 Experimental Results

### 1️⃣ RQ1: Modality Ablation (`results/model_ablation.csv`)

| Model | Modality | Macro-F1 | ROC-AUC | PR-AUC | Recall@1%FPR | Latency (ms/email) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF (word+char) + LogisticRegression` | Text only | 0.9816 | 0.9983 | 0.9985 | 0.9704 | 1.336 |
| `URL/Metadata + LogisticRegression` | Tabular only | 0.6500 | 0.6685 | 0.6879 | 0.0999 | 0.270 |
| `URL/Metadata + XGBoost` | Tabular only | 0.7146 | 0.7802 | 0.7847 | 0.1144 | 0.372 |
| `TF-IDF + URL/Metadata + LogisticRegression` | Combined (Text + URL) | 0.9822 | 0.9985 | 0.9986 | 0.9725 | 1.723 |
| `TF-IDF + URL/Metadata + XGBoost` | Combined (Text + URL) | 0.9668 | 0.9955 | 0.9958 | 0.8984 | 1.845 |
| `TF-IDF+LR (Fallback) + URL Late Fusion` | Late Fusion (Text + URL) | 0.9834 | 0.9984 | 0.9986 | 0.9709 | 1.463 |
| `DistilBERT (Text only)` | Text only | 0.9951 | **0.9998** | **0.9998** | **0.9978** | 7.084 *(CUDA)* |
| `DistilBERT + URL Late Fusion` | Late Fusion (Text + URL) | **0.9952** | 0.9997 | **0.9998** | 0.9977 | 7.147 |

<p align="center">
  <img src="results/baseline_ablation.png" alt="Baseline Ablation" width="49%"/>
  <img src="results/roc_curves.png" alt="ROC Curves" width="49%"/>
</p>

---

### 2️⃣ RQ2: Adversarial Evasion Stress Test (`results/evasion_asr.csv`, 200 Phishing Emails)

| Model | Spacing ASR | Leetspeak ASR | Homoglyph ASR | Zero-Width ASR |
| :--- | :---: | :---: | :---: | :---: |
| `TF-IDF + LR` | 0.0% | 0.5% | 0.5% | 1.0% |
| `TF-IDF + URL + LR` | 0.0% | 0.0% | 0.0% | 0.5% |
| `TF-IDF + URL + XGBoost` | 0.5% | 0.5% | 0.5% | 0.5% |
| `DistilBERT` | **0.0%** | **0.0%** | **0.0%** | **0.0%** |
| `DistilBERT + URL Fusion` | **0.0%** | **0.0%** | **0.0%** | **0.0%** |

<p align="center">
  <img src="results/evasion_asr.png" alt="Adversarial Evasion ASR" width="75%"/>
</p>

---

### 3️⃣ RQ3: XAI Faithfulness Evaluation (`results/xai_faithfulness.csv`, 50 Phishing Emails, Top-$k=5$)

| Method | Mean Orig Prob | Mean Deleted Prob | Mean Retained Prob | Comprehensiveness ($\uparrow$) | Sufficiency ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LIME (Top-5)` | 0.9656 | 0.7999 | 0.9967 | **0.1658** | **-0.0311** |
| `Random-5 Baseline` | 0.9656 | 0.9477 | 0.8376 | 0.0179 | 0.1280 |

<p align="center">
  <img src="results/xai_faithfulness.png" alt="XAI Faithfulness" width="70%"/>
</p>

---

### 4️⃣ RQ4: Uncertainty Calibration (`results/calibration_summary.csv`, 10 Bins)

| Model | Temperature $T$ | ECE Before | ECE After | Brier Before | Brier After |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + LR` | 0.5709 | 0.02266 | 0.00536 | 0.01553 | 0.01425 |
| `TF-IDF + URL + LR` | 0.5573 | 0.02349 | 0.00430 | 0.01503 | 0.01362 |
| `DistilBERT` | 1.9076 | 0.00445 | **0.00168** | 0.00439 | 0.00409 |
| `DistilBERT + URL Fusion` | 1.0134 | 0.00188 | 0.00208 | 0.00407 | **0.00406** |

<p align="center">
  <img src="results/reliability_diagram.png" alt="Reliability Diagrams" width="95%"/>
</p>

---

## 💡 Key Research Insights & Limitations

1. **Subword & Contextual Resilience (RQ2):** `DistilBERT` and `DistilBERT + URL Fusion` achieved `0.0%` ASR across all four character-level perturbations, while augmenting `TF-IDF + LR` with URL/metadata features halved its zero-width/leetspeak/homoglyph ASR. Isolated keyword obfuscation fails when models leverage global context and subword/character n-grams.
2. **Why URL-Only Features Underperformed at 1% FPR (RQ1):** In `data/phishing_email.csv`, `text_combined` was pre-normalized (punctuation and URL schemes stripped in many rows), leaving only `3` of `14` tabular features active. Tabular-only `URL/Metadata + XGBoost` still reached `0.7802` ROC-AUC (`0.1144` Recall@1%FPR); raw-header corpora (`Nazario.csv`, `Nigerian_Fraud.csv`) are configured in `configs/config.yaml` for OOD evaluation.
3. **Causal Faithfulness of LIME (RQ3):** Deleting `LIME (Top-5)` tokens dropped mean phishing probability by `0.1658` (**9.3×** larger than `Random-5`'s `0.0179`), while retaining *only* the top-5 LIME tokens preserved `0.9967` confidence (`Sufficiency = -0.0311`).
4. **Calibration Behaviour (RQ4):** Linear `TF-IDF` models were slightly underconfident ($T < 1$), whereas `DistilBERT` exhibited classic neural overconfidence ($T = 1.9076$); Temperature Scaling cut `DistilBERT` ECE by **2.6×** (`0.00445 -> 0.00168`) and `TF-IDF + URL + LR` ECE by **5.5×** (`0.02349 -> 0.00430`).

---

## 🚀 Quickstart & Reproduction

<details>
<summary><b>Click to expand setup, training, experiment, and demo commands</b></summary>

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess dataset & extract 14 URL/metadata features
.\venv\Scripts\python.exe data\preprocess.py --config configs\config.yaml

# 3. Train & evaluate classical baselines (RQ1 Part A)
.\venv\Scripts\python.exe src\train_baselines.py

# 4. Fine-tune DistilBERT (Colab T4 GPU recommended) & run Late Fusion (RQ1 Part B)
.\venv\Scripts\python.exe src\train_distilbert.py --config configs\config.yaml --epochs 3 --batch-size 16 --max-length 256
.\venv\Scripts\python.exe src\fusion_model.py

# 5. Run RQ2 Adversarial Evasion Stress Test (200 phishing emails)
.\venv\Scripts\python.exe experiments\adversarial_evasion.py

# 6. Run RQ3 XAI Faithfulness Evaluation (50 phishing emails, top-k=5)
.\venv\Scripts\python.exe experiments\xai_faithfulness.py

# 7. Run RQ4 Uncertainty Calibration & Reliability Diagrams
.\venv\Scripts\python.exe experiments\calibration_eval.py

# 8. Launch Interactive Streamlit Demo
.\venv\Scripts\streamlit.exe run src\app.py
```

</details>

---

## 📁 Project Structure

```text
PhishGuard-XAI/
├── configs/config.yaml              # Centralized hyperparameters, paths, TLD & keyword lists
├── data/
│   ├── preprocess.py                # Cleaning, deduplication, stratified split, feature caching
│   └── url_features.py              # tldextract + regex 14-feature extractor
├── src/
│   ├── train_baselines.py           # TF-IDF, URL/Metadata, and combined RQ1 baselines
│   ├── train_distilbert.py          # Colab T4-ready DistilBERT fine-tuning
│   ├── fusion_model.py              # Late Fusion meta-classifier + Temperature Scaling
│   ├── explainer.py                 # LIME text & SHAP tabular explainers + HTML highlighter
│   └── app.py                       # Interactive Streamlit web application
├── experiments/
│   ├── adversarial_evasion.py       # RQ2: 4-perturbation ASR evaluation
│   ├── xai_faithfulness.py          # RQ3: Comprehensiveness & Sufficiency evaluation
│   └── calibration_eval.py          # RQ4: ECE, Brier Score, Reliability Diagrams
└── results/                         # Measured CSV tables & publication-ready plots
```
