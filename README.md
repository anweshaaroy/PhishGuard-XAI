# PhishGuard-XAI

**PhishGuard-XAI** is a multi-modal phishing email detection and explainability framework combining **lexical & transformer text representations** (`TF-IDF` word/char n-grams + fine-tuned `DistilBERT`) with **URL & email metadata features** (`tldextract` + regex), **Explainable AI** (`LIME` + `SHAP`), **Adversarial Evasion Stress Testing**, **XAI Faithfulness Evaluation**, and **Uncertainty Calibration** (Temperature Scaling, ECE, Brier Score), served with an interactive **Streamlit** application.

---

## Research Questions

- **RQ1 (Modality Ablation):** Does combining URL/metadata signals with `TF-IDF` or `DistilBERT` improve phishing detection under strict operational false-positive constraints (**Recall @ 1% FPR**)?
- **RQ2 (Adversarial Robustness):** How vulnerable are lexical, tabular-augmented, and transformer classifiers to character-level evasion attacks (spacing, leetspeak, Cyrillic homoglyphs, zero-width spaces)?
- **RQ3 (XAI Faithfulness):** Are `LIME` token attributions causally faithful (**Comprehensiveness** and **Sufficiency**) compared to a random-token baseline?
- **RQ4 (Uncertainty Calibration):** How effectively does post-hoc **Temperature Scaling** reduce **ECE** and **Brier Score** across classical and neural models?

---

## System Architecture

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
| - DistilBERT (256 tokens) |                   | - 14 structural/urgency    |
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

**Tech Stack:** Python 3.12, PyTorch, Hugging Face `transformers`, `scikit-learn`, `xgboost`, `tldextract`, `lime`, `shap`, `matplotlib`, `streamlit`.

---

## Dataset & Preprocessing

- **Primary Dataset:** `data/phishing_email.csv` (`82,486` raw emails)
- **Cleaning & Leakage Prevention:** Dropped `1` null/empty row and removed `408` exact duplicates *before* stratified splitting.
- **Final Splits (`seed=42`):** `82,077` clean emails (`47.8%` ham / `52.2%` phishing) split `70 / 15 / 15` into:
  - `train`: `57,453`
  - `val`: `12,312`
  - `test`: `12,312`

---

## Reproduction Commands

```powershell
# 1. Preprocess dataset & extract 14 URL/metadata features
.\venv\Scripts\python.exe data\preprocess.py --config configs\config.yaml

# 2. Train & evaluate classical baselines (RQ1 Part A)
.\venv\Scripts\python.exe src\train_baselines.py

# 3. Fine-tune DistilBERT (recommended on Google Colab T4 GPU) & run Late Fusion (RQ1 Part B)
.\venv\Scripts\python.exe src\train_distilbert.py --config configs\config.yaml --epochs 3 --batch-size 16 --max-length 256
.\venv\Scripts\python.exe src\fusion_model.py

# 4. Run RQ2 Adversarial Evasion Stress Test (200 phishing test emails)
.\venv\Scripts\python.exe experiments\adversarial_evasion.py

# 5. Run RQ3 XAI Faithfulness Evaluation (50 phishing test emails, top-k=5)
.\venv\Scripts\python.exe experiments\xai_faithfulness.py

# 6. Run RQ4 Uncertainty Calibration & Reliability Diagrams (10 bins)
.\venv\Scripts\python.exe experiments\calibration_eval.py

# 7. Launch Interactive Streamlit Demo
.\venv\Scripts\streamlit.exe run src\app.py
```

---

## Experimental Results

### RQ1: Modality Ablation (`results/model_ablation.csv`)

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

![Baseline Ablation](results/baseline_ablation.png)
![ROC Curves](results/roc_curves.png)

---

### RQ2: Adversarial Evasion Stress Test (`results/evasion_asr.csv`, 200 Phishing Emails)

| Model | Spacing ASR | Leetspeak ASR | Homoglyph ASR | Zero-Width ASR |
| :--- | :---: | :---: | :---: | :---: |
| `TF-IDF + LR` | 0.0% | 0.5% | 0.5% | 1.0% |
| `TF-IDF + URL + LR` | 0.0% | 0.0% | 0.0% | 0.5% |
| `TF-IDF + URL + XGBoost` | 0.5% | 0.5% | 0.5% | 0.5% |
| `DistilBERT` | **0.0%** | **0.0%** | **0.0%** | **0.0%** |
| `DistilBERT + URL Fusion` | **0.0%** | **0.0%** | **0.0%** | **0.0%** |

![Adversarial Evasion ASR](results/evasion_asr.png)

---

### RQ3: XAI Faithfulness Evaluation (`results/xai_faithfulness.csv`, 50 Phishing Emails, Top-$k=5$)

| Method | Mean Orig Prob | Mean Deleted Prob | Mean Retained Prob | Comprehensiveness ($\uparrow$) | Sufficiency ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LIME (Top-5)` | 0.9656 | 0.7999 | 0.9967 | **0.1658** | **-0.0311** |
| `Random-5 Baseline` | 0.9656 | 0.9477 | 0.8376 | 0.0179 | 0.1280 |

![XAI Faithfulness](results/xai_faithfulness.png)

---

### RQ4: Uncertainty Calibration (`results/calibration_summary.csv`, 10 Bins)

| Model | Temperature $T$ | ECE Before | ECE After | Brier Before | Brier After |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + LR` | 0.5709 | 0.02266 | 0.00536 | 0.01553 | 0.01425 |
| `TF-IDF + URL + LR` | 0.5573 | 0.02349 | 0.00430 | 0.01503 | 0.01362 |
| `DistilBERT` | 1.9076 | 0.00445 | **0.00168** | 0.00439 | 0.00409 |
| `DistilBERT + URL Fusion` | 1.0134 | 0.00188 | 0.00208 | 0.00407 | **0.00406** |

![Reliability Diagrams](results/reliability_diagram.png)

---

## Key Research Insights & Limitations

1. **Subword & Contextual Resilience (RQ2):** `DistilBERT` and `DistilBERT + URL Fusion` achieved `0.0%` ASR across all four character-level perturbations, and adding URL/metadata features to `TF-IDF + LR` halved its zero-width/leetspeak/homoglyph ASR. Isolated keyword obfuscation fails to fool models that leverage surrounding email context and subword/character n-grams.
2. **Why URL-Only Features Underperformed at 1% FPR (RQ1):** In `data/phishing_email.csv`, `text_combined` was pre-normalized (punctuation and URL schemes stripped in many rows), leaving only `3` of `14` tabular features active on `phishing_email.csv`. Consequently, tabular-only `URL/Metadata + XGBoost` achieved `0.7802` ROC-AUC but `0.1144` Recall@1%FPR; richer raw-header datasets (`Nazario.csv`, `Nigerian_Fraud.csv`) are configured in `configs/config.yaml` for future OOD evaluation.
3. **Causal Faithfulness of LIME (RQ3):** Deleting `LIME (Top-5)` tokens caused an average phishing probability drop of `0.1658` (`9.3x` larger than `Random-5`'s `0.0179`), while retaining *only* the top-5 LIME tokens preserved `0.9967` phishing confidence (`Sufficiency = -0.0311`), confirming that LIME identifies genuinely causal lexical indicators.
4. **Calibration Behaviour (RQ4):** Linear `TF-IDF` models were slightly underconfident (`T < 1`), whereas `DistilBERT` exhibited classic neural overconfidence (`T = 1.9076`); Temperature Scaling reduced `DistilBERT` ECE by `2.6x` (`0.00445 -> 0.00168`) and `TF-IDF + URL + LR` ECE by `5.5x` (`0.02349 -> 0.00430`).
