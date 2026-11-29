# Smart Invoice & Expense Intelligence System

An end-to-end Python computer vision, NLP, machine learning, statistical anomaly detection, and analytics platform that transforms raw receipt/invoice images into structured SQLite records and answers plain-English spending questions through a CLI, an NLTK chatbot, and an interactive Streamlit dashboard.

---

## Architecture

```mermaid
flowchart LR
    A[Receipt / Invoice Image] --> B[OpenCV Preprocessing<br/>vision/preprocess.py]
    B --> C[Tesseract OCR<br/>vision/ocr.py]
    C --> D[NLTK Cleaning & Extraction<br/>nlp/clean.py & nlp/extract.py]
    D --> E[TF-IDF + LogReg Classifier<br/>ml/train.py & ml/predict.py]
    D --> F[InvoicePipeline CLI<br/>main.py]
    E --> F
    F --> G[(SQLite Database<br/>db/schema.sql & db/database.py)]
    G --> H[Pandas / Matplotlib EDA<br/>analysis/eda.py]
    G --> I[SciPy Z-Score, IQR & Kruskal-Wallis<br/>analysis/anomalies.py]
    G --> J[Trie / HashMap / Min-Heap<br/>algo/]
    G --> K[NLTK Intent Chatbot<br/>chatbot/bot.py]
    G --> L[Streamlit Dashboard<br/>app.py]
```

**Pipeline:**
`Receipt image -> OpenCV preprocessing -> Tesseract OCR -> NLTK field extraction -> ML expense classification -> SciPy anomaly detection -> SQLite -> chatbot + Streamlit dashboard`

---

## Project Structure

```text
Smart Invoice & Expense Intelligence System/
├── algo/
│   ├── duplicates.py      # O(1)-avg HashMap duplicate detector (vendor + date + total)
│   ├── ranking.py         # O(M log K) Min-Heap top-N vendor spenders + benchmarks
│   └── trie.py            # O(L) Trie for case-insensitive vendor autocomplete
├── analysis/
│   ├── anomalies.py       # SciPy z-score, IQR, Kruskal-Wallis & ANOVA tests
│   └── eda.py             # Pandas cleaning, CSV export, Matplotlib EDA charts
├── chatbot/
│   └── bot.py             # NLTK tokenized/lemmatized intent & entity chatbot
├── data/
│   ├── charts/            # Generated EDA spend charts (category, month, vendor)
│   ├── images/            # 22 synthetic receipt images (clean, tilted, perspective, shadow)
│   ├── labels/            # Ground-truth JSON labels for OCR & NLP evaluation
│   ├── samples/           # 5 before/after OpenCV preprocessing comparison images
│   ├── expenses.csv       # Cleaned expense export
│   └── invoices.db        # SQLite database
├── db/
│   ├── database.py        # Dataclasses + DatabaseManager CRUD, monthly agg & JOIN queries
│   └── schema.sql         # Relational schema (vendors, categories, invoices, items)
├── ml/
│   ├── models/            # Saved joblib TF-IDF + LogisticRegression model bundle
│   ├── predict.py         # ExpenseClassifier inference & confidence scoring
│   └── train.py           # StratifiedKFold + GridSearchCV training & evaluation
├── nlp/
│   ├── clean.py           # OCR noise cleanup, NLTK tokenization, POS & lemmatization
│   └── extract.py         # Regex + NLTK structured field & line-item extraction
├── tests/                 # Per-module pytest suite across all 11 phases
├── vision/
│   ├── ocr.py             # Tesseract OCR wrapper + raw vs. preprocessed benchmark
│   ├── preprocess.py      # Grayscale, denoise, adaptive threshold, deskew, perspective crop
│   └── synthetic_data.py  # Synthetic receipt generator (used since SROIE/CORD unavailable locally)
├── app.py                 # Streamlit 4-tab interactive dashboard
├── config.py              # Centralized paths, thresholds, and logging configuration
├── main.py                # InvoicePipeline batch/single-image CLI orchestrator
├── requirements.txt
└── README.md
```

---

## Setup & Installation

1. **Create and activate a Python 3.10+ virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install Tesseract OCR**
   - **Windows:** Install Tesseract OCR (e.g. `winget install tesseract-ocr.tesseract`) or set `TESSERACT_CMD` to your `tesseract.exe` path. `config.py` automatically searches `TESSERACT_CMD`, `PATH`, `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`, and `Program Files`.
   - **Linux/macOS:** `sudo apt install tesseract-ocr` or `brew install tesseract`.

4. **Download NLTK data (if not already present in `data/nltk_data/`)**
   ```bash
   python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"
   ```

---

## Quick Start Commands

| Phase | Command | Purpose |
| :--- | :--- | :--- |
| Phase 1 | `python -m db.database` | Initialize SQLite schema and seed default categories |
| Phase 2 | `python -m vision.preprocess` | Generate synthetic receipts & save 5 before/after OpenCV samples |
| Phase 3 | `python -m vision.ocr --limit 20` | Benchmark raw vs. preprocessed Tesseract OCR across 20 images |
| Phase 4 | `python -m nlp.extract` | Evaluate field extraction accuracy on ground truth & OCR text |
| Phase 5 | `python main.py --input data/images --db data/invoices.db` | Run end-to-end `InvoicePipeline` batch ingestion into SQLite |
| Phase 6 | `python -m analysis.eda` | Clean expenses, export `data/expenses.csv`, and render EDA charts |
| Phase 7 | `python -m ml.train` / `python -m ml.predict` | Train TF-IDF + LogisticRegression classifier and run inference |
| Phase 8 | `python -m analysis.anomalies --persist` | Run SciPy z-score/IQR + Kruskal-Wallis test and flag SQLite anomalies |
| Phase 9 | `python -m algo.ranking` | Run Big-O benchmarks for Trie, HashMap, and Min-Heap |
| Phase 10 | `python -m chatbot.bot -q "How much did I spend on travel in October?"` | Query SQLite expenses in plain English |
| Phase 11 | `streamlit run app.py` | Launch the interactive Streamlit web dashboard |
| Tests | `python -m pytest -v` | Run the full per-module pytest suite |

---

## Measured System Metrics

> **Dataset Disclosure:** External SROIE/CORD datasets were unavailable in this environment, so all vision/OCR/NLP benchmarks below were measured on a generated 22-receipt synthetic dataset (`data/images/` + `data/labels/`) spanning clean, tilted, perspective-warped, scanned-tilted, and uneven-shadow conditions. The ML classifier was trained on a disjoint 300-sample synthetic expense corpus (60/category) and benchmarked on the 22 unseen receipt labels.

| Component | Metric | Measured Result |
| :--- | :--- | :--- |
| **Phase 3 — OCR (`n=20`)** | Mean Character Accuracy (Raw → Preprocessed) | `93.41% → 99.09%` (`+5.68%`) |
| **Phase 3 — OCR (`n=20`)** | Mean Word Accuracy (Raw → Preprocessed) | `69.75% → 91.69%` (`+21.94%`) |
| **Phase 3 — OCR (`n=20`)** | Mean Tesseract Word Confidence (Raw → Preprocessed) | `74.38 → 91.72` (`+17.33`) |
| **Phase 4 — NLP (`n=22` OCR)** | Vendor / Date / Total / Line-Item F1 (Preprocessed OCR) | `95.45%` / `100.00%` / `100.00%` / `100.00%` |
| **Phase 4 — NLP (`n=22` GT)** | Vendor / Date / Total / Line-Item F1 (Clean Text) | `100.00%` / `100.00%` / `100.00%` / `100.00%` |
| **Phase 5 — Pipeline (`n=22`)** | End-to-End Batch Ingestion (`data/images/`) | `22/22` processed, `22` inserted, `0` failed |
| **Phase 7 — ML Classifier** | 5-Fold Stratified CV Out-of-Fold Accuracy / Macro F1 (`n=300`) | `100.00%` / `1.0000` |
| **Phase 7 — ML Classifier** | Unseen Ground-Truth Benchmark (`n=22` labels & real OCR) | `22/22` (`100.00%`), Macro F1 `1.0000` |
| **Phase 8 — SciPy Anomalies** | Flagged Outliers (`n=22`) & Kruskal-Wallis Category Test | `2/22` flagged (`$486.08`, `$301.00`); `H=15.2972`, `p=0.0041` |
| **Phase 9 — Algorithms** | HashMap (`n=5,000`) vs. Pairwise / Trie (`n=10,000`) vs. Linear | `41.93x` faster (`12.34ms vs 517.58ms`) / `1.48x` faster |

---

## Visual Outputs & Screenshots

Generated preprocessing comparisons and EDA visualizations are saved directly in the repository:

- **OpenCV Before / After Samples (`data/samples/`):**
  - [Sample 1 Comparison](data/samples/sample_01_receipt_01_comparison.png)
  - [Sample 2 Comparison](data/samples/sample_02_receipt_02_comparison.png)
  - [Sample 3 Comparison](data/samples/sample_03_receipt_03_comparison.png)
  - [Sample 4 Comparison](data/samples/sample_04_receipt_06_comparison.png)
  - [Sample 5 Comparison](data/samples/sample_05_receipt_08_comparison.png)
- **EDA Charts (`data/charts/`):**
  - [Spend by Category](data/charts/spend_by_category.png)
  - [Spend by Month](data/charts/spend_by_month.png)
  - [Top Vendors by Spend](data/charts/spend_by_vendor.png)
- **Streamlit Dashboard (`streamlit run app.py`):**
  - **Tab 1 — Receipt Upload & Extract:** Side-by-side raw vs. OpenCV preprocessed view, OCR confidence, ML prediction, Trie vendor autocomplete, and editable SQLite persistence form.
  - **Tab 2 — EDA & Charts:** KPI strip, Matplotlib category/month/vendor charts, and filterable invoice table.
  - **Tab 3 — Anomalies & Duplicates:** Interactive z-score/IQR sliders, Kruskal-Wallis/ANOVA test summary, flagged reasons, and HashMap duplicate inspector.
  - **Tab 4 — Chatbot:** Plain-English SQLite expense assistant with quick-query buttons.
