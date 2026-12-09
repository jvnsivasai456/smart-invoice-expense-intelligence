<img src="assets/logo.png" width="76" align="right" alt="Invoice & Expense Intelligence Logo">

# Smart Invoice & Expense Intelligence System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-116949?logo=streamlit&logoColor=white)](https://smart-invoice-expense-intelligence-jb749dlzendazkrxgdyoev.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: Pytest](https://img.shields.io/badge/tests-99%20passed-brightgreen.svg)](tests/)
[![Dashboard: Streamlit](https://img.shields.io/badge/dashboard-Streamlit-116949.svg)](https://smart-invoice-expense-intelligence-jb749dlzendazkrxgdyoev.streamlit.app/)

> **Live Web App:** https://smart-invoice-expense-intelligence-jb749dlzendazkrxgdyoev.streamlit.app/

An end-to-end Python document intelligence, machine learning, statistical anomaly detection, and analytics platform that transforms messy, unformatted receipt and invoice images into structured relational database records, identifies suspicious spending, and answers plain-English financial queries through an interactive Streamlit dashboard and an NLTK chatbot.

---

## 1. Problem Statement & System Overview

Manual expense management and accounts-payable processing is slow, labor-intensive, error-prone, and vulnerable to duplicate billing or fraud:
- **Receipts are unstandardized:** Invoices arrive as crumpled photos, mobile scans, skewed documents, or thermal receipts with uneven illumination, noise, and tilt.
- **Data silos:** Line items, sales tax, vendor names, and totals often live in paper folders or unstructured scans detached from corporate databases.
- **Fraud & Outlier Blindspots:** Expense auditing typically relies on manual spot-checks that miss duplicate submissions or subtle statistical spending anomalies.

**The Solution:**
This system implements an automated 6-tier pipeline:
1. **Computer Vision (OpenCV):** Cleans, denoises, deskews, and corrects perspective distortion.
2. **Optical Character Recognition (PyTesseract):** Extracts high-confidence text tokens from preprocessed images.
3. **Structured Field Extraction (NLTK + Regex):** Parses merchant name, normalized ISO date, subtotal, tax, grand total, and tabular line items with arithmetic validation.
4. **Expense Classification (Scikit-Learn ML):** Classifies expenses into business categories (`food`, `travel`, `office`, `utilities`, `other`) using a TF-IDF + Logistic Regression model.
5. **Statistical Anomaly Auditing (SciPy):** Detects expense outliers using dual-fence methods (Z-score and Tukey's IQR) and validates cross-category variance via Kruskal-Wallis hypothesis testing.
6. **Persistence & Analytics (SQLite + Streamlit + NLTK Chatbot):** Stores records in normalized relational tables, indexes vendors and invoices with specialized data structures (Trie, Hash Map, Min-Heap), and exposes insights via an interactive web dashboard and natural-language chatbot.

---

## 2. Architecture & Pipeline

```mermaid
flowchart TD
    subgraph Vision ["1. Computer Vision & OCR (OpenCV + PyTesseract)"]
        IMG["Receipt Image (PNG/JPG)"] --> PRE["OpenCV Preprocessing<br/>(Grayscale, Denoise, Adaptive Threshold, Deskew, Perspective Crop)"]
        PRE --> OCR["Tesseract OCR Engine<br/>(Word Tokens & Confidence Scoring)"]
    end

    subgraph Extraction ["2. NLP & Machine Learning"]
        OCR --> NLP["NLTK Field Extraction<br/>(RegEx, Lemmatization, POS Tagging, ISO Date Normalization)"]
        NLP --> ML["TF-IDF + Logistic Regression Classifier<br/>(food, travel, office, utilities, other)"]
    end

    subgraph DataStructures ["3. Algorithmic Indexing & Verification"]
        NLP --> DUP["Hash Map Duplicate Detector<br/>(O(1) Vendor + Date + Total Key)"]
        NLP --> TRIE["Trie Data Structure<br/>(O(L) Vendor Autocomplete & Search)"]
        NLP --> HEAP["Min-Heap Priority Queue<br/>(O(M log K) Top-Spender Ranking)"]
    end

    subgraph StorageAnalytics ["4. Storage, Auditing & Interfaces"]
        NLP --> DB[("SQLite Database<br/>(vendors, categories, invoices, items)")]
        ML --> DB
        DB --> ANOM["SciPy Statistical Auditing<br/>(Z-Score, Tukey IQR, Kruskal-Wallis ANOVA)"]
        DB --> DASH["Streamlit Web Application<br/>(Upload, Edit Table, Visualizations)"]
        DB --> BOT["NLTK Natural Language Chatbot<br/>(Intent Classification & SQL Querying)"]
    end
```

---

## 3. Key Features

- **OpenCV Computer Vision Pipeline:**
  - Grayscale conversion, Gaussian blurring, and bilateral denoising.
  - Otsu's and adaptive Gaussian thresholding for text binarization under uneven lighting.
  - Automated skew angle estimation via `cv2.minAreaRect` and affine rotation deskewing.
  - Largest 4-point contour detection and homography-based perspective transformation.
- **Tesseract OCR Integration:**
  - Character and word-level accuracy calculation against ground truth.
  - Token-level confidence filtering to identify low-clarity scans.
- **Rule-Engine & NLP Extraction:**
  - Heuristic vendor scoring balancing positional placement, POS noun-phrase tagging, and metadata filtering.
  - Multi-format date parsing supporting ISO, slash, and spelled-out dates (`October 25, 2026` $\rightarrow$ `2026-10-25`).
  - Total/subtotal disambiguation with tax rate sanity checks and currency symbol detection.
  - Tabular line-item extraction with quantity, unit price, and total cross-validation.
- **Machine Learning Classification:**
  - Scikit-learn `Pipeline([('tfidf', TfidfVectorizer()), ('clf', LogisticRegression())])`.
  - Hyperparameter tuning via 5-fold Stratified `GridSearchCV`.
  - Saved serialized model artifact bundle via `joblib`.
- **SciPy Statistical Anomaly Detection:**
  - Parametric Z-score outlier detection ($|z| > 2.5$) and non-parametric Tukey's IQR ($1.5 \times \text{IQR}$).
  - Multi-group Kruskal-Wallis non-parametric hypothesis test evaluating whether spending distributions differ significantly across categories.
- **Production Data Structures & Big-O Optimization:**
  - **Trie (`VendorTrie`):** $O(L)$ insertion and $O(P + S)$ prefix autocomplete for instantaneous merchant lookup.
  - **Hash Map (`DuplicateDetector`):** $O(1)$ duplicate invoice detection using canonical `(vendor, date, total)` hash keys.
  - **Min-Heap (`TopSpendersRanker`):** $O(M \log K)$ memory-efficient top-$K$ spender streaming.
- **Interfaces:**
  - **Streamlit Web Application:** Upload receipt images, view OCR crops, edit extracted fields in a live table, inspect interactive charts, review flagged anomalies, and query financial stats.
  - **Natural-Language Chatbot:** Tokenizes and lemmatizes user queries to detect intents (`spending_by_category`, `spending_by_month`, `top_vendors`, `suspicious_invoices`, `receipt_count`) and generates parameterized SQLite queries.

---

## 4. Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Computer Vision & OCR** | OpenCV (`opencv-python`), Tesseract OCR, PyTesseract |
| **Natural Language Processing** | NLTK (Punkt, WordNet, Averaged Perceptron Tagger, Stopwords), RegEx |
| **Machine Learning & Stats** | Scikit-Learn (TF-IDF, Logistic Regression, GridSearchCV, StratifiedKFold), SciPy (`scipy.stats`), NumPy |
| **Data & Storage** | SQLite3 (normalized relational schema), Pandas |
| **Data Visualization** | Matplotlib, Streamlit native charts |
| **Frontend UI** | Streamlit |
| **Testing & Automation** | Pytest, GNU Make |

---

## 5. Repository Structure

```text
invoice-intelligence/
├── algo/                     # Big-O optimized custom data structures
│   ├── duplicates.py         # Hash map O(1) duplicate detector
│   ├── ranking.py            # Min-heap O(M log K) top-N ranker
│   └── trie.py               # Prefix Trie for vendor autocomplete
├── analysis/                 # Analytics and statistical auditing
│   ├── anomalies.py          # SciPy Z-score, IQR, and Kruskal-Wallis test
│   └── eda.py                # Pandas EDA and Matplotlib chart generator
├── chatbot/                  # Conversational intelligence
│   └── bot.py                # NLTK rule-based intent/entity chatbot
├── data/
│   ├── charts/               # Rendered EDA spending charts
│   ├── images/               # Receipt image corpus (22 synthetic images)
│   ├── labels/               # Ground-truth JSON labels
│   ├── samples/              # Before/after OpenCV transformation samples
│   ├── expenses.csv          # Exported flat expenses
│   └── invoices.db           # SQLite database
├── db/                       # Database tier
│   ├── database.py           # DatabaseManager and CRUD dataclasses
│   └── schema.sql            # Normalized DDL schema (vendors, categories, invoices, items)
├── docs/                     # Documentation and evaluation reports
│   ├── confusion_matrix.png  # ML classifier 5-fold OOF confusion matrix
│   ├── interview_notes.md    # Architecture trade-offs & interview guide
│   └── metrics.md            # Formatted evaluation report
├── ml/                       # Machine learning classification
│   ├── models/               # Serialized joblib model bundles
│   ├── predict.py            # Inference wrapper with confidence thresholding
│   └── train.py              # GridSearch & StratifiedKFold training pipeline
├── nlp/                      # NLP cleaning and field extraction
│   ├── clean.py              # OCR text sanitization and tokenization
│   └── extract.py            # Regex & NLTK structured invoice field extractor
├── tests/                    # Pytest test suite (99 tests across all phases)
├── vision/                   # Vision and OCR preprocessing
│   ├── ocr.py                # PyTesseract integration and evaluation
│   ├── preprocess.py         # OpenCV image enhancement pipeline
│   └── synthetic_data.py     # Deterministic receipt image/label generator
├── app.py                    # Streamlit interactive multi-tab dashboard
├── config.py                 # Centralized system configurations and thresholds
├── evaluate.py               # End-to-end metrics benchmarking script
├── main.py                   # CLI batch/single image pipeline orchestrator
├── Makefile                  # One-command project automation
├── metrics.json              # Measured system metrics export
├── requirements.txt          # Pinned Python package dependencies
└── README.md
```

---

## 6. Setup & Installation

### Prerequisites
- **Python 3.10+**
- **Tesseract OCR Engine**
  - **Windows:** `winget install tesseract-ocr.tesseract` (or download installer). `config.py` automatically detects standard installation paths.
  - **Ubuntu / Debian:** `sudo apt-get install tesseract-ocr`
  - **macOS:** `brew install tesseract`

### One-Command Setup
Using the provided `Makefile`:
```bash
make setup
```

### Manual Step-by-Step Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/jvnsivasai456/smart-invoice-expense-intelligence.git
   cd smart-invoice-expense-intelligence
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download required NLTK corpora:**
   ```bash
   python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"
   ```

5. **Initialize the SQLite database and seed initial categories:**
   ```bash
   python -m db.database
   ```

6. **Train the expense classifier:**
   ```bash
   python -m ml.train
   ```

---

## 7. How to Run

### Run the End-to-End Pipeline
Process all images in `data/images/`, run OCR, extract fields, classify expenses, and store records in SQLite:
```bash
python main.py --input data/images --db data/invoices.db
# Or via Makefile:
make run
```

### Measure Real System Metrics
Execute the comprehensive evaluation suite measuring OCR delta, extraction accuracy, ML F1 scores, anomaly stats, duplicate detection PR, data structures speedups, and throughput:
```bash
python evaluate.py
```
This updates `metrics.json`, `docs/metrics.md`, and renders `docs/confusion_matrix.png`.

### Live Deployed Application
Open the hosted Streamlit Community Cloud dashboard directly in your browser (preloaded with 22 sample receipts, `INR (₹)` / `USD ($)` currency toggle, interactive Altair analytics, SciPy anomaly auditing, and natural-language chatbot):

- **Live App URL:** https://smart-invoice-expense-intelligence-jb749dlzendazkrxgdyoev.streamlit.app/

### Launch the Streamlit Web Application Locally
```bash
streamlit run app.py
# Or via Makefile:
make dashboard
```
Open `http://localhost:8501` in your browser.

### Run Tests
```bash
pytest -v
# Or via Makefile:
make test
```

### Natural-Language Chatbot CLI
```bash
python -m chatbot.bot -q "How much did I spend on travel in October?"
python -m chatbot.bot -q "Show suspicious invoices"
python -m chatbot.bot -q "Top 5 vendors"
```

---

## 8. Real Measured Metrics

> [!NOTE]
> **Dataset Disclosure:** Due to local unavailability of external SROIE/CORD benchmark datasets in this environment, all metrics below were measured directly on a deterministic 22-receipt synthetic dataset (`data/images/` and `data/labels/`) covering clean, perspective-warped, tilted, scanned-tilted, and shadow-degraded receipts. The ML classifier was trained on a 300-sample disjoint synthetic corpus ($5$-fold Stratified CV) and evaluated on the 22 unseen receipt labels. All values reflect actual code execution output from `python evaluate.py`.

### A. OCR Preprocessing Benchmark (`n=20` Images)
Evaluating Tesseract accuracy before vs. after OpenCV preprocessing (adaptive thresholding, denoising, deskewing):

| Metric | Raw Image | Preprocessed (`deskewed`) | Improvement (Delta) |
| :--- | :---: | :---: | :---: |
| **Character Accuracy** | 93.41% | **99.09%** | **+5.68%** |
| **Word Accuracy** | 69.75% | **91.69%** | **+21.94%** |
| **Mean Word Confidence** | 74.38 | **91.72** | **+17.34** |

### B. Structured Field Extraction Accuracy (`n=22` Receipts)
Field-level accuracy evaluated on clean ground-truth text versus real preprocessed OCR transcriptions:

| Field | Clean Ground-Truth Text | Preprocessed OCR Output |
| :--- | :---: | :---: |
| **Vendor / Merchant** | 100.00% | **95.45%** (21/22) |
| **Invoice Date** | 100.00% | **100.00%** (22/22) |
| **Invoice Total** | 100.00% | **100.00%** (22/22) |
| **Line Items (Normalized Accuracy / F1)** | 100.00% / 100.00% | **100.00% / 100.00%** |

### C. ML Expense Classifier Performance (`TfidfVectorizer + LogisticRegression`)
Trained on 300 samples across 5 categories (`food`, `travel`, `office`, `utilities`, `other`) with 5-fold Stratified Cross-Validation:

| Metric | Measured Value |
| :--- | :---: |
| **5-Fold Out-of-Fold (OOF) Accuracy** | **100.00%** (300/300) |
| **OOF Macro Precision / Recall / F1** | **1.0000 / 1.0000 / 1.0000** |
| **Per-Class F1 (All 5 Categories)** | **1.0000** |
| **Unseen Benchmark Accuracy (`n=22` Ground-Truth Labels)** | **100.00%** (22/22) |

<p align="center">
  <img src="docs/confusion_matrix.png" alt="Expense Classifier Confusion Matrix" width="500">
</p>

### D. Statistical Anomaly & Duplicate Detection
- **Outlier Flagging:** `2 / 22` invoices flagged as statistically suspicious:
  - `MARRIOTT HOTEL` ($486.08): Z-score `3.71` ($> 2.5$), Tukey's IQR upper fence ($> \$205.57$).
  - `DELTA AIR LINES` ($301.00$): Tukey's IQR upper fence ($> \$205.57$).
- **Kruskal-Wallis Category Hypothesis Test:** $H = 15.2972$, $p = 0.0041$ ($p < 0.05 \implies$ significant differences across categories).
- **Duplicate Detection (`DuplicateDetector`):** Tested with 5 synthetic duplicates injected into the 22-invoice database alongside 1 non-duplicate control:
  - **Precision:** `100.00%` (`5/5` TP, `0` FP)
  - **Recall:** `100.00%` (`0` FN)

### E. Algorithmic Data Structures Benchmark
Empirical benchmarks comparing custom data structures against naive baselines:

| Data Structure | Workload | Custom Time | Naive Baseline | Speedup | Theoretical Complexity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`VendorTrie` (Prefix Trie)** | $N=10,000$ vendors, $Q=500$ queries | `303.66 ms` | `416.53 ms` (Linear scan) | **1.37x** | $O(P + S)$ vs. $O(N \cdot P)$ |
| **`DuplicateDetector` (Hash Map)** | $N=5,000$ invoices | `22.50 ms` | `893.19 ms` (Pairwise $N^2$) | **39.69x** | $O(N)$ vs. $O(N^2)$ |
| **`TopSpendersRanker` (Min-Heap)** | $M=50,000$ vendors, Top-$10$ | `76.14 ms` | `57.89 ms` (Full Timsort) | **0.76x\*** | $O(M \log K)$ vs. $O(M \log M)$ |

*\*Note on Min-Heap speedup: Python's native `list.sort()` is implemented in highly optimized C (Timsort), which outperforms interpreted Python heap operations at $M=50,000$. However, in streaming settings where $M$ exceeds RAM, the bounded min-heap maintains a strict $O(K)$ memory footprint.*

### F. Pipeline Throughput
- **End-to-End Processing:** `22` receipts completely processed and inserted into SQLite in `21.916 s`.
- **Average Throughput:** **0.996 seconds per receipt** (including OpenCV disk I/O, deskewing, Tesseract OCR, regex/NLTK extraction, ML category prediction, and SQLite transactions).

---

## 9. Limitations & Failure Modes

1. **Synthetic Dataset Scope:** All benchmarks were measured on a synthetic receipt dataset. While generated with realistic rotation, perspective warping, and noise, synthetic text lacks the organic artifacts of real-world thermal paper (ink bleeding, severe folds, multi-column print drift).
2. **Tesseract OCR Sensitivity:** Low-resolution camera captures ($< 150$ DPI) or heavily wrinkled receipts can cause character substitution errors (e.g., confusing `$8.00` with `B.00` or `$0.00`).
3. **Receipt Format Heterogeneity:** The regex extraction engine expects standard receipt layouts where grand totals appear after line items. Rare non-standard invoices (e.g., totals printed in a header block) fall back to subtotal inference or require manual user verification.
4. **Language & Currency:** Currently optimized for English-language receipts and Western currency formats (`$`, `€`, `£`, `₹`, `¥`).

---

## 10. Future Work

- [ ] **Deep Learning OCR / VDU:** Integrate transformer-based Vision Document Understanding models (such as LayoutLMv3, Donut, or TrOCR) for end-to-end token-bounding-box joint extraction.
- [ ] **Multi-page PDF & Batch Processing:** Extend `InvoicePipeline` with a background Celery / Redis queue for distributed ingestion of multi-page PDF statements.
- [ ] **REST API Service:** Package the core pipeline with FastAPI and Docker for cloud container deployment and ERP integration webhooks.
- [ ] **Human-in-the-Loop Active Learning:** Streamlit UI corrections trigger an automated retraining loop for the TF-IDF expense classifier.

---

## 11. Visual Gallery & Demo Placeholders

### Preprocessing Before / After Comparison
The pipeline handles skewed, perspective-distorted, and noisy receipt scans:

| Receipt Type | Before (Raw Input) | After (OpenCV Deskewed & Binarized) |
| :--- | :---: | :---: |
| **Perspective Warped** | `data/samples/sample_01_receipt_01_raw.png` | `data/samples/sample_01_receipt_01_deskewed.png` |
| **Tilted Scan** | `data/samples/sample_02_receipt_02_raw.png` | `data/samples/sample_02_receipt_02_deskewed.png` |
| **Shadow / Noise** | `data/samples/sample_03_receipt_03_raw.png` | `data/samples/sample_03_receipt_03_deskewed.png` |

---

### Application Screenshots

> Below are placeholders detailing the views captured from the live application:

#### Screen 1: Receipt Upload & Field Verification Tab
- **Location:** `docs/screenshots/receipt_upload_extraction.png`
- **What to capture:** The Streamlit "Upload & Process" tab displaying an uploaded receipt image on the left, high-level metrics (Confidence, Total, Vendor, Category) on the right, and the editable data editor table showing extracted line items.
```markdown
![Receipt Upload & Verification](docs/screenshots/receipt_upload_extraction.png)
```

#### Screen 2: Expense Analytics & Spending Dashboard
- **Location:** `docs/screenshots/analytics_breakdown.png`
- **What to capture:** The "Expense Analytics" tab showing spend-by-category donut chart, monthly expenditure trend bar charts, and the top-5 vendor ranking breakdown.
```markdown
![Expense Analytics Dashboard](docs/screenshots/analytics_breakdown.png)
```

#### Screen 3: Statistical Anomaly Auditing
- **Location:** `docs/screenshots/anomaly_detection.png`
- **What to capture:** The "Anomaly Detection" tab listing flagged invoices ($486.08 and $301.00), showing the parametric Z-score and non-parametric Tukey IQR reason badges, and displaying the Kruskal-Wallis hypothesis test outcome ($p = 0.0041$).
```markdown
![Anomaly Detection Auditing](docs/screenshots/anomaly_detection.png)
```

#### Screen 4: Intelligent Query Chatbot
- **Location:** `docs/screenshots/chatbot_queries.png`
- **What to capture:** The "Financial Chatbot" tab showing conversational answers to queries: `"How much did I spend on travel in October?"`, `"Top 5 vendors"`, and `"Show suspicious invoices"`.
```markdown
![Financial Chatbot](docs/screenshots/chatbot_queries.png)
```

#### Screen 5: End-to-End Pipeline Demo GIF
- **Location:** `docs/screenshots/demo.gif`
- **What to capture:** A 15-second screen recording showing: uploading a receipt image $\rightarrow$ automated OpenCV deskewing $\rightarrow$ instantaneous table population $\rightarrow$ chatbot natural language query.
```markdown
![System Walkthrough Demo](docs/screenshots/demo.gif)
```

---

## 12. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
