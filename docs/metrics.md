# Measured System Metrics

> **Synthetic Data Disclosure:** Synthetic Receipt Dataset (SROIE/CORD unavailable locally) (`is_synthetic=True`). All numbers below were measured directly by running `python evaluate.py` at `2026-11-29T14:59:04.150435+00:00`.

## 1. Dataset Overview

| Property | Value |
| :--- | :--- |
| **Dataset** | Synthetic Receipt Dataset (SROIE/CORD unavailable locally) |
| **Receipt Images / Labels** | 22 images / 22 JSON labels |
| **ML Training Corpus** | 300 disjoint synthetic samples (5-fold Stratified CV) |
| **Unseen ML Benchmark** | 22 ground-truth receipts |

## 2. OCR Accuracy (With vs. Without OpenCV Preprocessing, `n=20`)

| Metric | Raw Image | Preprocessed (`deskewed`) | Delta |
| :--- | :---: | :---: | :---: |
| **Mean Character Accuracy** | 93.41% | 99.09% | +5.68% |
| **Mean Word Accuracy** | 69.75% | 91.69% | +21.94% |
| **Mean Word Confidence** | 74.38 | 91.72 | +17.34 |

## 3. NLTK + Regex Field Extraction Accuracy (`n=22`)

| Field | Clean Ground-Truth Text | Preprocessed OCR Output |
| :--- | :---: | :---: |
| **Vendor** | 100.00% | 95.45% |
| **Invoice Date** | 100.00% | 100.00% |
| **Invoice Total** | 100.00% | 100.00% |
| **Line Items (Normalized / F1)** | 100.00% / 100.00% | 100.00% / 100.00% |

## 4. ML Expense Classifier (`TfidfVectorizer + LogisticRegression`)

| Metric | Measured Value |
| :--- | :---: |
| **OOF Accuracy (`n=300`)** | 100.00% |
| **OOF Macro Precision / Recall / F1** | 1.0000 / 1.0000 / 1.0000 |
| **Unseen Receipt Benchmark (`n=22`)** | 100.00% |

| Class | Per-Class F1 |
| :--- | :---: |
| `food` | `1.0000` |
| `travel` | `1.0000` |
| `office` | `1.0000` |
| `utilities` | `1.0000` |
| `other` | `1.0000` |

![Confusion Matrix](confusion_matrix.png)

## 5. SciPy Anomaly Detection & Hypothesis Testing

- **Invoices Flagged:** `2 / 22`
- **Methods & Thresholds:** Z-score (`|z| > 2.5`), IQR (`1.5 * IQR`), Per-category Z-score
- **Category Hypothesis Test:** Kruskal-Wallis (`stat=15.2972`, `p=0.0041`, `significant=True`)

## 6. Duplicate Detection (`DuplicateDetector` on Injected Duplicates)

| Metric | Value |
| :--- | :---: |
| **Base Unique / Injected Duplicates / Control** | 22 / 5 / 1 |
| **TP / FP / FN** | 5 / 0 / 0 |
| **Precision / Recall** | 100.00% / 100.00% |

## 7. Data Structures Benchmark & Big-O Notes

| Structure | Workload | Measured Time vs. Naive | Speedup | Big-O Complexity |
| :--- | :--- | :---: | :---: | :--- |
| **Trie (`VendorTrie`)** | `n=10000`, `q=500` | 303.66 ms vs 416.53 ms | 1.37x | `O(P + S)` vs `O(N * P)` |
| **HashMap (`DuplicateDetector`)** | `n=5000` | 22.50 ms vs 893.19 ms | 39.69x | `O(N)` vs `O(N^2)` |
| **Min-Heap (`TopSpendersRanker`)** | `M=50000`, `K=10` | 76.14 ms vs 57.89 ms | 0.76x | `O(M log K)` vs `O(M log M)` |

## 8. End-to-End Pipeline Throughput

| Metric | Value |
| :--- | :---: |
| **Receipts Processed / Inserted / Failed** | 22 / 22 / 0 |
| **Total Wall-Clock Time** | 21.916 s |
| **Average Time per Receipt** | 0.996 s/receipt |
