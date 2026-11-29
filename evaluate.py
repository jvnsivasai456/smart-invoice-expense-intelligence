"""End-to-end evaluation script measuring real system metrics across all pipeline stages.

Executes OCR comparison, NLTK field extraction, ML classification (with confusion
matrix image), full InvoicePipeline throughput, SciPy anomaly detection, duplicate
detection precision/recall, and data-structure benchmarks, then writes ``metrics.json``
and ``docs/metrics.md``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "invoice_intelligence_mpl")

import matplotlib

if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from algo.duplicates import DuplicateDetector, benchmark_duplicates
from algo.ranking import benchmark_ranking
from algo.trie import benchmark_trie
from analysis.anomalies import run_anomaly_detection
from config import (
    ANOMALY_HYPOTHESIS_ALPHA,
    ANOMALY_IQR_MULTIPLIER,
    ANOMALY_ZSCORE_THRESHOLD,
    BASE_DIR,
    IMAGES_DIR,
    LABELS_DIR,
    ML_MODEL_PATH,
    get_logger,
)
from db.database import DatabaseManager
from main import InvoicePipeline
from ml.train import train_and_evaluate
from nlp.extract import evaluate_on_ground_truth_text, evaluate_on_ocr_images
from vision.ocr import compare_ocr_preprocessing

logger = get_logger(__name__)

DEFAULT_METRICS_JSON: Path = BASE_DIR / "metrics.json"
DEFAULT_METRICS_MD: Path = BASE_DIR / "docs" / "metrics.md"
DEFAULT_CONFUSION_PNG: Path = BASE_DIR / "docs" / "confusion_matrix.png"


def save_confusion_matrix_chart(
    matrix: list[list[int]] | np.ndarray,
    labels: tuple[str, ...] | list[str],
    output_path: Path | str = DEFAULT_CONFUSION_PNG,
    title: str = "Expense Classifier Confusion Matrix (5-Fold OOF)",
) -> Path:
    """Render and save a confusion matrix heatmap PNG using Matplotlib Agg.

    Args:
        matrix: Square integer confusion matrix.
        labels: Ordered class labels corresponding to matrix axes.
        output_path: Destination PNG path.
        title: Chart title.

    Returns:
        Resolved output ``Path``.
    """
    arr = np.asarray(matrix, dtype=int)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(6.8, 5.6), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return out


def measure_duplicate_detection_pr(
    base_records: list[dict[str, Any]],
    n_injected: int = 5,
) -> dict[str, Any]:
    """Measure precision and recall of DuplicateDetector on injected duplicates.

    Injects ``n_injected`` case/whitespace/float-perturbed duplicates of existing
    records alongside a unique control record and evaluates exact TP/FP/FN.

    Args:
        base_records: Unique baseline invoice dicts.
        n_injected: Number of duplicate records to inject.

    Returns:
        Dictionary with ``injected``, ``tp``, ``fp``, ``fn``, ``precision``, and ``recall``.
    """
    if not base_records:
        return {"injected": 0, "tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0}

    detector = DuplicateDetector()
    for idx, rec in enumerate(base_records):
        detector.add(
            str(rec["vendor_name"]),
            str(rec["invoice_date"]),
            float(rec["total"]),
            record=f"orig_{idx}",
        )

    injected_labels: list[tuple[str, bool]] = []
    actual_injected = min(n_injected, len(base_records))
    for i in range(actual_injected):
        src = base_records[i]
        # Perturb casing, spacing, and float representation
        perturbed_vendor = f"  {str(src['vendor_name']).lower()}  "
        perturbed_total = float(src["total"]) + 0.0001  # rounds to same integer cent
        is_dup = detector.add(
            perturbed_vendor,
            str(src["invoice_date"]),
            perturbed_total,
            record=f"dup_{i}",
        )
        injected_labels.append((f"dup_{i}", is_dup))

    # Also test a non-duplicate control record
    ctrl_is_dup = detector.add("UNIQUE CONTROL VENDOR", "2026-12-31", 999.99, record="ctrl_0")
    injected_labels.append(("ctrl_0", ctrl_is_dup))

    tp = sum(1 for tag, pred in injected_labels if tag.startswith("dup_") and pred)
    fp = sum(1 for tag, pred in injected_labels if tag.startswith("ctrl_") and pred)
    fn = sum(1 for tag, pred in injected_labels if tag.startswith("dup_") and not pred)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "base_unique_records": len(base_records),
        "injected_duplicates": actual_injected,
        "control_non_duplicates": 1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def run_full_evaluation(
    images_dir: Path = IMAGES_DIR,
    labels_dir: Path = LABELS_DIR,
    ocr_limit: int = 20,
    metrics_json_path: Path = DEFAULT_METRICS_JSON,
    metrics_md_path: Path = DEFAULT_METRICS_MD,
    confusion_png_path: Path = DEFAULT_CONFUSION_PNG,
) -> dict[str, Any]:
    """Run all end-to-end evaluations and write ``metrics.json`` and ``docs/metrics.md``.

    Args:
        images_dir: Directory of receipt images.
        labels_dir: Directory of ground-truth JSON labels.
        ocr_limit: Number of images for OCR preprocessing comparison.
        metrics_json_path: Destination JSON file path.
        metrics_md_path: Destination Markdown table file path.
        confusion_png_path: Destination confusion matrix PNG path.

    Returns:
        Complete dictionary of measured evaluation metrics.
    """
    image_count = len(list(Path(images_dir).glob("*.png")))
    label_count = len(list(Path(labels_dir).glob("*.json")))

    # 1. OCR Comparison (with vs. without preprocessing)
    logger.info("Evaluating OCR (n=%d)...", ocr_limit)
    ocr_report = compare_ocr_preprocessing(
        images_dir=images_dir,
        labels_dir=labels_dir,
        limit=ocr_limit,
        preprocess_stage="deskewed",
    )

    # 2. NLP Extraction (ground truth text & preprocessed OCR)
    logger.info("Evaluating NLP field extraction...")
    gt_extract = evaluate_on_ground_truth_text(labels_dir=labels_dir)
    ocr_extract = evaluate_on_ocr_images(
        images_dir=images_dir,
        labels_dir=labels_dir,
        preprocess_stage="deskewed",
    )

    # 3. ML Classifier (StratifiedKFold CV + GridSearchCV + unseen benchmark)
    logger.info("Evaluating ML classifier...")
    ml_report = train_and_evaluate(
        model_path=ML_MODEL_PATH,
        eval_labels_dir=labels_dir,
    )
    save_confusion_matrix_chart(
        matrix=ml_report.confusion_matrix,
        labels=ml_report.labels,
        output_path=confusion_png_path,
    )

    # 4. Pipeline Speed & SQLite Ingestion (isolated temporary DB)
    logger.info("Measuring end-to-end pipeline speed...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db_path = Path(tmp_dir) / "eval_invoices.db"
        t0 = time.perf_counter()
        pipeline = InvoicePipeline(db_path=tmp_db_path, model_path=ML_MODEL_PATH)
        batch_summary = pipeline.process_directory(images_dir)
        pipeline_elapsed = time.perf_counter() - t0

        # 5. SciPy Anomaly Detection on ingested invoices
        db = DatabaseManager(db_path=tmp_db_path)
        anomaly_report = run_anomaly_detection(
            db,
            zscore_threshold=ANOMALY_ZSCORE_THRESHOLD,
            iqr_multiplier=ANOMALY_IQR_MULTIPLIER,
            alpha=ANOMALY_HYPOTHESIS_ALPHA,
        )
        ingested_rows = db.get_invoices_with_details()

    avg_sec_per_receipt = (
        pipeline_elapsed / batch_summary.total_files if batch_summary.total_files > 0 else 0.0
    )

    # 6. Duplicate Detection Precision / Recall
    dup_eval = measure_duplicate_detection_pr(ingested_rows, n_injected=5)

    # 7. Data Structures Benchmarks
    logger.info("Running Phase 9 data structure benchmarks...")
    trie_bench = benchmark_trie(n_vendors=10_000, n_queries=500)
    dup_bench = benchmark_duplicates(n_invoices=5_000)
    heap_bench = benchmark_ranking(n_vendors=50_000, top_k=10)

    metrics: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "Synthetic Receipt Dataset (SROIE/CORD unavailable locally)",
            "is_synthetic": True,
            "receipt_images": image_count,
            "ground_truth_labels": label_count,
            "ml_training_samples": ml_report.train_size,
            "ml_cv_folds": ml_report.cv_folds,
            "ml_unseen_benchmark_samples": ml_report.benchmark_count,
        },
        "ocr": {
            "evaluated_images": ocr_report.count,
            "preprocess_stage": ocr_report.preprocess_stage,
            "raw_char_accuracy": round(ocr_report.mean_raw_char_accuracy / 100.0, 4),
            "prep_char_accuracy": round(ocr_report.mean_prep_char_accuracy / 100.0, 4),
            "char_accuracy_delta": round(
                (ocr_report.mean_prep_char_accuracy - ocr_report.mean_raw_char_accuracy) / 100.0,
                4,
            ),
            "raw_word_accuracy": round(ocr_report.mean_raw_word_accuracy / 100.0, 4),
            "prep_word_accuracy": round(ocr_report.mean_prep_word_accuracy / 100.0, 4),
            "word_accuracy_delta": round(
                (ocr_report.mean_prep_word_accuracy - ocr_report.mean_raw_word_accuracy) / 100.0,
                4,
            ),
            "raw_confidence": round(ocr_report.mean_raw_confidence, 2),
            "prep_confidence": round(ocr_report.mean_prep_confidence, 2),
        },
        "extraction": {
            "ground_truth_text": {
                "n": gt_extract.count,
                "vendor_accuracy": round(gt_extract.vendor_accuracy / 100.0, 4),
                "date_accuracy": round(gt_extract.date_accuracy / 100.0, 4),
                "total_accuracy": round(gt_extract.total_accuracy / 100.0, 4),
                "line_items_norm_accuracy": round(gt_extract.line_items_normalized_accuracy / 100.0, 4),
                "line_items_f1": round(gt_extract.mean_item_f1 / 100.0, 4),
            },
            "preprocessed_ocr": {
                "n": ocr_extract.count,
                "vendor_accuracy": round(ocr_extract.vendor_accuracy / 100.0, 4),
                "date_accuracy": round(ocr_extract.date_accuracy / 100.0, 4),
                "total_accuracy": round(ocr_extract.total_accuracy / 100.0, 4),
                "line_items_norm_accuracy": round(ocr_extract.line_items_normalized_accuracy / 100.0, 4),
                "line_items_f1": round(ocr_extract.mean_item_f1 / 100.0, 4),
            },
        },
        "classifier": {
            "pipeline": "TfidfVectorizer + LogisticRegression",
            "best_params": ml_report.best_params,
            "oof_accuracy": round(ml_report.cv_accuracy, 4),
            "oof_macro_precision": round(ml_report.macro_precision, 4),
            "oof_macro_recall": round(ml_report.macro_recall, 4),
            "oof_macro_f1": round(ml_report.macro_f1, 4),
            "per_class_f1": {
                cm.category: round(cm.f1, 4) for cm in ml_report.per_class
            },
            "unseen_benchmark_accuracy": (
                round(ml_report.benchmark_accuracy, 4)
                if ml_report.benchmark_accuracy is not None
                else None
            ),
            "confusion_matrix_path": confusion_png_path.relative_to(BASE_DIR).as_posix()
            if confusion_png_path.is_relative_to(BASE_DIR)
            else str(confusion_png_path),
        },
        "anomalies": {
            "total_invoices": anomaly_report.total_invoices,
            "flagged_count": anomaly_report.total_anomalies,
            "methods": ["z-score", "IQR", "per-category z-score"],
            "zscore_threshold": ANOMALY_ZSCORE_THRESHOLD,
            "iqr_multiplier": ANOMALY_IQR_MULTIPLIER,
            "hypothesis_test": (
                asdict(anomaly_report.category_test)
                if anomaly_report.category_test is not None
                else None
            ),
            "flagged_invoices": [
                {
                    "invoice_id": a.invoice_id,
                    "vendor_name": a.vendor_name,
                    "category_name": a.category_name,
                    "total": a.total,
                    "reasons": list(a.reasons),
                }
                for a in anomaly_report.anomalies
            ],
        },
        "duplicate_detection": dup_eval,
        "data_structures_benchmark": {
            "trie": {
                **trie_bench,
                "complexity": "Insert O(L), Autocomplete O(P + S) vs Linear O(N * P)",
            },
            "hashmap_duplicates": {
                **dup_bench,
                "complexity": "Lookup/Insert O(1) avg, Scan O(N) vs Pairwise O(N^2)",
            },
            "min_heap_top_n": {
                **heap_bench,
                "complexity": "Top-K O(M log K) vs Full Sort O(M log M)",
            },
        },
        "pipeline_speed": {
            "total_receipts": batch_summary.total_files,
            "succeeded": batch_summary.succeeded,
            "failed": batch_summary.failed,
            "total_seconds": round(pipeline_elapsed, 3),
            "avg_seconds_per_receipt": round(avg_sec_per_receipt, 3),
        },
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md_text = format_metrics_markdown(metrics)
    metrics_md_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_md_path.write_text(md_text, encoding="utf-8")

    logger.info("Wrote metrics to %s and %s", metrics_json_path, metrics_md_path)
    return metrics


def format_metrics_markdown(metrics: dict[str, Any]) -> str:
    """Render measured evaluation metrics dictionary as a Markdown report."""
    ds = metrics["dataset"]
    ocr = metrics["ocr"]
    ext_ocr = metrics["extraction"]["preprocessed_ocr"]
    ext_gt = metrics["extraction"]["ground_truth_text"]
    clf = metrics["classifier"]
    anom = metrics["anomalies"]
    dup = metrics["duplicate_detection"]
    dsa = metrics["data_structures_benchmark"]
    spd = metrics["pipeline_speed"]

    per_class_rows = "\n".join(
        f"| `{cls}` | `{score:.4f}` |" for cls, score in clf["per_class_f1"].items()
    )

    ht = anom["hypothesis_test"]
    ht_line = (
        f"{ht['test_name']} (`stat={ht['statistic']:.4f}`, `p={ht['p_value']:.4f}`, "
        f"`significant={ht['is_significant']}`)"
        if ht
        else "Skipped"
    )

    return f"""# Measured System Metrics

> **Synthetic Data Disclosure:** {ds['name']} (`is_synthetic={ds['is_synthetic']}`). All numbers below were measured directly by running `python evaluate.py` at `{metrics['generated_at_utc']}`.

## 1. Dataset Overview

| Property | Value |
| :--- | :--- |
| **Dataset** | {ds['name']} |
| **Receipt Images / Labels** | {ds['receipt_images']} images / {ds['ground_truth_labels']} JSON labels |
| **ML Training Corpus** | {ds['ml_training_samples']} disjoint synthetic samples ({ds['ml_cv_folds']}-fold Stratified CV) |
| **Unseen ML Benchmark** | {ds['ml_unseen_benchmark_samples']} ground-truth receipts |

## 2. OCR Accuracy (With vs. Without OpenCV Preprocessing, `n={ocr['evaluated_images']}`)

| Metric | Raw Image | Preprocessed (`{ocr['preprocess_stage']}`) | Delta |
| :--- | :---: | :---: | :---: |
| **Mean Character Accuracy** | {ocr['raw_char_accuracy'] * 100:.2f}% | {ocr['prep_char_accuracy'] * 100:.2f}% | +{ocr['char_accuracy_delta'] * 100:.2f}% |
| **Mean Word Accuracy** | {ocr['raw_word_accuracy'] * 100:.2f}% | {ocr['prep_word_accuracy'] * 100:.2f}% | +{ocr['word_accuracy_delta'] * 100:.2f}% |
| **Mean Word Confidence** | {ocr['raw_confidence']:.2f} | {ocr['prep_confidence']:.2f} | +{ocr['prep_confidence'] - ocr['raw_confidence']:.2f} |

## 3. NLTK + Regex Field Extraction Accuracy (`n={ext_ocr['n']}`)

| Field | Clean Ground-Truth Text | Preprocessed OCR Output |
| :--- | :---: | :---: |
| **Vendor** | {ext_gt['vendor_accuracy'] * 100:.2f}% | {ext_ocr['vendor_accuracy'] * 100:.2f}% |
| **Invoice Date** | {ext_gt['date_accuracy'] * 100:.2f}% | {ext_ocr['date_accuracy'] * 100:.2f}% |
| **Invoice Total** | {ext_gt['total_accuracy'] * 100:.2f}% | {ext_ocr['total_accuracy'] * 100:.2f}% |
| **Line Items (Normalized / F1)** | {ext_gt['line_items_norm_accuracy'] * 100:.2f}% / {ext_gt['line_items_f1'] * 100:.2f}% | {ext_ocr['line_items_norm_accuracy'] * 100:.2f}% / {ext_ocr['line_items_f1'] * 100:.2f}% |

## 4. ML Expense Classifier (`{clf['pipeline']}`)

| Metric | Measured Value |
| :--- | :---: |
| **OOF Accuracy (`n={ds['ml_training_samples']}`)** | {clf['oof_accuracy'] * 100:.2f}% |
| **OOF Macro Precision / Recall / F1** | {clf['oof_macro_precision']:.4f} / {clf['oof_macro_recall']:.4f} / {clf['oof_macro_f1']:.4f} |
| **Unseen Receipt Benchmark (`n={ds['ml_unseen_benchmark_samples']}`)** | {clf['unseen_benchmark_accuracy'] * 100:.2f}% |

| Class | Per-Class F1 |
| :--- | :---: |
{per_class_rows}

![Confusion Matrix](confusion_matrix.png)

## 5. SciPy Anomaly Detection & Hypothesis Testing

- **Invoices Flagged:** `{anom['flagged_count']} / {anom['total_invoices']}`
- **Methods & Thresholds:** Z-score (`|z| > {anom['zscore_threshold']}`), IQR (`{anom['iqr_multiplier']} * IQR`), Per-category Z-score
- **Category Hypothesis Test:** {ht_line}

## 6. Duplicate Detection (`DuplicateDetector` on Injected Duplicates)

| Metric | Value |
| :--- | :---: |
| **Base Unique / Injected Duplicates / Control** | {dup['base_unique_records']} / {dup['injected_duplicates']} / {dup['control_non_duplicates']} |
| **TP / FP / FN** | {dup['tp']} / {dup['fp']} / {dup['fn']} |
| **Precision / Recall** | {dup['precision'] * 100:.2f}% / {dup['recall'] * 100:.2f}% |

## 7. Data Structures Benchmark & Big-O Notes

| Structure | Workload | Measured Time vs. Naive | Speedup | Big-O Complexity |
| :--- | :--- | :---: | :---: | :--- |
| **Trie (`VendorTrie`)** | `n={int(dsa['trie']['n_vendors'])}`, `q={int(dsa['trie']['n_queries'])}` | {dsa['trie']['trie_query_ms']:.2f} ms vs {dsa['trie']['linear_query_ms']:.2f} ms | {dsa['trie']['speedup']:.2f}x | `O(P + S)` vs `O(N * P)` |
| **HashMap (`DuplicateDetector`)** | `n={int(dsa['hashmap_duplicates']['n_invoices'])}` | {dsa['hashmap_duplicates']['hashmap_ms']:.2f} ms vs {dsa['hashmap_duplicates']['pairwise_ms']:.2f} ms | {dsa['hashmap_duplicates']['speedup']:.2f}x | `O(N)` vs `O(N^2)` |
| **Min-Heap (`TopSpendersRanker`)** | `M={int(dsa['min_heap_top_n']['n_vendors'])}`, `K={int(dsa['min_heap_top_n']['top_k'])}` | {dsa['min_heap_top_n']['heap_ms']:.2f} ms vs {dsa['min_heap_top_n']['sort_ms']:.2f} ms | {dsa['min_heap_top_n']['speedup']:.2f}x | `O(M log K)` vs `O(M log M)` |

## 8. End-to-End Pipeline Throughput

| Metric | Value |
| :--- | :---: |
| **Receipts Processed / Inserted / Failed** | {spd['total_receipts']} / {spd['succeeded']} / {spd['failed']} |
| **Total Wall-Clock Time** | {spd['total_seconds']:.3f} s |
| **Average Time per Receipt** | {spd['avg_seconds_per_receipt']:.3f} s/receipt |
"""


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for full system evaluation."""
    parser = argparse.ArgumentParser(prog="evaluate", description="Measure real end-to-end system metrics.")
    parser.add_argument("--ocr-limit", type=int, default=20, help="Number of images for OCR benchmark.")
    args = parser.parse_args(argv)

    metrics = run_full_evaluation(ocr_limit=args.ocr_limit)
    sys.stdout.write(
        f"Evaluation complete: OCR word={metrics['ocr']['prep_word_accuracy']*100:.2f}%, "
        f"Extraction total={metrics['extraction']['preprocessed_ocr']['total_accuracy']*100:.2f}%, "
        f"Classifier OOF F1={metrics['classifier']['oof_macro_f1']:.4f}, "
        f"Speed={metrics['pipeline_speed']['avg_seconds_per_receipt']:.3f}s/receipt\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
