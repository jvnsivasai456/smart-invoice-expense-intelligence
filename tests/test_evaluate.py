"""Unit tests for evaluate.py metric helpers."""

from __future__ import annotations

from pathlib import Path

from evaluate import (
    format_metrics_markdown,
    measure_duplicate_detection_pr,
    save_confusion_matrix_chart,
)


def test_measure_duplicate_detection_pr() -> None:
    """Verify precision/recall calculation on injected duplicates and control."""
    base = [
        {"vendor_name": "Starbucks Coffee", "invoice_date": "2026-10-02", "total": 15.39},
        {"vendor_name": "Uber Trip", "invoice_date": "2026-10-04", "total": 53.55},
        {"vendor_name": "Delta Air Lines", "invoice_date": "2026-10-17", "total": 301.00},
    ]
    res = measure_duplicate_detection_pr(base, n_injected=2)
    assert res["tp"] == 2
    assert res["fp"] == 0
    assert res["fn"] == 0
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0


def test_save_confusion_matrix_chart_and_markdown(tmp_path: Path) -> None:
    """Verify confusion matrix PNG saving and Markdown formatting."""
    out_png = save_confusion_matrix_chart(
        matrix=[[5, 0], [0, 4]],
        labels=["food", "travel"],
        output_path=tmp_path / "cm.png",
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000

    sample_metrics = {
        "generated_at_utc": "2026-11-29T00:00:00Z",
        "dataset": {
            "name": "Synthetic",
            "is_synthetic": True,
            "receipt_images": 22,
            "ground_truth_labels": 22,
            "ml_training_samples": 300,
            "ml_cv_folds": 5,
            "ml_unseen_benchmark_samples": 22,
        },
        "ocr": {
            "evaluated_images": 20,
            "preprocess_stage": "deskewed",
            "raw_char_accuracy": 0.93,
            "prep_char_accuracy": 0.99,
            "char_accuracy_delta": 0.06,
            "raw_word_accuracy": 0.70,
            "prep_word_accuracy": 0.91,
            "word_accuracy_delta": 0.21,
            "raw_confidence": 74.0,
            "prep_confidence": 91.0,
        },
        "extraction": {
            "ground_truth_text": {"n": 22, "vendor_accuracy": 1.0, "date_accuracy": 1.0, "total_accuracy": 1.0, "line_items_norm_accuracy": 1.0, "line_items_f1": 1.0},
            "preprocessed_ocr": {"n": 22, "vendor_accuracy": 0.9545, "date_accuracy": 1.0, "total_accuracy": 1.0, "line_items_norm_accuracy": 1.0, "line_items_f1": 1.0},
        },
        "classifier": {
            "pipeline": "TfidfVectorizer + LogisticRegression",
            "oof_accuracy": 1.0,
            "oof_macro_precision": 1.0,
            "oof_macro_recall": 1.0,
            "oof_macro_f1": 1.0,
            "per_class_f1": {"food": 1.0, "travel": 1.0},
            "unseen_benchmark_accuracy": 1.0,
        },
        "anomalies": {
            "total_invoices": 22,
            "flagged_count": 2,
            "zscore_threshold": 2.5,
            "iqr_multiplier": 1.5,
            "hypothesis_test": {"test_name": "Kruskal-Wallis", "statistic": 15.3, "p_value": 0.0041, "is_significant": True},
        },
        "duplicate_detection": {"base_unique_records": 22, "injected_duplicates": 5, "control_non_duplicates": 1, "tp": 5, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0},
        "data_structures_benchmark": {
            "trie": {"n_vendors": 10000, "n_queries": 500, "trie_query_ms": 130.0, "linear_query_ms": 195.0, "speedup": 1.5},
            "hashmap_duplicates": {"n_invoices": 5000, "hashmap_ms": 12.0, "pairwise_ms": 500.0, "speedup": 41.0},
            "min_heap_top_n": {"n_vendors": 50000, "top_k": 10, "heap_ms": 40.0, "sort_ms": 22.0, "speedup": 0.55},
        },
        "pipeline_speed": {"total_receipts": 22, "succeeded": 22, "failed": 0, "total_seconds": 18.0, "avg_seconds_per_receipt": 0.818},
    }
    md = format_metrics_markdown(sample_metrics)
    assert "Measured System Metrics" in md
    assert "confusion_matrix.png" in md
