"""Unit and benchmark tests for algo.duplicates."""

from __future__ import annotations

import pytest

from algo.duplicates import DuplicateDetector, benchmark_duplicates, main, make_invoice_key


def test_duplicate_key_normalization_and_float_precision() -> None:
    """Verify hash keys normalize case/whitespace and store integer cents."""
    k1 = make_invoice_key("  Starbucks   Coffee ", "2026-10-02", 15.39)
    k2 = make_invoice_key("starbucks coffee", "2026-10-02", 0.1 + 0.2 + 15.09)
    assert k1 == k2
    assert k1.total_cents == 1539

    with pytest.raises(ValueError):
        make_invoice_key("", "2026-10-02", 10.0)
    with pytest.raises(ValueError):
        make_invoice_key("Vendor", "  ", 10.0)
    with pytest.raises(ValueError):
        make_invoice_key("Vendor", "2026-10-02", -5.0)
    with pytest.raises(ValueError):
        make_invoice_key("Vendor", "2026-10-02", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_invoice_key("Vendor", "2026-10-02", float("nan"))


def test_duplicate_detector_add_lookup_and_batch_scan() -> None:
    """Verify O(1) duplicate detection on single inserts and batch records."""
    detector = DuplicateDetector()
    assert detector.add("Uber", "2026-10-10", 24.50, record=1) is False
    assert detector.is_duplicate("UBER", "2026-10-10", 24.50) is True
    assert detector.add("uber", "2026-10-10", 24.50, record=2) is True
    assert detector.add("Uber", "2026-10-11", 24.50, record=3) is False

    assert detector.unique_count == 2
    assert detector.total_count == 3

    dups = detector.get_duplicates()
    assert len(dups) == 1
    assert dups[0].count == 2
    assert dups[0].records == (1, 2)

    batch_dups = DuplicateDetector.find_duplicates_in_records([
        {"vendor_name": "Staples", "invoice_date": "2026-10-05", "total": 45.00, "id": 10},
        {"vendor_name": "STAPLES", "invoice_date": "2026-10-05", "total": 45.00, "id": 11},
        {"vendor_name": "Delta", "invoice_date": "2026-10-05", "total": 300.00, "id": 12},
    ])
    assert len(batch_dups) == 1
    assert batch_dups[0].count == 2

    detector.clear()
    assert detector.unique_count == 0
    assert detector.total_count == 0


def test_duplicate_benchmark_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify hash-map vs pairwise benchmark and CLI output."""
    stats = benchmark_duplicates(n_invoices=400)
    assert stats["hashmap_ms"] >= 0.0
    assert stats["duplicate_groups"] > 0
    assert main(["--invoices", "300"]) == 0
    out = capsys.readouterr().out
    assert "DuplicateDetector Benchmark" in out
    assert "O(N)" in out
