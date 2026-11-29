"""Unit and benchmark tests for algo.ranking."""

from __future__ import annotations

import pytest

from algo.ranking import TopSpendersRanker, benchmark_ranking, main, top_n_vendors


def test_top_n_vendors_aggregation_tiebreak_and_validation() -> None:
    """Verify min-heap top-N selection, case-folding aggregation, and alphabetical tie-breaks."""
    records = [
        {"vendor_name": "Uber", "total": 25.00},
        {"vendor_name": "uber", "total": 35.00},  # Uber = 60.00 (2)
        {"vendor_name": "Marriott", "total": 480.00},
        {"vendor_name": "Delta", "total": 300.00},
        {"vendor_name": "Zebra Supplies", "total": 50.00},
        {"vendor_name": "Alpha Cafe", "total": 50.00},
    ]
    top3 = top_n_vendors(records, n=3)
    assert [v.vendor_name for v in top3] == ["Marriott", "Delta", "Uber"]
    assert top3[2].total_spent == pytest.approx(60.00)
    assert top3[2].invoice_count == 2

    # Tie-break on total=50.00, count=1 -> Alpha Cafe comes before Zebra Supplies
    top5 = top_n_vendors(records, n=5)
    assert [v.vendor_name for v in top5] == [
        "Marriott",
        "Delta",
        "Uber",
        "Alpha Cafe",
        "Zebra Supplies",
    ]

    with pytest.raises(ValueError):
        top_n_vendors(records, n=0)
    with pytest.raises(ValueError):
        top_n_vendors(records, n=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        top_n_vendors([{"vendor_name": "", "total": 10.0}], n=1)
    with pytest.raises(ValueError):
        top_n_vendors([{"vendor_name": "Acme", "total": -1.0}], n=1)


def test_top_spenders_ranker_incremental() -> None:
    """Verify incremental TopSpendersRanker updates and validation."""
    ranker = TopSpendersRanker()
    ranker.record_spend("Comcast", 109.13)
    ranker.record_spend("Starbucks", 15.39)
    ranker.record_spend("Comcast", 109.13)
    assert ranker.vendor_count == 2

    top1 = ranker.top_n(1)
    assert len(top1) == 1
    assert top1[0].vendor_name == "Comcast"
    assert top1[0].total_spent == pytest.approx(218.26)
    assert top1[0].invoice_count == 2

    with pytest.raises(ValueError):
        ranker.record_spend("   ", 10.0)
    with pytest.raises(ValueError):
        ranker.record_spend("Acme", float("inf"))
    with pytest.raises(ValueError):
        ranker.top_n(-2)


def test_ranking_benchmark_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify full Phase 9 DSA benchmark CLI."""
    stats = benchmark_ranking(n_vendors=2000, top_k=5)
    assert stats["heap_ms"] >= 0.0
    assert stats["sort_ms"] >= 0.0
    assert main(["--vendors", "2000", "--top-k", "5"]) == 0
    out = capsys.readouterr().out
    assert "Phase 9 Data Structures & Algorithms Benchmark" in out
    assert "O(M log K)" in out
