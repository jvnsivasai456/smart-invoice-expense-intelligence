"""Unit and integration tests for analysis.anomalies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.anomalies import (
    AnomalousInvoice,
    AnomalyError,
    AnomalyReport,
    CategoryTestResult,
    detect_iqr_outliers,
    detect_modified_zscore_outliers,
    detect_zscore_outliers,
    detect_zscore_outliers_per_category,
    format_anomaly_report,
    main,
    persist_anomalies,
    run_anomaly_detection,
    run_category_hypothesis_test,
)
from db.database import DatabaseManager, Invoice


@pytest.fixture()
def populated_db(tmp_path: Path) -> DatabaseManager:
    """Create a DB with varied invoices for anomaly testing."""
    db = DatabaseManager(db_path=tmp_path / "anomaly_test.db")
    db.initialize(seed_categories=True)
    v = db.get_or_create_vendor("TestCorp")
    c_food = db.get_category_by_name("food")
    c_travel = db.get_category_by_name("travel")
    c_office = db.get_category_by_name("office")
    assert v.id and c_food and c_food.id and c_travel and c_travel.id and c_office and c_office.id
    # food: 8 normal invoices + 1 extreme outlier (2500.0)
    for t in [10.0, 12.0, 15.0, 11.0, 13.0, 14.0, 12.5, 11.5, 2500.0]:
        db.create_invoice(Invoice(
            vendor_id=v.id, category_id=c_food.id,
            invoice_date="2026-10-01", total=t,
        ))
    # travel: 200, 210, 190, 205, 195
    for t in [200.0, 210.0, 190.0, 205.0, 195.0]:
        db.create_invoice(Invoice(
            vendor_id=v.id, category_id=c_travel.id,
            invoice_date="2026-10-15", total=t,
        ))
    # office: 50, 55, 48, 52
    for t in [50.0, 55.0, 48.0, 52.0]:
        db.create_invoice(Invoice(
            vendor_id=v.id, category_id=c_office.id,
            invoice_date="2026-11-01", total=t,
        ))
    return db


def test_zscore_outliers_basic_and_edge_cases() -> None:
    """Verify z-score detection on normal data and edge cases."""
    data = [10.0, 12.0, 11.0, 13.0, 10.5, 11.5, 12.5, 100.0]
    outliers = detect_zscore_outliers(data, threshold=2.0)
    assert 7 in outliers  # 100 is outlier

    # Constant array: no outliers (std=0)
    assert detect_zscore_outliers([5.0, 5.0, 5.0, 5.0]) == []

    # Single element
    assert detect_zscore_outliers([42.0]) == []

    # Two elements (max z is 1.0)
    assert detect_zscore_outliers([1.0, 1000.0], threshold=2.0) == []

    # Invalid inputs
    with pytest.raises(AnomalyError):
        detect_zscore_outliers(None)
    with pytest.raises(AnomalyError):
        detect_zscore_outliers([])
    with pytest.raises(AnomalyError):
        detect_zscore_outliers([float("nan"), float("inf")])
    with pytest.raises(ValueError):
        detect_zscore_outliers([1, 2, 3], threshold=-1.0)
    with pytest.raises(ValueError):
        detect_zscore_outliers([1, 2, 3], threshold=True)


def test_iqr_outliers_basic_and_edge_cases() -> None:
    """Verify IQR detection flags extreme values correctly."""
    data = [10.0, 12.0, 11.0, 13.0, 14.0, 100.0]
    outliers = detect_iqr_outliers(data, multiplier=1.5)
    assert 5 in outliers  # 100 is outlier

    # Constant array: IQR=0 -> no outliers
    assert detect_iqr_outliers([7.0, 7.0, 7.0, 7.0]) == []

    # Single element
    assert detect_iqr_outliers([42.0]) == []

    with pytest.raises(ValueError):
        detect_iqr_outliers([1, 2, 3], multiplier=0.0)


def test_modified_zscore_outliers_small_sample() -> None:
    """Verify MAD-based modified z-score catches small-N outliers and handles zero MAD."""
    # Even at N=5 where standard z-score is bounded by (N-1)/sqrt(N)=1.79, MAD catches 100.0
    data = [10.0, 11.0, 12.0, 13.0, 100.0]
    assert detect_modified_zscore_outliers(data) == [4]
    assert detect_modified_zscore_outliers([5.0, 5.0, 5.0, 10.0]) == []
    assert detect_modified_zscore_outliers([1.0, 2.0]) == []


def test_per_category_zscore() -> None:
    """Verify per-category z-score with min_samples filtering."""
    cat_totals = {
        "food": [10.0, 12.0, 11.0, 10.5, 11.5, 12.5, 13.0, 100.0],
        "tiny": [5.0],  # below min_samples
        "": [1.0, 2.0, 3.0, 4.0],  # blank category
    }
    result = detect_zscore_outliers_per_category(cat_totals, threshold=2.0, min_samples=3)
    assert "food" in result
    assert 7 in result["food"]  # 100 is outlier in food
    assert "tiny" not in result
    assert "" not in result

    with pytest.raises(ValueError):
        detect_zscore_outliers_per_category("not_a_dict")  # type: ignore[arg-type]


def test_kruskal_wallis_significant_and_nonsignificant() -> None:
    """Verify Kruskal-Wallis detects significant and non-significant differences."""
    # Significantly different distributions
    cat_totals_sig = {
        "food": [10.0, 12.0, 15.0, 11.0, 13.0],
        "travel": [200.0, 210.0, 190.0, 205.0, 195.0],
        "office": [50.0, 55.0, 48.0, 52.0, 51.0],
    }
    result = run_category_hypothesis_test(cat_totals_sig, test="kruskal", alpha=0.05)
    assert result.test_name == "Kruskal-Wallis"
    assert result.is_significant is True
    assert result.p_value < 0.05
    assert result.n_groups == 3
    assert "food" in result.group_stats

    # Non-significant (similar distributions)
    cat_totals_ns = {
        "a": [10.0, 11.0, 12.0],
        "b": [10.5, 11.5, 12.5],
        "c": [10.2, 11.2, 12.2],
    }
    result_ns = run_category_hypothesis_test(cat_totals_ns, test="kruskal")
    assert result_ns.p_value > 0.05


def test_anova_and_edge_cases() -> None:
    """Verify ANOVA and edge-case handling."""
    cat_totals = {
        "food": [10.0, 12.0, 15.0, 11.0, 13.0],
        "travel": [200.0, 210.0, 190.0, 205.0, 195.0],
    }
    result = run_category_hypothesis_test(cat_totals, test="anova")
    assert result.test_name == "One-way ANOVA"
    assert result.is_significant is True

    # Identical values across all groups
    cat_totals_const = {
        "a": [5.0, 5.0, 5.0],
        "b": [5.0, 5.0, 5.0],
    }
    result_const = run_category_hypothesis_test(cat_totals_const)
    assert result_const.statistic == 0.0
    assert result_const.p_value == 1.0
    assert result_const.is_significant is False

    # Fewer than 2 valid groups
    with pytest.raises(AnomalyError):
        run_category_hypothesis_test({"only_one": [1.0, 2.0, 3.0]})

    # Invalid test name
    with pytest.raises(ValueError):
        run_category_hypothesis_test(cat_totals, test="invalid")

    # Invalid alpha
    with pytest.raises(ValueError):
        run_category_hypothesis_test(cat_totals, alpha=1.5)
    with pytest.raises(ValueError):
        run_category_hypothesis_test(cat_totals, alpha=True)


def test_run_anomaly_detection_on_db(populated_db: DatabaseManager) -> None:
    """Verify full anomaly detection pipeline on populated database."""
    report = run_anomaly_detection(populated_db)
    assert isinstance(report, AnomalyReport)
    assert report.total_invoices == 18
    assert report.total_anomalies > 0
    # Invoice with total=2500 (food outlier) should be flagged
    flagged_totals = [a.total for a in report.anomalies]
    assert 2500.0 in flagged_totals
    # Hypothesis test should exist and be significant (food vs travel vs office)
    assert report.category_test is not None
    assert report.category_test.is_significant is True
    assert report.category_test.n_groups >= 2

    # Verify reason text
    for a in report.anomalies:
        assert len(a.reasons) > 0
        assert a.reason_text  # non-empty


def test_persist_anomalies_and_clear_stale(populated_db: DatabaseManager) -> None:
    """Verify anomaly flags are written to and cleared from SQLite."""
    report = run_anomaly_detection(populated_db)
    flagged, cleared = persist_anomalies(populated_db, report)
    assert flagged == report.total_anomalies

    # Verify DB state
    details = populated_db.get_invoices_with_details(only_anomalies=True)
    assert len(details) == report.total_anomalies

    # Run again with no anomalies -> stale flags should be cleared
    empty_report = AnomalyReport(total_invoices=18)
    _, cleared2 = persist_anomalies(populated_db, empty_report, clear_stale=True)
    assert cleared2 == report.total_anomalies
    assert len(populated_db.get_invoices_with_details(only_anomalies=True)) == 0

    with pytest.raises(ValueError):
        persist_anomalies(populated_db, "not_a_report")  # type: ignore[arg-type]


def test_format_anomaly_report() -> None:
    """Verify report formatting produces readable output."""
    anomalies = [
        AnomalousInvoice(
            invoice_id=1, vendor_name="ACME", category_name="food",
            invoice_date="2026-10-01", total=100.0,
            reasons=("Z-score 3.50 exceeds ±2.5",),
        ),
    ]
    ct = CategoryTestResult(
        test_name="Kruskal-Wallis", statistic=12.5, p_value=0.002,
        alpha=0.05, is_significant=True, n_groups=3,
        group_stats={"food": {"count": 5, "mean": 29.6, "median": 12.0, "std": 38.0, "min": 10.0, "max": 100.0}},
    )
    report = AnomalyReport(anomalies=anomalies, category_test=ct, total_invoices=14)
    text = format_anomaly_report(report)
    assert "1/14 flagged" in text
    assert "ACME" in text
    assert "$100.00" in text
    assert "Kruskal-Wallis" in text
    assert "SIGNIFICANT" in text

    # Empty report
    empty = AnomalyReport(total_invoices=10)
    text_empty = format_anomaly_report(empty)
    assert "0/10 flagged" in text_empty
    assert "No anomalous invoices" in text_empty


def test_cli_entrypoint(populated_db: DatabaseManager, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI runs and --persist updates DB."""
    db_path = str(populated_db.db_path)
    rc = main(["--db", db_path])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Anomaly Detection Report" in captured.out

    rc2 = main(["--db", db_path, "--persist", "--test", "anova"])
    assert rc2 == 0
    captured2 = capsys.readouterr()
    assert "Persisted" in captured2.out

    # Missing DB
    assert main(["--db", "nonexistent.db"]) == 1

    # Empty DB path
    assert main(["--db", ""]) == 1


def test_real_project_db_anomalies() -> None:
    """Verify anomaly detection on the actual project database if it exists."""
    db_path = Path(__file__).resolve().parent.parent / "data" / "invoices.db"
    if not db_path.is_file():
        pytest.skip("data/invoices.db not found")
    db = DatabaseManager(db_path=db_path)
    report = run_anomaly_detection(db)
    assert report.total_invoices >= 1
    # Just verify it runs without crashing
    text = format_anomaly_report(report)
    assert "Anomaly Detection Report" in text
