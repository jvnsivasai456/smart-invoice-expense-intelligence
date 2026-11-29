"""Unit and integration tests for analysis.eda and CLI entrypoint."""

from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from analysis.eda import (
    CleaningResult,
    EDAError,
    EDAReport,
    aggregate_spend_by_category,
    aggregate_spend_by_month,
    aggregate_spend_by_vendor,
    clean_expenses,
    clean_expenses_with_report,
    compute_summary_stats,
    export_expenses_csv,
    format_eda_summary,
    generate_all_charts,
    load_expenses,
    load_expenses_from_csv,
    load_expenses_from_db,
    main as eda_main,
    plot_spend_by_category,
    plot_spend_by_month,
    plot_spend_by_vendor,
    run_eda,
)
from config import CHARTS_DIR, DB_PATH, EXPENSES_CSV_PATH
from db.database import DatabaseManager, Invoice, InvoiceItem


def _seed_sample_db(db: DatabaseManager) -> None:
    """Populate a DatabaseManager with deterministic sample invoices."""
    db.initialize(seed_categories=True)
    v_coffee = db.get_or_create_vendor("STARBUCKS COFFEE", category_hint="food")
    v_air = db.get_or_create_vendor("DELTA AIR LINES", category_hint="travel")
    v_office = db.get_or_create_vendor("STAPLES OFFICE", category_hint="office")

    c_food = db.get_category_by_name("food")
    c_travel = db.get_category_by_name("travel")
    c_office = db.get_category_by_name("office")
    assert v_coffee.id and v_air.id and v_office.id
    assert c_food and c_food.id and c_travel and c_travel.id and c_office and c_office.id

    db.create_invoice(
        Invoice(
            vendor_id=v_coffee.id,
            category_id=c_food.id,
            invoice_number="SB-101",
            invoice_date="2026-10-05",
            subtotal=12.0,
            tax=0.96,
            total=12.96,
            items=[InvoiceItem(description="Latte", quantity=2, unit_price=6.0)],
        )
    )
    db.create_invoice(
        Invoice(
            vendor_id=v_air.id,
            category_id=c_travel.id,
            invoice_number="DL-201",
            invoice_date="2026-10-18",
            subtotal=250.0,
            tax=20.0,
            total=270.0,
            items=[InvoiceItem(description="Flight", quantity=1, unit_price=250.0)],
        )
    )
    db.create_invoice(
        Invoice(
            vendor_id=v_office.id,
            category_id=c_office.id,
            invoice_number="ST-301",
            invoice_date="2026-11-02",
            subtotal=40.0,
            tax=3.2,
            total=43.2,
            items=[InvoiceItem(description="Paper", quantity=4, unit_price=10.0)],
        )
    )


def test_load_expenses_from_db_csv_and_auto(tmp_path: Path) -> None:
    """Verify loading from SQLite, CSV, auto-detection, and error handling."""
    db_file = tmp_path / "expenses_test.db"
    csv_file = tmp_path / "expenses_test.csv"

    # Missing DB and CSV raise FileNotFoundError without creating empty DB files.
    with pytest.raises(FileNotFoundError):
        load_expenses_from_db(db_path=db_file)
    assert not db_file.exists()

    with pytest.raises(FileNotFoundError):
        load_expenses_from_csv(csv_path=csv_file)

    with pytest.raises(FileNotFoundError):
        load_expenses("auto", db_path=db_file, csv_path=csv_file)

    with pytest.raises(ValueError):
        load_expenses("parquet")
    with pytest.raises(ValueError):
        load_expenses("")
    with pytest.raises(ValueError):
        load_expenses_from_db(db_manager="not_a_manager")  # type: ignore[arg-type]

    # Empty initialized DB returns empty canonical DataFrame
    with DatabaseManager(db_path=":memory:") as mem_db:
        mem_db.initialize(seed_categories=True)
        empty_df = load_expenses_from_db(db_manager=mem_db)
        assert empty_df.empty
        assert {"invoice_id", "invoice_date", "vendor_name", "category_name", "total"}.issubset(
            empty_df.columns
        )

    # Populated DB + CSV export + auto fallback
    mgr = DatabaseManager(db_path=db_file)
    _seed_sample_db(mgr)
    loaded_db = load_expenses("db", db_path=db_file)
    assert len(loaded_db) == 3

    cleaned = clean_expenses(loaded_db)
    export_expenses_csv(cleaned, csv_path=csv_file)
    loaded_csv = load_expenses("csv", csv_path=csv_file)
    assert len(loaded_csv) == 3

    # Auto falls back to CSV if DB does not exist
    auto_csv = load_expenses("auto", db_path=tmp_path / "missing.db", csv_path=csv_file)
    assert len(auto_csv) == 3

    # Completely empty (0-byte) CSV raises EDAError
    zero_csv = tmp_path / "zero.csv"
    zero_csv.write_text("", encoding="utf-8")
    with pytest.raises(EDAError):
        load_expenses_from_csv(zero_csv)


def test_clean_expenses_edge_cases_nans_dates_negatives_and_duplicates() -> None:
    """Verify cleaning handles NaNs, malformed dates, negative values, whitespace, and duplicates."""
    raw = pd.DataFrame(
        [
            # Valid row with messy whitespace, lowercase vendor, uppercase category, currency string
            {
                "vendor": "  starbucks   coffee  ",
                "category": "  FOOD ",
                "date": "2026-10-02",
                "subtotal": "$14.25",
                "tax": "$1.14",
                "total": "$15.39",
                "currency": " usd ",
                "item_count": "2",
                "is_anomaly": "false",
            },
            # Exact semantic duplicate of row 0 after normalization (no invoice_id) -> dropped
            {
                "vendor": "STARBUCKS COFFEE",
                "category": "food",
                "date": "Oct 2, 2026",
                "subtotal": 14.25,
                "tax": 1.14,
                "total": 15.39,
                "currency": "USD",
                "item_count": 2,
                "is_anomaly": False,
            },
            # Valid row with missing vendor/category/tax/subtotal -> defaults applied
            {
                "vendor": None,
                "category": "   ",
                "date": "11/05/2026",
                "subtotal": np.nan,
                "tax": np.nan,
                "total": "1,234.50",
                "currency": None,
                "item_count": np.nan,
                "is_anomaly": 1,
            },
            # Invalid: malformed calendar date
            {
                "vendor": "ACME",
                "category": "office",
                "date": "2026-02-30",
                "subtotal": 10.0,
                "tax": 1.0,
                "total": 11.0,
                "currency": "USD",
                "item_count": 1,
                "is_anomaly": False,
            },
            # Invalid: negative total via accounting parentheses + bad date
            {
                "vendor": "BAD CORP",
                "category": "other",
                "date": "not-a-date",
                "subtotal": 10.0,
                "tax": 0.0,
                "total": "(25.00)",
                "currency": "USD",
                "item_count": 1,
                "is_anomaly": False,
            },
            # Invalid: negative total
            {
                "vendor": "REFUND SHOP",
                "category": "food",
                "date": "2026-10-10",
                "subtotal": 10.0,
                "tax": 0.0,
                "total": -10.0,
                "currency": "USD",
                "item_count": 1,
                "is_anomaly": False,
            },
            # Invalid: boolean total & negative tax
            {
                "vendor": "BOOL SHOP",
                "category": "food",
                "date": "2026-10-11",
                "subtotal": 10.0,
                "tax": -1.0,
                "total": True,
                "currency": "USD",
                "item_count": 1,
                "is_anomaly": False,
            },
            # Invalid: infinite total & negative subtotal
            {
                "vendor": "INF SHOP",
                "category": "utilities",
                "date": "2026-10-12",
                "subtotal": -5.0,
                "tax": 0.0,
                "total": np.inf,
                "currency": "USD",
                "item_count": 1,
                "is_anomaly": False,
            },
        ]
    )

    result = clean_expenses_with_report(raw)
    assert isinstance(result, CleaningResult)
    assert result.report.total_rows == 8
    assert result.report.valid_rows == 2
    assert result.report.dropped_rows == 6
    assert result.report.duplicates_removed == 1

    clean_df = result.cleaned_df
    assert clean_df["vendor_name"].tolist() == ["STARBUCKS COFFEE", "UNKNOWN"]
    assert clean_df["category_name"].tolist() == ["food", "other"]
    assert clean_df["month"].tolist() == ["2026-10", "2026-11"]
    assert clean_df["total"].tolist() == [15.39, 1234.50]
    assert clean_df["tax"].tolist() == [1.14, 0.0]
    assert clean_df["currency"].tolist() == ["USD", "USD"]
    assert clean_df["is_anomaly"].tolist() == [False, True]
    assert pd.api.types.is_datetime64_any_dtype(clean_df["invoice_date"])

    reasons = " | ".join(result.rejected_df["invalid_reason"].tolist())
    assert "duplicate_row" in reasons
    assert "invalid_or_missing_date" in reasons
    assert "negative_total" in reasons
    assert "invalid_or_missing_total" in reasons
    assert "negative_tax" in reasons
    assert "negative_subtotal" in reasons

    # drop_invalid=False preserves all valid + rejected rows with validation columns
    flagged_df = clean_expenses(raw, drop_invalid=False)
    assert len(flagged_df) == 8
    assert int(flagged_df["is_valid"].sum()) == 2
    assert flagged_df.loc[~flagged_df["is_valid"], "validation_error"].notna().all()


def test_clean_expenses_invoice_id_dedup_and_zero_total_controls() -> None:
    """Verify distinct invoice_ids are preserved while duplicate invoice_ids are removed."""
    df = pd.DataFrame(
        [
            {
                "invoice_id": 1,
                "invoice_date": "2026-10-01",
                "vendor_name": "Starbucks",
                "category_name": "food",
                "total": 5.0,
            },
            {
                "invoice_id": 2,
                "invoice_date": "2026-10-01",
                "vendor_name": "Starbucks",
                "category_name": "food",
                "total": 5.0,
            },
            {
                "invoice_id": 2,
                "invoice_date": "2026-10-01",
                "vendor_name": "Starbucks",
                "category_name": "food",
                "total": 5.0,
            },
            {
                "invoice_id": 3,
                "invoice_date": "2026-10-02",
                "vendor_name": "Free Sample",
                "category_name": "other",
                "total": 0.0,
            },
        ]
    )

    cleaned_allow_zero = clean_expenses(df, allow_zero_total=True)
    assert cleaned_allow_zero["invoice_id"].tolist() == [1, 2, 3]

    cleaned_no_zero = clean_expenses(df, allow_zero_total=False)
    assert cleaned_no_zero["invoice_id"].tolist() == [1, 2]

    # Empty DataFrame and missing required columns
    empty_clean = clean_expenses(pd.DataFrame())
    assert empty_clean.empty
    assert "month" in empty_clean.columns

    with pytest.raises(EDAError):
        clean_expenses(pd.DataFrame([{"vendor": "X"}]))
    with pytest.raises(ValueError):
        clean_expenses("not_a_df")  # type: ignore[arg-type]


def test_aggregations_and_summary_stats() -> None:
    """Verify category, monthly, vendor aggregations, summary metrics, and empty cases."""
    df = clean_expenses(
        pd.DataFrame(
            [
                {
                    "invoice_id": 1,
                    "invoice_date": "2026-11-05",
                    "vendor_name": "Delta Air Lines",
                    "category_name": "Travel",
                    "tax": 20.0,
                    "total": 300.0,
                },
                {
                    "invoice_id": 2,
                    "invoice_date": "2026-10-01",
                    "vendor_name": "Starbucks Coffee",
                    "category_name": "Food",
                    "tax": 1.0,
                    "total": 15.0,
                },
                {
                    "invoice_id": 3,
                    "invoice_date": "2026-10-12",
                    "vendor_name": "Starbucks Coffee",
                    "category_name": "Food",
                    "tax": 1.5,
                    "total": 25.0,
                },
                {
                    "invoice_id": 4,
                    "invoice_date": "2026-10-20",
                    "vendor_name": "Staples",
                    "category_name": "Office",
                    "tax": 4.0,
                    "total": 60.0,
                },
            ]
        )
    )

    by_cat = aggregate_spend_by_category(df)
    assert by_cat["category_name"].tolist() == ["travel", "office", "food"]
    assert by_cat["total_spent"].tolist() == [300.0, 60.0, 40.0]
    assert by_cat["invoice_count"].tolist() == [1, 1, 2]
    assert by_cat["share_pct"].sum() == pytest.approx(100.0)

    by_month = aggregate_spend_by_month(df)
    assert by_month["month"].tolist() == ["2026-10", "2026-11"]
    assert by_month["total_spent"].tolist() == [100.0, 300.0]
    assert by_month["invoice_count"].tolist() == [3, 1]

    # Monthly aggregation also derives month directly from invoice_date if absent
    no_month_df = df.drop(columns=["month"])
    assert aggregate_spend_by_month(no_month_df).equals(by_month)

    top2 = aggregate_spend_by_vendor(df, top_n=2)
    assert top2["vendor_name"].tolist() == ["DELTA AIR LINES", "STAPLES"]
    assert top2["total_spent"].tolist() == [300.0, 60.0]

    stats = compute_summary_stats(df)
    assert stats["invoice_count"] == 4
    assert stats["total_spend"] == pytest.approx(400.0)
    assert stats["total_tax"] == pytest.approx(26.5)
    assert stats["mean_spend"] == pytest.approx(100.0)
    assert stats["median_spend"] == pytest.approx(42.5)
    assert stats["min_spend"] == pytest.approx(15.0)
    assert stats["max_spend"] == pytest.approx(300.0)
    assert stats["unique_vendors"] == 3
    assert stats["unique_categories"] == 3
    assert stats["min_date"] == "2026-10-01"
    assert stats["max_date"] == "2026-11-05"
    assert stats["top_category"] == "travel"
    assert stats["top_vendor"] == "DELTA AIR LINES"

    # Empty DataFrame aggregations
    empty = clean_expenses(pd.DataFrame())
    assert aggregate_spend_by_category(empty).empty
    assert aggregate_spend_by_month(empty).empty
    assert aggregate_spend_by_vendor(empty).empty
    empty_stats = compute_summary_stats(empty)
    assert empty_stats["invoice_count"] == 0
    assert empty_stats["total_spend"] == 0.0

    with pytest.raises(ValueError):
        aggregate_spend_by_vendor(df, top_n=0)
    with pytest.raises(ValueError):
        aggregate_spend_by_vendor(df, top_n=True)  # type: ignore[arg-type]


def test_chart_generation_reusable_figures_and_empty_handling(tmp_path: Path) -> None:
    """Verify Matplotlib chart builders return Figures and save valid PNG artifacts."""
    df = clean_expenses(
        pd.DataFrame(
            [
                {
                    "invoice_id": 1,
                    "invoice_date": "2026-10-02",
                    "vendor_name": "STARBUCKS COFFEE",
                    "category_name": "food",
                    "total": 15.39,
                },
                {
                    "invoice_id": 2,
                    "invoice_date": "2026-11-10",
                    "vendor_name": "MARRIOTT HOTEL",
                    "category_name": "travel",
                    "total": 486.08,
                },
            ]
        )
    )

    charts_out = tmp_path / "charts"
    paths = generate_all_charts(df, charts_dir=charts_out, top_n=5)
    assert set(paths.keys()) == {"category", "month", "vendor"}
    for chart_path in paths.values():
        assert chart_path.is_file()
        raw_bytes = chart_path.read_bytes()
        assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(raw_bytes) > 5000

    # Individual reusable Figure objects
    fig_cat = plot_spend_by_category(df)
    fig_month = plot_spend_by_month(df)
    fig_vendor = plot_spend_by_vendor(df, top_n=1)
    for fig in (fig_cat, fig_month, fig_vendor):
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        assert fig.axes[0].get_title()

    # Empty DataFrame renders valid placeholder Figures + PNGs without errors
    empty = clean_expenses(pd.DataFrame())
    empty_png = tmp_path / "empty_cat.png"
    fig_empty = plot_spend_by_category(empty, output_path=empty_png)
    assert isinstance(fig_empty, Figure)
    assert empty_png.is_file()
    assert isinstance(plot_spend_by_month(empty), Figure)
    assert isinstance(plot_spend_by_vendor(empty), Figure)


def test_run_eda_and_cli_entrypoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify end-to-end run_eda and CLI execution with DB, CSV, and failure cases."""
    db_file = tmp_path / "cli_eda.db"
    csv_file = tmp_path / "cli_expenses.csv"
    charts_dir = tmp_path / "cli_charts"

    mgr = DatabaseManager(db_path=db_file)
    _seed_sample_db(mgr)

    report = run_eda(
        source="db",
        db_path=db_file,
        csv_path=csv_file,
        charts_dir=charts_dir,
        top_n=5,
    )
    assert isinstance(report, EDAReport)
    assert report.source == "db"
    assert report.summary["invoice_count"] == 3
    assert report.summary["total_spend"] == pytest.approx(326.16)
    assert report.csv_path == csv_file
    assert csv_file.is_file()
    assert all(p.is_file() for p in report.chart_paths.values())

    summary_text = format_eda_summary(report)
    assert "Exploratory Data Analysis (EDA) Summary" in summary_text
    assert "$326.16" in summary_text

    # Running from CSV does not overwrite CSV by default
    csv_report = run_eda(
        source="csv",
        csv_path=csv_file,
        charts_dir=tmp_path / "csv_charts",
    )
    assert csv_report.csv_path is None
    assert csv_report.summary["invoice_count"] == 3

    # CLI success exit code and stdout summary
    cli_charts = tmp_path / "cli_run_charts"
    cli_csv = tmp_path / "cli_run.csv"
    exit_code = eda_main(
        [
            "--source",
            "db",
            "--db",
            str(db_file),
            "--csv",
            str(cli_csv),
            "--charts-dir",
            str(cli_charts),
            "--top-n",
            "5",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Exploratory Data Analysis (EDA) Summary" in captured.out
    assert cli_csv.is_file()
    assert (cli_charts / "spend_by_category.png").is_file()

    # CLI error exit codes
    assert eda_main(["--source", "db", "--db", str(tmp_path / "missing.db")]) == 1
    assert eda_main(["--source", "csv", "--csv", str(tmp_path / "missing.csv")]) == 1
    assert eda_main(["--source", "db", "--db", ""]) == 1
    assert eda_main(["--source", "db", "--db", str(db_file), "--top-n", "0"]) == 1


def test_real_project_db_eda_integration(tmp_path: Path) -> None:
    """Verify EDA works cleanly on the project's populated SQLite DB and artifacts."""
    if not DB_PATH.is_file():
        pytest.skip("Project SQLite database data/invoices.db not present.")

    out_csv = tmp_path / "expenses.csv"
    out_charts = tmp_path / "charts"
    report = run_eda(
        source="db",
        db_path=DB_PATH,
        csv_path=out_csv,
        charts_dir=out_charts,
    )
    assert report.summary["invoice_count"] == 22
    assert report.summary["total_spend"] == pytest.approx(2092.66)
    assert out_csv.is_file()
    for key in ("category", "month", "vendor"):
        assert report.chart_paths[key].is_file()

    # Verify committed repository artifacts are present and non-empty without mutating them.
    assert EXPENSES_CSV_PATH.is_file()
    for filename in ("spend_by_category.png", "spend_by_month.png", "spend_by_vendor.png"):
        committed_chart = CHARTS_DIR / filename
        assert committed_chart.is_file()
        assert committed_chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_numeric_comma_parsing_mixed_case_columns_and_tz_dates() -> None:
    """Verify comma-decimal/malformed numbers, Title-Case columns, tz dates, and all-bad concat."""
    raw = pd.DataFrame(
        [
            {
                "Date": "2026-10-02T14:30:00Z",
                "Vendor": "Euro Bistro",
                "Category": "Food",
                "Amount": "€45,20",
                "Tax": "3,20",
            },
            {
                "Date": "2026-10-03",
                "Vendor": "Euro Hotel",
                "Category": "Travel",
                "Amount": "€1.234,56",
                "Tax": "0",
            },
            {
                "Date": "2026-10-04",
                "Vendor": "Bad Comma Shop",
                "Category": "Other",
                "Amount": "1,2,3",
                "Tax": "0",
            },
            {
                "Date": "2026-10-05",
                "Vendor": "Underscore Shop",
                "Category": "Other",
                "Amount": "1_000",
                "Tax": "0",
            },
        ]
    )

    result = clean_expenses_with_report(raw)
    assert result.report.total_rows == 4
    assert result.report.valid_rows == 2
    assert result.report.dropped_rows == 2
    assert result.cleaned_df["total"].tolist() == [45.20, 1234.56]
    assert result.cleaned_df["tax"].tolist() == [3.20, 0.0]
    assert result.cleaned_df["month"].tolist() == ["2026-10", "2026-10"]
    assert pd.api.types.is_datetime64_any_dtype(result.cleaned_df["invoice_date"])

    # Tz-aware datetime Series also normalizes cleanly
    tz_df = pd.DataFrame(
        {
            "invoice_date": pd.to_datetime(["2026-10-02T18:00:00Z", "2026-10-05T04:00:00Z"]),
            "total": [10.0, 20.0],
        }
    )
    tz_clean = clean_expenses(tz_df)
    assert tz_clean["invoice_date"].dt.tz is None
    assert tz_clean["month"].tolist() == ["2026-10", "2026-10"]

    # All-invalid DataFrame with drop_invalid=False
    all_bad = pd.DataFrame(
        [
            {"invoice_date": "not-a-date", "total": -10.0},
            {"invoice_date": "2026-10-01", "total": "1,2,3"},
        ]
    )
    flagged = clean_expenses(all_bad, drop_invalid=False)
    assert len(flagged) == 2
    assert (~flagged["is_valid"]).all()

    # Blank month strings are excluded from monthly aggregation
    with_blank_month = pd.DataFrame(
        [
            {"month": "", "total": 10.0},
            {"month": "   ", "total": 20.0},
            {"month": "2026-10", "total": 30.0},
        ]
    )
    agg_month = aggregate_spend_by_month(with_blank_month)
    assert agg_month["month"].tolist() == ["2026-10"]
    assert agg_month["total_spent"].tolist() == [30.0]


def test_preaggregated_chart_sorting_and_input_validation() -> None:
    """Verify pre-aggregated DataFrames are sorted properly before plotting and invalid types raise."""
    pre_vendor = pd.DataFrame(
        [
            {"vendor_name": "SMALL VENDOR", "total_spent": 1.25, "invoice_count": 1},
            {
                "vendor_name": "VERY LONG ENTERPRISE SUPPLIER NAME INCORPORATED WORLDWIDE",
                "total_spent": 8.50,
                "invoice_count": 2,
            },
            {"vendor_name": "MID VENDOR", "total_spent": 4.75, "invoice_count": 1},
        ]
    )
    fig_v = plot_spend_by_vendor(pre_vendor, top_n=2)
    y_labels = [t.get_text() for t in fig_v.axes[0].get_yticklabels()]
    assert len(y_labels) == 2
    assert y_labels[0] == "MID VENDOR"
    assert y_labels[1].endswith("...")

    pre_month = pd.DataFrame(
        [
            {"month": "2026-12", "total_spent": 3.50, "invoice_count": 1},
            {"month": "2026-10", "total_spent": 1.50, "invoice_count": 1},
            {"month": "2026-11", "total_spent": 2.50, "invoice_count": 1},
        ]
    )
    fig_m = plot_spend_by_month(pre_month)
    x_labels = [t.get_text() for t in fig_m.axes[0].get_xticklabels()]
    assert x_labels == ["2026-10", "2026-11", "2026-12"]

    pre_cat = pd.DataFrame(
        [
            {"category_name": "food", "total_spent": 2.00},
            {"category_name": "travel", "total_spent": 7.50},
        ]
    )
    fig_c = plot_spend_by_category(pre_cat)
    cat_labels = [t.get_text() for t in fig_c.axes[0].get_xticklabels()]
    assert cat_labels == ["Travel", "Food"]

    for fn in (plot_spend_by_category, plot_spend_by_month, plot_spend_by_vendor):
        with pytest.raises(ValueError):
            fn(None)  # type: ignore[arg-type]
