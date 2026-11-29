"""Exploratory Data Analysis (EDA) for Smart Invoice & Expense Intelligence System.

Loads expense records from SQLite and/or CSV into Pandas, normalizes and cleans
fields (dates, numeric totals/tax/subtotal, vendor and category names, invalid or
negative rows, and duplicates), exports cleaned records to CSV, computes summary
aggregations, and renders reusable Matplotlib charts using the Agg backend.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "invoice_intelligence_mpl")

import matplotlib

if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from config import (
    CHARTS_DIR,
    DB_PATH,
    DEFAULT_CURRENCY,
    EDA_CHART_DPI,
    EDA_DEFAULT_CATEGORY,
    EDA_DEFAULT_VENDOR,
    EDA_FIGURE_SIZE,
    EDA_TOP_VENDORS_N,
    EXPENSES_CSV_PATH,
    LOG_LEVEL,
    get_logger,
)
from db.database import DatabaseError, DatabaseManager

logger = get_logger(__name__)

_CANONICAL_COLUMNS: tuple[str, ...] = (
    "invoice_id",
    "invoice_number",
    "invoice_date",
    "month",
    "vendor_id",
    "vendor_name",
    "category_id",
    "category_name",
    "subtotal",
    "tax",
    "total",
    "currency",
    "image_path",
    "ocr_confidence",
    "is_anomaly",
    "anomaly_reason",
    "notes",
    "item_count",
    "created_at",
    "updated_at",
)

_COLUMN_ALIASES: dict[str, str] = {
    "id": "invoice_id",
    "vendor": "vendor_name",
    "category": "category_name",
    "date": "invoice_date",
    "amount": "total",
}

_CURRENCY_TOKEN_RE = re.compile(r"[$€£₹¥]|\b(?:USD|EUR|GBP|INR|JPY|CAD|AUD)\b", re.IGNORECASE)
_MULTISPACE_RE = re.compile(r"\s+")
_US_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_EU_DECIMAL_THOUSANDS_RE = re.compile(r"^(?:\d{1,3}(?:\.\d{3})+|\d+),\d{1,2}$")

_CATEGORY_PALETTE: dict[str, str] = {
    "food": "#2E86AB",
    "travel": "#F18F01",
    "office": "#3B7A57",
    "utilities": "#7B4B94",
    "other": "#6C757D",
}
_DEFAULT_BAR_COLORS: tuple[str, ...] = (
    "#2E86AB",
    "#F18F01",
    "#3B7A57",
    "#7B4B94",
    "#C73E1D",
    "#6C757D",
)


class EDAError(Exception):
    """Raised when expense loading, cleaning, aggregation, or charting fails."""


@dataclass(slots=True)
class CleaningReport:
    """Audit metrics produced while cleaning an expense DataFrame."""

    total_rows: int
    valid_rows: int
    dropped_rows: int
    duplicates_removed: int
    rejection_counts: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class CleaningResult:
    """Container holding cleaned rows, rejected/flagged rows, and summary counts."""

    cleaned_df: pd.DataFrame
    rejected_df: pd.DataFrame
    report: CleaningReport


@dataclass(slots=True)
class EDAReport:
    """Full result bundle returned by :func:`run_eda`."""

    source: str
    summary: dict[str, Any]
    cleaning_report: CleaningReport
    by_category: pd.DataFrame
    by_month: pd.DataFrame
    by_vendor: pd.DataFrame
    csv_path: Path | None = None
    chart_paths: dict[str, Path] = field(default_factory=dict)


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is an integer >= 1 (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return value


def _validate_path_arg(value: Path | str, name: str) -> Path:
    """Validate that ``value`` is a non-empty Path or string."""
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} must be a non-empty path string.")
        return Path(value)
    if isinstance(value, Path):
        if not str(value).strip():
            raise ValueError(f"{name} must be a non-empty Path.")
        return value
    raise ValueError(f"{name} must be Path or str, got {type(value).__name__}.")


def _normalize_text_cell(
    value: Any,
    *,
    case: str = "preserve",
    default: str | None = None,
) -> str | None:
    """Normalize whitespace and casing for a scalar text value."""
    if value is None or isinstance(value, bool):
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass

    text = _MULTISPACE_RE.sub(" ", str(value)).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a"}:
        return default

    if case == "lower":
        return text.lower()
    if case == "upper":
        return text.upper()
    if case == "title":
        return text.title()
    return text


def _coerce_numeric_value(value: Any) -> float:
    """Coerce a scalar expense amount/metric to finite float, or NaN if invalid."""
    if value is None or isinstance(value, bool):
        return float("nan")
    try:
        if pd.isna(value):
            return float("nan")
    except (TypeError, ValueError):
        pass

    if isinstance(value, (int, float, np.number)):
        num = float(value)
        return num if math.isfinite(num) else float("nan")

    if isinstance(value, str):
        cleaned = _CURRENCY_TOKEN_RE.sub("", value).strip()
        if not cleaned or "_" in cleaned:
            return float("nan")
        # Handle accounting parentheses such as "(45.20)" -> "-45.20"
        negative = False
        if cleaned.startswith("(") and cleaned.endswith(")") and len(cleaned) > 2:
            negative = True
            cleaned = cleaned[1:-1].strip()
        cleaned = cleaned.replace(" ", "")
        if not cleaned:
            return float("nan")

        sign = ""
        if cleaned[0] in ("+", "-"):
            if negative:
                return float("nan")
            sign = "-" if cleaned[0] == "-" else ""
            cleaned = cleaned[1:]
        elif negative:
            sign = "-"

        if not cleaned:
            return float("nan")

        if "," in cleaned:
            if _US_THOUSANDS_RE.match(cleaned):
                cleaned = cleaned.replace(",", "")
            elif _EU_DECIMAL_THOUSANDS_RE.match(cleaned):
                cleaned = cleaned.replace(".", "").replace(",", ".")
            else:
                return float("nan")

        try:
            num = float(f"{sign}{cleaned}")
            return num if math.isfinite(num) else float("nan")
        except ValueError:
            return float("nan")

    return float("nan")


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    """Coerce a pandas Series to float64 while rejecting booleans and non-finite values."""
    values = [_coerce_numeric_value(v) for v in series.tolist()]
    return pd.Series(values, index=series.index, dtype="float64")


def _coerce_bool_value(value: Any) -> bool:
    """Coerce scalar values into boolean anomaly flags safely."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float, np.number)):
        return bool(int(value))
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "t"}


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse an invoice_date series into naive midnight timestamps (NaT on failure)."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert(None).dt.normalize()
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce").dt.normalize()

    normalized_inputs = [
        _normalize_text_cell(val, case="preserve", default=None) for val in series.tolist()
    ]
    parsed = pd.to_datetime(normalized_inputs, errors="coerce", format="mixed", utc=True)
    return pd.Series(parsed, index=series.index).dt.tz_convert(None).dt.normalize()


def _empty_canonical_frame() -> pd.DataFrame:
    """Return an empty DataFrame with the canonical expense schema."""
    return pd.DataFrame(columns=list(_CANONICAL_COLUMNS))


def load_expenses_from_db(
    db_path: Path | str = DB_PATH,
    *,
    db_manager: DatabaseManager | None = None,
    vendor_name: str | None = None,
    category_name: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Load joined invoice records from SQLite into a Pandas DataFrame.

    Args:
        db_path: Path to the SQLite database file (or ``':memory:'``).
        db_manager: Optional preconfigured ``DatabaseManager`` instance.
        vendor_name: Optional vendor filter passed to ``get_invoices_with_details``.
        category_name: Optional category filter passed to ``get_invoices_with_details``.
        start_date: Optional inclusive YYYY-MM-DD lower bound.
        end_date: Optional inclusive YYYY-MM-DD upper bound.

    Returns:
        DataFrame of joined invoice rows (empty canonical DataFrame if no rows exist).

    Raises:
        FileNotFoundError: If ``db_manager`` is not provided and ``db_path`` does not exist.
        ValueError: If arguments or filters fail validation.
        EDAError: If querying SQLite fails.
    """
    manager = db_manager
    if manager is None:
        resolved_db = _validate_path_arg(db_path, "db_path")
        if str(resolved_db) != ":memory:" and not resolved_db.is_file():
            raise FileNotFoundError(f"SQLite database file not found: {resolved_db}")
        manager = DatabaseManager(db_path=resolved_db)
    elif not isinstance(manager, DatabaseManager):
        raise ValueError(
            f"db_manager must be a DatabaseManager, got {type(manager).__name__}."
        )

    try:
        rows = manager.get_invoices_with_details(
            vendor_name=vendor_name,
            category_name=category_name,
            start_date=start_date,
            end_date=end_date,
        )
    except DatabaseError as exc:
        raise EDAError(f"Failed loading expenses from SQLite: {exc}") from exc

    if not rows:
        logger.info("Loaded 0 expense rows from SQLite database.")
        return _empty_canonical_frame()

    df = pd.DataFrame(rows)
    logger.info("Loaded %d expense rows from SQLite database.", len(df))
    return df


def load_expenses_from_csv(csv_path: Path | str = EXPENSES_CSV_PATH) -> pd.DataFrame:
    """Load expense records from a CSV file into a Pandas DataFrame.

    Args:
        csv_path: Path to the input CSV file.

    Returns:
        DataFrame loaded from CSV.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        ValueError: If ``csv_path`` is invalid.
        EDAError: If CSV parsing fails or the file is completely empty (0 bytes).
    """
    resolved_csv = _validate_path_arg(csv_path, "csv_path")
    if not resolved_csv.is_file():
        raise FileNotFoundError(f"Expenses CSV file not found: {resolved_csv}")

    try:
        df = pd.read_csv(resolved_csv, encoding="utf-8")
    except pd.errors.EmptyDataError as exc:
        raise EDAError(f"Expenses CSV file is empty or has no header: {resolved_csv}") from exc
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise EDAError(f"Failed reading expenses CSV '{resolved_csv}': {exc}") from exc

    logger.info("Loaded %d expense rows from CSV '%s'.", len(df), resolved_csv)
    return df


def load_expenses(
    source: str = "auto",
    *,
    db_path: Path | str = DB_PATH,
    csv_path: Path | str = EXPENSES_CSV_PATH,
    db_manager: DatabaseManager | None = None,
) -> pd.DataFrame:
    """Load expense data from SQLite, CSV, or automatically detect available source.

    Args:
        source: One of ``'auto'``, ``'db'``, or ``'csv'``.
        db_path: SQLite database path when loading from DB.
        csv_path: CSV file path when loading from CSV.
        db_manager: Optional preconfigured ``DatabaseManager`` instance.

    Returns:
        Raw expense DataFrame ready for cleaning.

    Raises:
        ValueError: If ``source`` is unsupported.
        FileNotFoundError: If the selected source file(s) do not exist.
        EDAError: If loading fails.
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be one of 'auto', 'db', or 'csv'.")
    mode = source.strip().lower()
    if mode not in {"auto", "db", "csv"}:
        raise ValueError(f"Unsupported source '{source}'; expected 'auto', 'db', or 'csv'.")

    if mode == "db":
        return load_expenses_from_db(db_path=db_path, db_manager=db_manager)
    if mode == "csv":
        return load_expenses_from_csv(csv_path=csv_path)

    if db_manager is not None:
        return load_expenses_from_db(db_path=db_path, db_manager=db_manager)

    resolved_db = _validate_path_arg(db_path, "db_path")
    if resolved_db.is_file():
        return load_expenses_from_db(db_path=resolved_db)

    resolved_csv = _validate_path_arg(csv_path, "csv_path")
    if resolved_csv.is_file():
        return load_expenses_from_csv(csv_path=resolved_csv)

    raise FileNotFoundError(
        f"Neither SQLite DB ('{resolved_db}') nor CSV ('{resolved_csv}') was found."
    )


def clean_expenses_with_report(
    df: pd.DataFrame,
    *,
    drop_duplicates: bool = True,
    allow_zero_total: bool = True,
) -> CleaningResult:
    """Clean, normalize, validate, and deduplicate an expense DataFrame with audit report.

    Cleaning steps performed:
    1. Standardizes column aliases (e.g., ``vendor`` -> ``vendor_name``, ``date`` -> ``invoice_date``).
    2. Normalizes whitespace and casing on ``vendor_name`` (uppercase), ``category_name``
       (lowercase, default ``'other'``), ``currency`` (uppercase, default ``'USD'``), and
       optional text columns.
    3. Coerces ``total``, ``tax``, ``subtotal``, ``ocr_confidence``, and ``item_count`` to
       numeric values (stripping currency symbols/commas and rejecting booleans/Inf).
    4. Parses ``invoice_date`` into ``datetime64[ns]`` and derives ``month`` (``YYYY-MM``).
    5. Flags invalid/negative rows (missing/malformed date, missing/negative total,
       negative tax, negative subtotal) and removes duplicates.

    Args:
        df: Raw expense DataFrame.
        drop_duplicates: Whether to remove duplicate invoice IDs and exact duplicate rows.
        allow_zero_total: Whether ``total == 0.0`` is accepted (False rejects zero totals).

    Returns:
        ``CleaningResult`` containing ``cleaned_df``, ``rejected_df``, and ``report``.

    Raises:
        ValueError: If arguments have invalid types.
        EDAError: If required columns (``invoice_date``, ``total``) are absent on non-empty input.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")
    if not isinstance(drop_duplicates, bool):
        raise ValueError(
            f"drop_duplicates must be a bool, got {type(drop_duplicates).__name__}."
        )
    if not isinstance(allow_zero_total, bool):
        raise ValueError(
            f"allow_zero_total must be a bool, got {type(allow_zero_total).__name__}."
        )

    working = df.copy()
    stripped_cols = [str(col).strip() for col in working.columns]
    known_cols = set(_CANONICAL_COLUMNS) | set(_COLUMN_ALIASES)
    normalized_cols: list[str] = []
    seen_cols: set[str] = set()
    for col in stripped_cols:
        low = col.lower()
        target_col = low if (low in known_cols and low not in stripped_cols) else col
        if target_col in seen_cols:
            normalized_cols.append(col)
        else:
            normalized_cols.append(target_col)
            seen_cols.add(target_col)
    working.columns = normalized_cols
    if working.columns.duplicated().any():
        working = working.loc[:, ~working.columns.duplicated(keep="first")].copy()

    for alias, canonical in _COLUMN_ALIASES.items():
        if alias in working.columns and canonical not in working.columns:
            working = working.rename(columns={alias: canonical})

    if working.empty:
        empty_clean = _empty_canonical_frame()
        empty_clean["invoice_date"] = pd.to_datetime(empty_clean["invoice_date"])
        empty_rejected = _empty_canonical_frame()
        empty_rejected["invalid_reason"] = pd.Series(dtype="object")
        report = CleaningReport(
            total_rows=0,
            valid_rows=0,
            dropped_rows=0,
            duplicates_removed=0,
            rejection_counts={},
        )
        return CleaningResult(cleaned_df=empty_clean, rejected_df=empty_rejected, report=report)

    missing_required = [col for col in ("invoice_date", "total") if col not in working.columns]
    if missing_required:
        raise EDAError(
            f"Expense DataFrame is missing required column(s): {', '.join(missing_required)}."
        )

    if "vendor_name" not in working.columns:
        working["vendor_name"] = EDA_DEFAULT_VENDOR
    if "category_name" not in working.columns:
        working["category_name"] = EDA_DEFAULT_CATEGORY
    if "currency" not in working.columns:
        working["currency"] = DEFAULT_CURRENCY
    if "tax" not in working.columns:
        working["tax"] = 0.0
    if "subtotal" not in working.columns:
        working["subtotal"] = np.nan
    if "is_anomaly" not in working.columns:
        working["is_anomaly"] = False
    if "item_count" not in working.columns:
        working["item_count"] = 0

    working["vendor_name"] = pd.Series(
        [
            _normalize_text_cell(v, case="upper", default=EDA_DEFAULT_VENDOR)
            for v in working["vendor_name"].tolist()
        ],
        index=working.index,
        dtype="object",
    )
    working["category_name"] = pd.Series(
        [
            _normalize_text_cell(v, case="lower", default=EDA_DEFAULT_CATEGORY)
            for v in working["category_name"].tolist()
        ],
        index=working.index,
        dtype="object",
    )
    working["currency"] = pd.Series(
        [
            _normalize_text_cell(v, case="upper", default=DEFAULT_CURRENCY)
            for v in working["currency"].tolist()
        ],
        index=working.index,
        dtype="object",
    )

    for opt_col in ("invoice_number", "image_path", "anomaly_reason", "notes"):
        if opt_col in working.columns:
            working[opt_col] = pd.Series(
                [_normalize_text_cell(v, case="preserve", default=None) for v in working[opt_col].tolist()],
                index=working.index,
                dtype="object",
            )

    working["total"] = _coerce_numeric_series(working["total"])
    working["tax"] = _coerce_numeric_series(working["tax"]).fillna(0.0)
    working["subtotal"] = _coerce_numeric_series(working["subtotal"])

    if "ocr_confidence" in working.columns:
        working["ocr_confidence"] = _coerce_numeric_series(working["ocr_confidence"])
    if "invoice_id" in working.columns:
        working["invoice_id"] = _coerce_numeric_series(working["invoice_id"])
    if "vendor_id" in working.columns:
        working["vendor_id"] = _coerce_numeric_series(working["vendor_id"])
    if "category_id" in working.columns:
        working["category_id"] = _coerce_numeric_series(working["category_id"])

    item_counts = _coerce_numeric_series(working["item_count"]).fillna(0.0)
    working["item_count"] = item_counts.clip(lower=0).round().astype(int)
    working["is_anomaly"] = pd.Series(
        [_coerce_bool_value(v) for v in working["is_anomaly"].tolist()],
        index=working.index,
        dtype="bool",
    )

    parsed_dates = _parse_dates(working["invoice_date"])
    working["invoice_date"] = parsed_dates
    working["month"] = parsed_dates.dt.strftime("%Y-%m")

    # Validate each row and accumulate explicit rejection reasons.
    reasons_per_row: list[list[str]] = [[] for _ in range(len(working))]
    rejection_counts: dict[str, int] = {}

    def _flag(mask: pd.Series, reason: str) -> None:
        """Record row-level validation failures and increment rejection counts."""
        hits = mask.fillna(False).to_numpy()
        count = int(hits.sum())
        if count > 0:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + count
            for idx, is_hit in enumerate(hits):
                if is_hit:
                    reasons_per_row[idx].append(reason)

    _flag(working["invoice_date"].isna(), "invalid_or_missing_date")
    _flag(working["total"].isna(), "invalid_or_missing_total")
    _flag(working["total"].notna() & (working["total"] < 0), "negative_total")
    if not allow_zero_total:
        _flag(working["total"].notna() & (working["total"] == 0), "zero_total")
    _flag(working["tax"] < 0, "negative_tax")
    _flag(working["subtotal"].notna() & (working["subtotal"] < 0), "negative_subtotal")

    invalid_reason_series = pd.Series(
        ["; ".join(reasons) if reasons else None for reasons in reasons_per_row],
        index=working.index,
        dtype="object",
    )
    invalid_mask = invalid_reason_series.notna()

    rejected_parts: list[pd.DataFrame] = []
    if invalid_mask.any():
        bad_rows = working.loc[invalid_mask].copy()
        bad_rows["invalid_reason"] = invalid_reason_series.loc[invalid_mask]
        rejected_parts.append(bad_rows)

    valid_df = working.loc[~invalid_mask].copy()
    duplicates_removed = 0

    if drop_duplicates and not valid_df.empty:
        # 1. Deduplicate non-null invoice_id rows first.
        if "invoice_id" in valid_df.columns:
            has_id = valid_df["invoice_id"].notna()
            if has_id.any():
                dup_id_mask = has_id & valid_df.duplicated(subset=["invoice_id"], keep="first")
                if dup_id_mask.any():
                    dup_id_rows = valid_df.loc[dup_id_mask].copy()
                    dup_id_rows["invalid_reason"] = "duplicate_invoice_id"
                    rejected_parts.append(dup_id_rows)
                    n_dup_id = int(dup_id_mask.sum())
                    duplicates_removed += n_dup_id
                    rejection_counts["duplicate_invoice_id"] = (
                        rejection_counts.get("duplicate_invoice_id", 0) + n_dup_id
                    )
                    valid_df = valid_df.loc[~dup_id_mask].copy()

        # 2. Deduplicate exact duplicate normalized records (when invoice_id is absent/null,
        #    or identical across all semantic expense columns).
        dedup_subset = [
            col
            for col in (
                "invoice_id",
                "invoice_number",
                "invoice_date",
                "vendor_name",
                "category_name",
                "subtotal",
                "tax",
                "total",
                "currency",
            )
            if col in valid_df.columns
        ]
        if dedup_subset:
            dup_row_mask = valid_df.duplicated(subset=dedup_subset, keep="first")
            if dup_row_mask.any():
                dup_rows = valid_df.loc[dup_row_mask].copy()
                dup_rows["invalid_reason"] = "duplicate_row"
                rejected_parts.append(dup_rows)
                n_dup_rows = int(dup_row_mask.sum())
                duplicates_removed += n_dup_rows
                rejection_counts["duplicate_row"] = (
                    rejection_counts.get("duplicate_row", 0) + n_dup_rows
                )
                valid_df = valid_df.loc[~dup_row_mask].copy()

    # Round currency columns cleanly and sort chronologically.
    for money_col in ("total", "tax", "subtotal"):
        valid_df[money_col] = valid_df[money_col].round(2)

    if "invoice_id" in valid_df.columns and valid_df["invoice_id"].notna().all():
        valid_df["invoice_id"] = valid_df["invoice_id"].astype(int)

    sort_cols = ["invoice_date"]
    if "invoice_id" in valid_df.columns:
        sort_cols.append("invoice_id")
    valid_df = valid_df.sort_values(sort_cols, ascending=True, kind="mergesort").reset_index(
        drop=True
    )

    if rejected_parts:
        rejected_df = pd.concat(rejected_parts, ignore_index=True)
    else:
        rejected_df = valid_df.iloc[0:0].copy()
        rejected_df["invalid_reason"] = pd.Series(dtype="object")

    report = CleaningReport(
        total_rows=len(working),
        valid_rows=len(valid_df),
        dropped_rows=len(working) - len(valid_df),
        duplicates_removed=duplicates_removed,
        rejection_counts=rejection_counts,
    )
    logger.info(
        "Cleaned expenses: total=%d valid=%d dropped=%d duplicates=%d",
        report.total_rows,
        report.valid_rows,
        report.dropped_rows,
        report.duplicates_removed,
    )
    return CleaningResult(cleaned_df=valid_df, rejected_df=rejected_df, report=report)


def clean_expenses(
    df: pd.DataFrame,
    *,
    drop_invalid: bool = True,
    drop_duplicates: bool = True,
    allow_zero_total: bool = True,
) -> pd.DataFrame:
    """Clean and normalize an expense DataFrame.

    Args:
        df: Raw expense DataFrame.
        drop_invalid: When True, drop invalid/negative/duplicate rows and return only
            valid rows. When False, retain all rows and append ``is_valid`` and
            ``validation_error`` columns for downstream inspection.
        drop_duplicates: Whether duplicate rows are removed/flagged.
        allow_zero_total: Whether zero-dollar invoices are considered valid.

    Returns:
        Cleaned Pandas DataFrame.

    Raises:
        ValueError: If parameters have invalid types.
        EDAError: If required columns are missing on non-empty input.
    """
    if not isinstance(drop_invalid, bool):
        raise ValueError(f"drop_invalid must be a bool, got {type(drop_invalid).__name__}.")

    result = clean_expenses_with_report(
        df,
        drop_duplicates=drop_duplicates,
        allow_zero_total=allow_zero_total,
    )
    if drop_invalid:
        return result.cleaned_df

    valid_marked = result.cleaned_df.copy()
    valid_marked["is_valid"] = True
    valid_marked["validation_error"] = None

    if result.rejected_df.empty:
        return valid_marked

    rejected_marked = result.rejected_df.copy()
    rejected_marked["is_valid"] = False
    rejected_marked["validation_error"] = rejected_marked["invalid_reason"]
    rejected_marked = rejected_marked.drop(columns=["invalid_reason"])
    if valid_marked.empty:
        return rejected_marked.reset_index(drop=True)
    return pd.concat([valid_marked, rejected_marked], ignore_index=True)


def export_expenses_csv(
    df: pd.DataFrame,
    csv_path: Path | str = EXPENSES_CSV_PATH,
) -> Path:
    """Export cleaned expense records to a UTF-8 CSV file.

    Args:
        df: Cleaned expense DataFrame.
        csv_path: Target CSV output path.

    Returns:
        Resolved Path to the written CSV file.

    Raises:
        ValueError: If ``df`` is not a DataFrame or ``csv_path`` is empty.
        EDAError: If writing the CSV fails.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")
    target = _validate_path_arg(csv_path, "csv_path")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False, encoding="utf-8")
    except OSError as exc:
        raise EDAError(f"Failed exporting expenses CSV to '{target}': {exc}") from exc

    logger.info("Exported %d expense records to '%s'.", len(df), target)
    return target


def _validate_agg_input(df: pd.DataFrame, required_columns: tuple[str, ...]) -> None:
    """Ensure aggregation input is a DataFrame with required columns."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        return
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise EDAError(
            f"DataFrame missing required column(s) for aggregation: {', '.join(missing)}."
        )


def aggregate_spend_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate invoice counts, total spend, average spend, and share by category.

    Args:
        df: Cleaned expense DataFrame.

    Returns:
        DataFrame with columns ``['category_name', 'invoice_count', 'total_spent',
        'avg_spent', 'share_pct']`` sorted by ``total_spent`` descending.
    """
    _validate_agg_input(df, ("category_name", "total"))
    columns = ["category_name", "invoice_count", "total_spent", "avg_spent", "share_pct"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        df.groupby("category_name", dropna=False)["total"]
        .agg(invoice_count="count", total_spent="sum", avg_spent="mean")
        .reset_index()
    )
    grand_total = float(grouped["total_spent"].sum())
    grouped["share_pct"] = (
        (grouped["total_spent"] / grand_total) * 100.0 if grand_total > 0 else 0.0
    )
    grouped["total_spent"] = grouped["total_spent"].round(2)
    grouped["avg_spent"] = grouped["avg_spent"].round(2)
    grouped["share_pct"] = grouped["share_pct"].round(2)
    grouped["invoice_count"] = grouped["invoice_count"].astype(int)

    return grouped.sort_values(
        ["total_spent", "category_name"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)[columns]


def aggregate_spend_by_month(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate invoice counts, total spend, and average spend chronologically by month.

    Args:
        df: Cleaned expense DataFrame (must contain ``month`` or ``invoice_date`` and ``total``).

    Returns:
        DataFrame with columns ``['month', 'invoice_count', 'total_spent', 'avg_spent']``
        sorted chronologically ascending.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")
    columns = ["month", "invoice_count", "total_spent", "avg_spent"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    working = df.copy()
    if "month" not in working.columns:
        if "invoice_date" not in working.columns:
            raise EDAError(
                "DataFrame missing required column(s) for monthly aggregation: month or invoice_date."
            )
        parsed = _parse_dates(working["invoice_date"])
        working["month"] = parsed.dt.strftime("%Y-%m")
    _validate_agg_input(working, ("month", "total"))

    working["month"] = pd.Series(
        [_normalize_text_cell(m, case="preserve", default=None) for m in working["month"].tolist()],
        index=working.index,
        dtype="object",
    )
    working = working.loc[working["month"].notna()].copy()
    if working.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        working.groupby("month", dropna=True)["total"]
        .agg(invoice_count="count", total_spent="sum", avg_spent="mean")
        .reset_index()
    )
    grouped["total_spent"] = grouped["total_spent"].round(2)
    grouped["avg_spent"] = grouped["avg_spent"].round(2)
    grouped["invoice_count"] = grouped["invoice_count"].astype(int)

    return grouped.sort_values("month", ascending=True, kind="mergesort").reset_index(drop=True)[
        columns
    ]


def aggregate_spend_by_vendor(
    df: pd.DataFrame,
    top_n: int = EDA_TOP_VENDORS_N,
) -> pd.DataFrame:
    """Aggregate spend by vendor and return the top N vendors by total spend.

    Args:
        df: Cleaned expense DataFrame.
        top_n: Maximum number of vendors to return (must be >= 1).

    Returns:
        DataFrame with columns ``['vendor_name', 'invoice_count', 'total_spent',
        'avg_spent', 'share_pct']`` ordered by ``total_spent`` descending.
    """
    valid_top_n = _validate_positive_int(top_n, "top_n")
    _validate_agg_input(df, ("vendor_name", "total"))
    columns = ["vendor_name", "invoice_count", "total_spent", "avg_spent", "share_pct"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        df.groupby("vendor_name", dropna=False)["total"]
        .agg(invoice_count="count", total_spent="sum", avg_spent="mean")
        .reset_index()
    )
    grand_total = float(grouped["total_spent"].sum())
    grouped["share_pct"] = (
        (grouped["total_spent"] / grand_total) * 100.0 if grand_total > 0 else 0.0
    )
    grouped["total_spent"] = grouped["total_spent"].round(2)
    grouped["avg_spent"] = grouped["avg_spent"].round(2)
    grouped["share_pct"] = grouped["share_pct"].round(2)
    grouped["invoice_count"] = grouped["invoice_count"].astype(int)

    sorted_df = grouped.sort_values(
        ["total_spent", "vendor_name"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return sorted_df.head(valid_top_n).reset_index(drop=True)[columns]


def compute_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive summary statistics for a cleaned expense DataFrame.

    Args:
        df: Cleaned expense DataFrame.

    Returns:
        Dictionary of summary metrics (counts, totals, central tendencies, date range).
    """
    _validate_agg_input(df, ("invoice_date", "vendor_name", "category_name", "total"))
    if df.empty:
        return {
            "invoice_count": 0,
            "total_spend": 0.0,
            "total_tax": 0.0,
            "mean_spend": 0.0,
            "median_spend": 0.0,
            "std_spend": 0.0,
            "min_spend": 0.0,
            "max_spend": 0.0,
            "unique_vendors": 0,
            "unique_categories": 0,
            "min_date": None,
            "max_date": None,
            "top_category": None,
            "top_vendor": None,
        }

    totals = df["total"].astype(float)
    taxes = df["tax"].astype(float) if "tax" in df.columns else pd.Series([0.0] * len(df))
    parsed_dates = _parse_dates(df["invoice_date"])
    by_cat = aggregate_spend_by_category(df)
    by_vendor = aggregate_spend_by_vendor(df, top_n=1)

    min_date_val = parsed_dates.min()
    max_date_val = parsed_dates.max()

    return {
        "invoice_count": int(len(df)),
        "total_spend": round(float(totals.sum()), 2),
        "total_tax": round(float(taxes.sum()), 2),
        "mean_spend": round(float(totals.mean()), 2),
        "median_spend": round(float(totals.median()), 2),
        "std_spend": round(float(totals.std(ddof=1)) if len(totals) > 1 else 0.0, 2),
        "min_spend": round(float(totals.min()), 2),
        "max_spend": round(float(totals.max()), 2),
        "unique_vendors": int(df["vendor_name"].nunique(dropna=True)),
        "unique_categories": int(df["category_name"].nunique(dropna=True)),
        "min_date": min_date_val.strftime("%Y-%m-%d") if pd.notna(min_date_val) else None,
        "max_date": max_date_val.strftime("%Y-%m-%d") if pd.notna(max_date_val) else None,
        "top_category": (
            str(by_cat.iloc[0]["category_name"]) if not by_cat.empty else None
        ),
        "top_vendor": (
            str(by_vendor.iloc[0]["vendor_name"]) if not by_vendor.empty else None
        ),
    }


def _create_figure(
    figsize: tuple[float, float] = EDA_FIGURE_SIZE,
    dpi: int = EDA_CHART_DPI,
) -> Figure:
    """Create a Matplotlib Figure attached to an off-screen Agg canvas."""
    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


def _save_figure_if_requested(
    fig: Figure,
    output_path: Path | str | None,
    dpi: int,
) -> None:
    """Save figure to PNG if an output path is supplied."""
    if output_path is None:
        return
    target = _validate_path_arg(output_path, "output_path")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
    except OSError as exc:
        raise EDAError(f"Failed saving chart to '{target}': {exc}") from exc
    logger.info("Saved EDA chart to '%s'.", target)


def _render_empty_chart(
    title: str,
    *,
    output_path: Path | str | None = None,
    figsize: tuple[float, float] = EDA_FIGURE_SIZE,
    dpi: int = EDA_CHART_DPI,
) -> Figure:
    """Render an informative placeholder figure when no expense rows exist."""
    fig = _create_figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    ax.text(
        0.5,
        0.5,
        "No expense data available",
        ha="center",
        va="center",
        fontsize=13,
        color="#555555",
        transform=ax.transAxes,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    _save_figure_if_requested(fig, output_path, dpi)
    return fig


def _currency_axis_formatter(max_val: float) -> mtick.StrMethodFormatter:
    """Return an appropriate USD tick formatter based on data magnitude."""
    return mtick.StrMethodFormatter("${x:,.2f}" if 0 < max_val < 10 else "${x:,.0f}")


def _truncate_label(text: str, max_len: int = 35) -> str:
    """Truncate overly long axis tick labels cleanly."""
    if len(text) <= max_len:
        return text
    return f"{text[: max_len - 3]}..."


def plot_spend_by_category(
    df: pd.DataFrame,
    *,
    output_path: Path | str | None = None,
    figsize: tuple[float, float] = EDA_FIGURE_SIZE,
    dpi: int = EDA_CHART_DPI,
) -> Figure:
    """Generate a bar chart of total spend grouped by expense category.

    Args:
        df: Cleaned expense DataFrame (or pre-aggregated category DataFrame).
        output_path: Optional PNG destination path.
        figsize: Figure dimensions ``(width, height)`` in inches.
        dpi: Resolution used when saving the figure.

    Returns:
        Reusable ``matplotlib.figure.Figure`` instance.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")

    if {"category_name", "total_spent"}.issubset(df.columns):
        by_cat = df.copy()
        if not by_cat.empty:
            by_cat["total_spent"] = _coerce_numeric_series(by_cat["total_spent"])
            by_cat = by_cat.loc[by_cat["total_spent"].notna()].copy()
            if "share_pct" not in by_cat.columns and not by_cat.empty:
                grand_total = float(by_cat["total_spent"].sum())
                by_cat["share_pct"] = (
                    (by_cat["total_spent"] / grand_total) * 100.0 if grand_total > 0 else 0.0
                )
            by_cat = by_cat.sort_values(
                ["total_spent", "category_name"],
                ascending=[False, True],
                kind="mergesort",
            ).reset_index(drop=True)
    else:
        by_cat = aggregate_spend_by_category(df)

    if by_cat.empty:
        return _render_empty_chart(
            "Spend by Expense Category",
            output_path=output_path,
            figsize=figsize,
            dpi=dpi,
        )

    fig = _create_figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)

    labels = [_truncate_label(str(cat).title(), max_len=24) for cat in by_cat["category_name"]]
    values = by_cat["total_spent"].astype(float).tolist()
    shares = by_cat["share_pct"].astype(float).tolist()
    counts = (
        by_cat["invoice_count"].astype(int).tolist()
        if "invoice_count" in by_cat.columns
        else [0] * len(labels)
    )
    colors = [
        _CATEGORY_PALETTE.get(str(cat).lower(), _DEFAULT_BAR_COLORS[idx % len(_DEFAULT_BAR_COLORS)])
        for idx, cat in enumerate(by_cat["category_name"])
    ]

    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, values, color=colors, width=0.58, edgecolor="#222222", linewidth=0.6)
    max_val = max(values) if values else 0.0
    ax.set_ylim(0, max_val * 1.22 if max_val > 0 else 1.0)

    for bar, val, share, cnt in zip(bars, values, shares, counts):
        label_text = f"${val:,.2f}\n({share:.1f}%, n={cnt})" if cnt > 0 else f"${val:,.2f} ({share:.1f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (max_val * 0.02 if max_val > 0 else 0.02),
            label_text,
            ha="center",
            va="bottom",
            fontsize=8.5 if len(labels) > 6 else 9.0,
            color="#222222",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        labels,
        rotation=25 if len(labels) > 6 else 0,
        ha="right" if len(labels) > 6 else "center",
    )
    ax.set_title("Total Spend by Expense Category", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Total Spend (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(_currency_axis_formatter(max_val))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_figure_if_requested(fig, output_path, dpi)
    return fig


def plot_spend_by_month(
    df: pd.DataFrame,
    *,
    output_path: Path | str | None = None,
    figsize: tuple[float, float] = EDA_FIGURE_SIZE,
    dpi: int = EDA_CHART_DPI,
) -> Figure:
    """Generate a chronological monthly spend chart (bars + trend markers).

    Args:
        df: Cleaned expense DataFrame (or pre-aggregated monthly DataFrame).
        output_path: Optional PNG destination path.
        figsize: Figure dimensions ``(width, height)`` in inches.
        dpi: Resolution used when saving the figure.

    Returns:
        Reusable ``matplotlib.figure.Figure`` instance.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")

    if {"month", "total_spent"}.issubset(df.columns):
        by_month = df.copy()
        if not by_month.empty:
            by_month["month"] = pd.Series(
                [_normalize_text_cell(m, case="preserve", default=None) for m in by_month["month"].tolist()],
                index=by_month.index,
                dtype="object",
            )
            by_month["total_spent"] = _coerce_numeric_series(by_month["total_spent"])
            by_month = by_month.loc[
                by_month["month"].notna() & by_month["total_spent"].notna()
            ].sort_values("month", ascending=True, kind="mergesort").reset_index(drop=True)
    else:
        by_month = aggregate_spend_by_month(df)

    if by_month.empty:
        return _render_empty_chart(
            "Monthly Expense Trend",
            output_path=output_path,
            figsize=figsize,
            dpi=dpi,
        )

    fig = _create_figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)

    months = by_month["month"].astype(str).tolist()
    values = by_month["total_spent"].astype(float).tolist()
    counts = (
        by_month["invoice_count"].astype(int).tolist()
        if "invoice_count" in by_month.columns
        else [0] * len(months)
    )
    x_pos = np.arange(len(months))

    bars = ax.bar(
        x_pos,
        values,
        width=0.5,
        color="#4EA8DE",
        alpha=0.82,
        edgecolor="#1D3557",
        linewidth=0.7,
        label="Monthly Total",
    )
    if len(months) > 1:
        ax.plot(
            x_pos,
            values,
            color="#1D3557",
            marker="o",
            linewidth=2.0,
            markersize=6,
            label="Trend",
        )

    max_val = max(values) if values else 0.0
    ax.set_ylim(0, max_val * 1.22 if max_val > 0 else 1.0)

    for bar, val, cnt in zip(bars, values, counts):
        label_text = f"${val:,.2f}\n(n={cnt})" if cnt > 0 else f"${val:,.2f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (max_val * 0.025 if max_val > 0 else 0.02),
            label_text,
            ha="center",
            va="bottom",
            fontsize=9.0 if len(months) > 6 else 9.5,
            color="#1D3557",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        months,
        rotation=25 if len(months) > 6 else 0,
        ha="right" if len(months) > 6 else "center",
    )
    ax.set_title("Monthly Expense Spend", fontsize=13, fontweight="bold", pad=22)
    ax.set_xlabel("Month (YYYY-MM)", fontsize=11)
    ax.set_ylabel("Total Spend (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(_currency_axis_formatter(max_val))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2)

    fig.tight_layout()
    _save_figure_if_requested(fig, output_path, dpi)
    return fig


def plot_spend_by_vendor(
    df: pd.DataFrame,
    *,
    top_n: int = EDA_TOP_VENDORS_N,
    output_path: Path | str | None = None,
    figsize: tuple[float, float] = EDA_FIGURE_SIZE,
    dpi: int = EDA_CHART_DPI,
) -> Figure:
    """Generate a horizontal bar chart of the top N vendors by total spend.

    Args:
        df: Cleaned expense DataFrame (or pre-aggregated vendor DataFrame).
        top_n: Maximum number of vendors to plot.
        output_path: Optional PNG destination path.
        figsize: Figure dimensions ``(width, height)`` in inches.
        dpi: Resolution used when saving the figure.

    Returns:
        Reusable ``matplotlib.figure.Figure`` instance.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")
    valid_top_n = _validate_positive_int(top_n, "top_n")

    if {"vendor_name", "total_spent"}.issubset(df.columns):
        by_vendor = df.copy()
        if not by_vendor.empty:
            by_vendor["total_spent"] = _coerce_numeric_series(by_vendor["total_spent"])
            by_vendor = (
                by_vendor.loc[by_vendor["total_spent"].notna()]
                .sort_values(
                    ["total_spent", "vendor_name"],
                    ascending=[False, True],
                    kind="mergesort",
                )
                .head(valid_top_n)
                .reset_index(drop=True)
            )
    else:
        by_vendor = aggregate_spend_by_vendor(df, top_n=valid_top_n)

    if by_vendor.empty:
        return _render_empty_chart(
            f"Top {valid_top_n} Vendors by Spend",
            output_path=output_path,
            figsize=figsize,
            dpi=dpi,
        )

    # Reverse order so the highest spender renders at the top of the horizontal bar chart.
    ordered = by_vendor.iloc[::-1].reset_index(drop=True)
    vendors = [_truncate_label(str(v), max_len=35) for v in ordered["vendor_name"]]
    values = ordered["total_spent"].astype(float).tolist()
    counts = (
        ordered["invoice_count"].astype(int).tolist()
        if "invoice_count" in ordered.columns
        else [0] * len(vendors)
    )

    fig_height = max(figsize[1], 0.48 * len(vendors) + 2.0)
    fig = _create_figure(figsize=(figsize[0], fig_height), dpi=dpi)
    ax = fig.add_subplot(111)

    y_pos = np.arange(len(vendors))
    bars = ax.barh(
        y_pos,
        values,
        height=0.62,
        color="#2E86AB",
        edgecolor="#1B4965",
        linewidth=0.6,
    )
    max_val = max(values) if values else 0.0
    ax.set_xlim(0, max_val * 1.24 if max_val > 0 else 1.0)

    for bar, val, cnt in zip(bars, values, counts):
        label_text = f"${val:,.2f} (n={cnt})" if cnt > 0 else f"${val:,.2f}"
        ax.text(
            bar.get_width() + (max_val * 0.015 if max_val > 0 else 0.02),
            bar.get_y() + bar.get_height() / 2.0,
            label_text,
            va="center",
            ha="left",
            fontsize=9,
            color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(vendors, fontsize=9.5)
    ax.set_title(
        f"Top {min(valid_top_n, len(vendors))} Vendors by Total Spend",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Total Spend (USD)", fontsize=11)
    ax.set_ylabel("Vendor", fontsize=11)
    ax.xaxis.set_major_formatter(_currency_axis_formatter(max_val))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_figure_if_requested(fig, output_path, dpi)
    return fig


def generate_all_charts(
    df: pd.DataFrame,
    *,
    charts_dir: Path | str = CHARTS_DIR,
    top_n: int = EDA_TOP_VENDORS_N,
    dpi: int = EDA_CHART_DPI,
) -> dict[str, Path]:
    """Generate and save all three EDA charts into ``charts_dir``.

    Args:
        df: Cleaned expense DataFrame.
        charts_dir: Output directory for PNG chart files.
        top_n: Maximum number of vendors in the vendor spend chart.
        dpi: Image DPI for saved PNG files.

    Returns:
        Mapping of chart keys (``'category'``, ``'month'``, ``'vendor'``) to saved PNG paths.
    """
    valid_top_n = _validate_positive_int(top_n, "top_n")
    out_dir = _validate_path_arg(charts_dir, "charts_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    category_path = out_dir / "spend_by_category.png"
    month_path = out_dir / "spend_by_month.png"
    vendor_path = out_dir / "spend_by_vendor.png"

    plot_spend_by_category(df, output_path=category_path, dpi=dpi)
    plot_spend_by_month(df, output_path=month_path, dpi=dpi)
    plot_spend_by_vendor(df, top_n=valid_top_n, output_path=vendor_path, dpi=dpi)

    return {
        "category": category_path,
        "month": month_path,
        "vendor": vendor_path,
    }


def run_eda(
    source: str = "db",
    *,
    db_path: Path | str = DB_PATH,
    csv_path: Path | str = EXPENSES_CSV_PATH,
    charts_dir: Path | str = CHARTS_DIR,
    export_csv: bool | None = None,
    top_n: int = EDA_TOP_VENDORS_N,
    dpi: int = EDA_CHART_DPI,
    db_manager: DatabaseManager | None = None,
) -> EDAReport:
    """Execute the full EDA workflow: load, clean, export CSV, aggregate, and plot.

    Args:
        source: Data source mode (``'db'``, ``'csv'``, or ``'auto'``).
        db_path: SQLite database path.
        csv_path: Expense CSV path (input when ``source='csv'``; export target otherwise).
        charts_dir: Directory where Matplotlib PNG charts are saved.
        export_csv: Whether to export cleaned rows to ``csv_path``. Defaults to True when
            loading from SQLite and False when loading from CSV.
        top_n: Number of top vendors to include in vendor summary and chart.
        dpi: Resolution of saved PNG charts.
        db_manager: Optional preconfigured ``DatabaseManager`` instance.

    Returns:
        ``EDAReport`` containing summary stats, aggregations, and output artifact paths.
    """
    valid_top_n = _validate_positive_int(top_n, "top_n")
    raw_df = load_expenses(
        source=source,
        db_path=db_path,
        csv_path=csv_path,
        db_manager=db_manager,
    )
    resolved_source = source.strip().lower()
    if resolved_source == "auto":
        resolved_source = (
            "db" if (db_manager is not None or Path(db_path).is_file()) else "csv"
        )

    cleaning_result = clean_expenses_with_report(raw_df)
    clean_df = cleaning_result.cleaned_df

    should_export = (resolved_source == "db") if export_csv is None else bool(export_csv)
    exported_path: Path | None = None
    if should_export:
        exported_path = export_expenses_csv(clean_df, csv_path=csv_path)

    by_category = aggregate_spend_by_category(clean_df)
    by_month = aggregate_spend_by_month(clean_df)
    by_vendor = aggregate_spend_by_vendor(clean_df, top_n=valid_top_n)
    summary = compute_summary_stats(clean_df)
    chart_paths = generate_all_charts(
        clean_df,
        charts_dir=charts_dir,
        top_n=valid_top_n,
        dpi=dpi,
    )

    logger.info(
        "EDA complete (source=%s): invoices=%d total_spend=$%.2f mean=$%.2f median=$%.2f categories=%d vendors=%d",
        resolved_source,
        summary["invoice_count"],
        summary["total_spend"],
        summary["mean_spend"],
        summary["median_spend"],
        summary["unique_categories"],
        summary["unique_vendors"],
    )

    return EDAReport(
        source=resolved_source,
        summary=summary,
        cleaning_report=cleaning_result.report,
        by_category=by_category,
        by_month=by_month,
        by_vendor=by_vendor,
        csv_path=exported_path,
        chart_paths=chart_paths,
    )


def format_eda_summary(report: EDAReport) -> str:
    """Format an ``EDAReport`` into a human-readable summary table."""
    s = report.summary
    c = report.cleaning_report
    lines: list[str] = [
        "Exploratory Data Analysis (EDA) Summary",
        "=" * 72,
        f"Source           : {report.source}",
        f"Rows (raw/valid) : {c.total_rows} raw -> {c.valid_rows} valid (dropped={c.dropped_rows}, duplicates={c.duplicates_removed})",
        f"Date range       : {s['min_date']} to {s['max_date']}",
        f"Total spend      : ${s['total_spend']:,.2f} (tax=${s['total_tax']:,.2f})",
        f"Invoice stats    : mean=${s['mean_spend']:,.2f}, median=${s['median_spend']:,.2f}, "
        f"std=${s['std_spend']:,.2f}, min=${s['min_spend']:,.2f}, max=${s['max_spend']:,.2f}",
        f"Entities         : {s['unique_vendors']} vendors, {s['unique_categories']} categories",
        f"Top category/vend: {s['top_category']} / {s['top_vendor']}",
        "-" * 72,
        "Spend by Category:",
    ]

    if report.by_category.empty:
        lines.append("  (none)")
    else:
        for _, row in report.by_category.iterrows():
            lines.append(
                f"  - {str(row['category_name']):<12} count={int(row['invoice_count']):>3}  "
                f"total=${float(row['total_spent']):>9,.2f}  avg=${float(row['avg_spent']):>7,.2f}  "
                f"share={float(row['share_pct']):>5.2f}%"
            )

    lines.append("-" * 72)
    lines.append("Spend by Month:")
    if report.by_month.empty:
        lines.append("  (none)")
    else:
        for _, row in report.by_month.iterrows():
            lines.append(
                f"  - {str(row['month']):<12} count={int(row['invoice_count']):>3}  "
                f"total=${float(row['total_spent']):>9,.2f}  avg=${float(row['avg_spent']):>7,.2f}"
            )

    lines.append("-" * 72)
    lines.append(f"Top {len(report.by_vendor)} Vendors:")
    if report.by_vendor.empty:
        lines.append("  (none)")
    else:
        for _, row in report.by_vendor.iterrows():
            lines.append(
                f"  - {str(row['vendor_name']):<22} count={int(row['invoice_count']):>3}  "
                f"total=${float(row['total_spent']):>9,.2f}  share={float(row['share_pct']):>5.2f}%"
            )

    lines.append("-" * 72)
    if report.csv_path is not None:
        lines.append(f"Exported CSV     : {report.csv_path}")
    for key, path in report.chart_paths.items():
        lines.append(f"Chart ({key:<8}): {path}")
    lines.append("=" * 72)
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for running Phase 6 EDA."""
    parser = argparse.ArgumentParser(
        description="Run Exploratory Data Analysis on expenses and generate Matplotlib charts."
    )
    parser.add_argument(
        "--source",
        choices=("auto", "db", "csv"),
        default="db",
        help="Input expense source (default: db).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(DB_PATH),
        help="Path to SQLite database file (default: data/invoices.db).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=str(EXPENSES_CSV_PATH),
        help="Path to expenses CSV file (default: data/expenses.csv).",
    )
    parser.add_argument(
        "--charts-dir",
        type=str,
        default=str(CHARTS_DIR),
        help="Directory for generated PNG charts (default: data/charts).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=EDA_TOP_VENDORS_N,
        help=f"Maximum number of vendors to plot (default: {EDA_TOP_VENDORS_N}).",
    )
    parser.add_argument(
        "--no-export-csv",
        action="store_true",
        help="Do not write cleaned expense rows to CSV.",
    )
    parser.add_argument(
        "--log-level",
        default=LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    return parser


def _configure_logging(level_name: str) -> None:
    """Set logging level consistently across EDA and database loggers."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logger.setLevel(level)
    logging.getLogger("db.database").setLevel(level)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Exploratory Data Analysis and chart generation."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    try:
        db_path = _validate_path_arg(args.db, "--db")
        csv_path = _validate_path_arg(args.csv, "--csv")
        charts_dir = _validate_path_arg(args.charts_dir, "--charts-dir")
        export_flag: bool | None = False if args.no_export_csv else None
        report = run_eda(
            source=args.source,
            db_path=db_path,
            csv_path=csv_path,
            charts_dir=charts_dir,
            export_csv=export_flag,
            top_n=args.top_n,
        )
    except (FileNotFoundError, ValueError, EDAError, DatabaseError) as exc:
        logger.error("EDA execution failed: %s", exc)
        return 1

    sys.stdout.write(format_eda_summary(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
