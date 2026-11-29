"""SciPy-based anomaly detection and hypothesis testing for invoice spending.

Implements z-score and IQR outlier detection on invoice totals, plus
Kruskal-Wallis and one-way ANOVA hypothesis tests across expense categories.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy import stats

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import (
    ANOMALY_DEFAULT_TEST,
    ANOMALY_HYPOTHESIS_ALPHA,
    ANOMALY_IQR_MULTIPLIER,
    ANOMALY_MIN_SAMPLES,
    ANOMALY_MODIFIED_ZSCORE_THRESHOLD,
    ANOMALY_ZSCORE_THRESHOLD,
    DB_PATH,
    get_logger,
)
from db.database import DatabaseManager

logger = get_logger(__name__)


class AnomalyError(Exception):
    """Raised when anomaly detection encounters unrecoverable errors."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class AnomalousInvoice:
    """Single invoice flagged as anomalous with human-readable reasons."""

    invoice_id: int
    vendor_name: str
    category_name: str
    invoice_date: str
    total: float
    reasons: tuple[str, ...]

    @property
    def reason_text(self) -> str:
        """Return semicolon-separated reason string for DB storage."""
        return "; ".join(self.reasons)


@dataclass(frozen=True, slots=True)
class CategoryTestResult:
    """Result of a hypothesis test on spending across expense categories."""

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    is_significant: bool
    n_groups: int
    group_stats: dict[str, dict[str, float]]

    @property
    def summary(self) -> str:
        """Return one-line significance summary."""
        sig = "SIGNIFICANT" if self.is_significant else "not significant"
        stat_label = "F" if "ANOVA" in self.test_name else "H"
        return (
            f"{self.test_name}: {stat_label}={self.statistic:.4f}, p={self.p_value:.4f}, "
            f"alpha={self.alpha}, {sig} ({self.n_groups} groups)"
        )


@dataclass(slots=True)
class AnomalyReport:
    """Aggregate anomaly detection report."""

    anomalies: list[AnomalousInvoice] = field(default_factory=list)
    category_test: CategoryTestResult | None = None
    total_invoices: int = 0
    total_anomalies: int = 0

    def __post_init__(self) -> None:
        """Update computed count."""
        self.total_anomalies = len(self.anomalies)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_totals(totals: Any) -> np.ndarray:
    """Validate and clean a numeric array, filtering NaN/Inf/negative values.

    Args:
        totals: Array-like of numeric invoice totals.

    Returns:
        1-D float64 numpy array with only finite non-negative values.

    Raises:
        AnomalyError: If input is not array-like or yields no valid values.
    """
    if totals is None:
        raise AnomalyError("totals must be array-like, got None.")
    try:
        arr = np.asarray(totals, dtype=np.float64).ravel()
    except (TypeError, ValueError) as exc:
        raise AnomalyError(f"Cannot convert totals to numeric array: {exc}") from exc
    mask = np.isfinite(arr) & (arr >= 0)
    clean = arr[mask]
    if clean.size == 0:
        raise AnomalyError("No valid (finite, non-negative) totals provided.")
    return clean


def _validate_threshold(value: float, name: str) -> float:
    """Validate a numeric threshold is finite and positive.

    Args:
        value: Threshold value.
        name: Parameter name for error messages.

    Returns:
        Validated float.

    Raises:
        ValueError: If value is not finite and positive.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}.")
    fv = float(value)
    if not math.isfinite(fv) or fv <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value}.")
    return fv


# ---------------------------------------------------------------------------
# Z-score outlier detection
# ---------------------------------------------------------------------------

def detect_zscore_outliers(
    totals: Any,
    threshold: float = ANOMALY_ZSCORE_THRESHOLD,
) -> list[int]:
    """Detect outlier indices using z-score on invoice totals.

    Args:
        totals: Array-like of numeric invoice totals.
        threshold: Z-score magnitude above which a value is anomalous.

    Returns:
        Sorted list of indices (into the original array) flagged as outliers.

    Raises:
        AnomalyError: If totals array is invalid.
        ValueError: If threshold is invalid.
    """
    thr = _validate_threshold(threshold, "threshold")
    clean = _validate_totals(totals)
    if clean.size < 2:
        return []
    std = float(np.std(clean, ddof=0))
    if std == 0.0:
        return []
    z = stats.zscore(clean, ddof=0)
    indices = np.where(np.abs(z) > thr)[0].tolist()
    return sorted(indices)


def detect_modified_zscore_outliers(
    totals: Any,
    threshold: float = ANOMALY_MODIFIED_ZSCORE_THRESHOLD,
) -> list[int]:
    """Detect outlier indices using MAD-based modified z-score (robust for small N).

    Computes ``M_i = 0.6745 * (x_i - median) / MAD``. Falls back to empty list
    when MAD is zero.

    Args:
        totals: Array-like of numeric invoice totals.
        threshold: Modified z-score magnitude threshold (default 3.5).

    Returns:
        Sorted list of outlier indices.
    """
    thr = _validate_threshold(threshold, "threshold")
    clean = _validate_totals(totals)
    if clean.size < 3:
        return []
    median = float(np.median(clean))
    abs_dev = np.abs(clean - median)
    mad = float(np.median(abs_dev))
    if mad == 0.0:
        return []
    mod_z = 0.6745 * (clean - median) / mad
    indices = np.where(np.abs(mod_z) > thr)[0].tolist()
    return sorted(indices)


def detect_zscore_outliers_per_category(
    category_totals: dict[str, list[float]],
    threshold: float = ANOMALY_ZSCORE_THRESHOLD,
    min_samples: int = ANOMALY_MIN_SAMPLES,
) -> dict[str, list[int]]:
    """Detect z-score outliers within each expense category.

    Args:
        category_totals: Mapping of category name to list of totals.
        threshold: Z-score threshold.
        min_samples: Minimum samples per category to run detection.

    Returns:
        Dict mapping category name to list of outlier indices within that category.

    Raises:
        ValueError: If inputs are invalid.
    """
    thr = _validate_threshold(threshold, "threshold")
    if not isinstance(category_totals, dict):
        raise ValueError(f"category_totals must be dict, got {type(category_totals).__name__}.")
    result: dict[str, list[int]] = {}
    for cat, vals in category_totals.items():
        if not isinstance(cat, str) or not cat.strip():
            continue
        try:
            arr = _validate_totals(vals)
        except AnomalyError:
            continue
        if arr.size < min_samples:
            continue
        result[cat] = detect_zscore_outliers(arr, threshold=thr)
    return result


# ---------------------------------------------------------------------------
# IQR outlier detection
# ---------------------------------------------------------------------------

def detect_iqr_outliers(
    totals: Any,
    multiplier: float = ANOMALY_IQR_MULTIPLIER,
) -> list[int]:
    """Detect outlier indices using the IQR (interquartile range) method.

    Args:
        totals: Array-like of numeric invoice totals.
        multiplier: IQR multiplier for fence calculation (default 1.5).

    Returns:
        Sorted list of indices flagged as outliers.

    Raises:
        AnomalyError: If totals array is invalid.
        ValueError: If multiplier is invalid.
    """
    mult = _validate_threshold(multiplier, "multiplier")
    clean = _validate_totals(totals)
    if clean.size < 2:
        return []
    q1 = float(np.percentile(clean, 25))
    q3 = float(np.percentile(clean, 75))
    iqr = q3 - q1
    if iqr == 0.0:
        return []
    lower = q1 - mult * iqr
    upper = q3 + mult * iqr
    indices = np.where((clean < lower) | (clean > upper))[0].tolist()
    return sorted(indices)


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------

def run_category_hypothesis_test(
    category_totals: dict[str, list[float]],
    test: str = ANOMALY_DEFAULT_TEST,
    alpha: float = ANOMALY_HYPOTHESIS_ALPHA,
    min_samples: int = ANOMALY_MIN_SAMPLES,
) -> CategoryTestResult:
    """Run a hypothesis test on spending distributions across categories.

    Supports Kruskal-Wallis (non-parametric, default) and one-way ANOVA.

    Args:
        category_totals: Mapping of category name to list of totals.
        test: ``'kruskal'`` or ``'anova'``.
        alpha: Significance level.
        min_samples: Minimum samples per group to include.

    Returns:
        CategoryTestResult with test statistics and significance.

    Raises:
        AnomalyError: If fewer than 2 valid groups are available.
        ValueError: If test name or alpha is invalid.
    """
    if test not in ("kruskal", "anova"):
        raise ValueError(f"test must be 'kruskal' or 'anova', got {test!r}.")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be numeric, got {type(alpha).__name__}.")
    alpha_f = float(alpha)
    if not (0 < alpha_f < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if not isinstance(category_totals, dict):
        raise ValueError(f"category_totals must be dict, got {type(category_totals).__name__}.")

    groups: dict[str, np.ndarray] = {}
    for cat, vals in category_totals.items():
        if not isinstance(cat, str) or not cat.strip():
            continue
        try:
            arr = _validate_totals(vals)
        except AnomalyError:
            continue
        if arr.size >= min_samples:
            groups[cat.strip()] = arr

    if len(groups) < 2:
        raise AnomalyError(
            f"Need >= 2 valid category groups (min_samples={min_samples}), "
            f"got {len(groups)}."
        )

    group_stats: dict[str, dict[str, float]] = {}
    for cat, arr in groups.items():
        group_stats[cat] = {
            "count": float(arr.size),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    arrays = list(groups.values())
    test_name = "Kruskal-Wallis" if test == "kruskal" else "One-way ANOVA"
    # Check if all values across groups are identical
    all_vals = np.concatenate(arrays)
    if np.all(all_vals == all_vals[0]):
        return CategoryTestResult(
            test_name=test_name,
            statistic=0.0,
            p_value=1.0,
            alpha=alpha_f,
            is_significant=False,
            n_groups=len(groups),
            group_stats=group_stats,
        )

    if test == "kruskal":
        stat, p = stats.kruskal(*arrays)
    else:
        stat, p = stats.f_oneway(*arrays)

    return CategoryTestResult(
        test_name=test_name,
        statistic=float(stat),
        p_value=float(p),
        alpha=alpha_f,
        is_significant=bool(float(p) < alpha_f),
        n_groups=len(groups),
        group_stats=group_stats,
    )


# ---------------------------------------------------------------------------
# Full anomaly analysis
# ---------------------------------------------------------------------------

def run_anomaly_detection(
    db: DatabaseManager,
    zscore_threshold: float = ANOMALY_ZSCORE_THRESHOLD,
    iqr_multiplier: float = ANOMALY_IQR_MULTIPLIER,
    hypothesis_test: str = ANOMALY_DEFAULT_TEST,
    alpha: float = ANOMALY_HYPOTHESIS_ALPHA,
    min_samples: int = ANOMALY_MIN_SAMPLES,
) -> AnomalyReport:
    """Run full anomaly detection on invoices stored in SQLite.

    Combines z-score, IQR, and per-category z-score detection, then runs
    a hypothesis test on spending across categories.

    Args:
        db: Initialized DatabaseManager instance.
        zscore_threshold: Z-score outlier threshold.
        iqr_multiplier: IQR fence multiplier.
        hypothesis_test: ``'kruskal'`` or ``'anova'``.
        alpha: Hypothesis test significance level.
        min_samples: Minimum samples per category for per-category analysis.

    Returns:
        AnomalyReport with flagged invoices and hypothesis test results.
    """
    details = db.get_invoices_with_details()
    if not details:
        logger.warning("No invoices found in database for anomaly detection.")
        return AnomalyReport(total_invoices=0)

    # Build parallel arrays
    ids = [d["invoice_id"] for d in details]
    totals_list = [float(d["total"]) for d in details]
    vendors = [str(d.get("vendor_name", "UNKNOWN")) for d in details]
    categories = [str(d.get("category_name", "other")) for d in details]
    dates = [str(d.get("invoice_date", "")) for d in details]

    totals_arr = np.array(totals_list, dtype=np.float64)

    # Track reasons per invoice index
    reasons_by_idx: dict[int, list[str]] = {}

    def _flag(idx: int, reason: str) -> None:
        """Add a reason string to a given invoice index."""
        reasons_by_idx.setdefault(idx, []).append(reason)

    # Global z-score
    try:
        z_outliers = detect_zscore_outliers(totals_arr, threshold=zscore_threshold)
        for idx in z_outliers:
            z = (totals_list[idx] - float(np.mean(totals_arr))) / max(float(np.std(totals_arr, ddof=0)), 1e-12)
            _flag(idx, f"Z-score {z:.2f} exceeds ±{zscore_threshold}")
    except (AnomalyError, ValueError) as exc:
        logger.warning("Z-score detection skipped: %s", exc)

    # Global IQR
    try:
        iqr_outliers = detect_iqr_outliers(totals_arr, multiplier=iqr_multiplier)
        q1 = float(np.percentile(totals_arr, 25))
        q3 = float(np.percentile(totals_arr, 75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        for idx in iqr_outliers:
            val = totals_list[idx]
            side = "above" if val > upper else "below"
            _flag(idx, f"IQR outlier: ${val:.2f} {side} fence [${lower:.2f}, ${upper:.2f}]")
    except (AnomalyError, ValueError) as exc:
        logger.warning("IQR detection skipped: %s", exc)

    # Per-category z-score
    cat_totals: dict[str, list[float]] = {}
    cat_indices: dict[str, list[int]] = {}
    for i, cat in enumerate(categories):
        cat_totals.setdefault(cat, []).append(totals_list[i])
        cat_indices.setdefault(cat, []).append(i)

    try:
        per_cat = detect_zscore_outliers_per_category(
            cat_totals, threshold=zscore_threshold, min_samples=min_samples
        )
        for cat, local_idxs in per_cat.items():
            for local_idx in local_idxs:
                global_idx = cat_indices[cat][local_idx]
                cat_arr = np.array(cat_totals[cat], dtype=np.float64)
                z = (totals_list[global_idx] - float(np.mean(cat_arr))) / max(float(np.std(cat_arr, ddof=0)), 1e-12)
                _flag(global_idx, f"Category '{cat}' z-score {z:.2f} exceeds ±{zscore_threshold}")
    except (AnomalyError, ValueError) as exc:
        logger.warning("Per-category z-score skipped: %s", exc)

    # Hypothesis test
    cat_test: CategoryTestResult | None = None
    try:
        cat_test = run_category_hypothesis_test(
            cat_totals, test=hypothesis_test, alpha=alpha, min_samples=min_samples
        )
    except (AnomalyError, ValueError) as exc:
        logger.warning("Hypothesis test skipped: %s", exc)

    # Build anomaly list
    anomalies: list[AnomalousInvoice] = []
    for idx, reason_list in sorted(reasons_by_idx.items()):
        anomalies.append(AnomalousInvoice(
            invoice_id=ids[idx],
            vendor_name=vendors[idx],
            category_name=categories[idx],
            invoice_date=dates[idx],
            total=totals_list[idx],
            reasons=tuple(reason_list),
        ))

    report = AnomalyReport(
        anomalies=anomalies,
        category_test=cat_test,
        total_invoices=len(details),
    )
    logger.info(
        "Anomaly detection complete: %d/%d flagged, test=%s",
        report.total_anomalies, report.total_invoices,
        cat_test.summary if cat_test else "skipped",
    )
    return report


# ---------------------------------------------------------------------------
# SQLite persistence
# ---------------------------------------------------------------------------

def persist_anomalies(
    db: DatabaseManager,
    report: AnomalyReport,
    clear_stale: bool = True,
) -> tuple[int, int]:
    """Sync anomaly flags and reasons into the SQLite invoices table.

    Args:
        db: Initialized DatabaseManager.
        report: AnomalyReport from run_anomaly_detection.
        clear_stale: If True, clear is_anomaly on invoices not in report.

    Returns:
        Tuple of (flagged_count, cleared_count).
    """
    if not isinstance(report, AnomalyReport):
        raise ValueError(f"report must be AnomalyReport, got {type(report).__name__}.")

    flagged_ids: set[int] = set()
    flagged = 0
    for anomaly in report.anomalies:
        try:
            updated = db.update_invoice(
                anomaly.invoice_id,
                is_anomaly=True,
                anomaly_reason=anomaly.reason_text,
            )
            if updated:
                flagged += 1
            flagged_ids.add(anomaly.invoice_id)
        except Exception as exc:
            logger.error("Failed to flag invoice %d: %s", anomaly.invoice_id, exc)

    cleared = 0
    if clear_stale:
        all_details = db.get_invoices_with_details()
        for inv in all_details:
            inv_id = inv["invoice_id"]
            if inv_id not in flagged_ids and inv.get("is_anomaly"):
                try:
                    if db.update_invoice(inv_id, is_anomaly=False, anomaly_reason=""):
                        cleared += 1
                except Exception as exc:
                    logger.error("Failed to clear anomaly on invoice %d: %s", inv_id, exc)

    logger.info("Persisted anomalies: %d flagged, %d cleared.", flagged, cleared)
    return flagged, cleared


# ---------------------------------------------------------------------------
# CLI and formatting
# ---------------------------------------------------------------------------

def format_anomaly_report(report: AnomalyReport) -> str:
    """Format an AnomalyReport as a human-readable text table.

    Args:
        report: AnomalyReport to format.

    Returns:
        Multi-line formatted string.
    """
    lines: list[str] = []
    sep = "=" * 100
    lines.append(sep)
    lines.append(f"Anomaly Detection Report ({report.total_anomalies}/{report.total_invoices} flagged)")
    lines.append(sep)

    if report.anomalies:
        hdr = f"{'ID':>6}  {'Vendor':<25}  {'Category':<12}  {'Date':<12}  {'Total':>10}  Reasons"
        lines.append(hdr)
        lines.append("-" * 100)
        for a in report.anomalies:
            lines.append(
                f"{a.invoice_id:>6}  {a.vendor_name[:25]:<25}  {a.category_name:<12}  "
                f"{a.invoice_date:<12}  ${a.total:>9.2f}  {a.reason_text}"
            )
    else:
        lines.append("No anomalous invoices detected.")

    lines.append("-" * 100)

    if report.category_test:
        ct = report.category_test
        lines.append(f"Hypothesis Test: {ct.summary}")
        lines.append(f"  Groups ({ct.n_groups}):")
        for cat, s in sorted(ct.group_stats.items()):
            lines.append(
                f"    {cat:<15} n={s['count']:>3.0f}  "
                f"mean=${s['mean']:>8.2f}  median=${s['median']:>8.2f}  "
                f"std=${s['std']:>8.2f}  range=[${s['min']:.2f}, ${s['max']:.2f}]"
            )
    else:
        lines.append("Hypothesis test: skipped (insufficient data).")

    lines.append(sep)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for anomaly detection.

    Args:
        argv: Optional command-line argument list.

    Returns:
        Exit code (0 for success).
    """
    parser = argparse.ArgumentParser(
        prog="analysis.anomalies",
        description="Detect spending anomalies in invoice data.",
    )
    parser.add_argument(
        "--db", type=str, default=str(DB_PATH),
        help="Path to SQLite database (default: data/invoices.db).",
    )
    parser.add_argument(
        "--persist", action="store_true",
        help="Update is_anomaly and anomaly_reason columns in SQLite.",
    )
    parser.add_argument(
        "--test", choices=["kruskal", "anova"], default=ANOMALY_DEFAULT_TEST,
        help=f"Hypothesis test to run (default: {ANOMALY_DEFAULT_TEST}).",
    )
    parser.add_argument(
        "--alpha", type=float, default=ANOMALY_HYPOTHESIS_ALPHA,
        help=f"Significance level (default: {ANOMALY_HYPOTHESIS_ALPHA}).",
    )
    parser.add_argument(
        "--zscore", type=float, default=ANOMALY_ZSCORE_THRESHOLD,
        help=f"Z-score threshold (default: {ANOMALY_ZSCORE_THRESHOLD}).",
    )
    parser.add_argument(
        "--iqr", type=float, default=ANOMALY_IQR_MULTIPLIER,
        help=f"IQR multiplier (default: {ANOMALY_IQR_MULTIPLIER}).",
    )
    args = parser.parse_args(argv)

    db_path = args.db.strip()
    if not db_path:
        logger.error("--db path must not be empty.")
        return 1
    if not Path(db_path).is_file():
        logger.error("Database file not found: %s", db_path)
        return 1

    db = DatabaseManager(db_path=db_path)
    report = run_anomaly_detection(
        db,
        zscore_threshold=args.zscore,
        iqr_multiplier=args.iqr,
        hypothesis_test=args.test,
        alpha=args.alpha,
    )

    sys.stdout.write(format_anomaly_report(report) + "\n")

    if args.persist:
        flagged, cleared = persist_anomalies(db, report)
        sys.stdout.write(f"Persisted: {flagged} flagged, {cleared} cleared.\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
