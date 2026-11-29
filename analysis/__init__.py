"""Exploratory data analysis and statistical anomaly detection modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from analysis.eda import (
        CleaningReport,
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
        plot_spend_by_category,
        plot_spend_by_month,
        plot_spend_by_vendor,
        run_eda,
    )

_EDA_EXPORTS: frozenset[str] = frozenset(
    {
        "CleaningReport",
        "CleaningResult",
        "EDAError",
        "EDAReport",
        "aggregate_spend_by_category",
        "aggregate_spend_by_month",
        "aggregate_spend_by_vendor",
        "clean_expenses",
        "clean_expenses_with_report",
        "compute_summary_stats",
        "export_expenses_csv",
        "format_eda_summary",
        "generate_all_charts",
        "load_expenses",
        "load_expenses_from_csv",
        "load_expenses_from_db",
        "plot_spend_by_category",
        "plot_spend_by_month",
        "plot_spend_by_vendor",
        "run_eda",
    }
)

__all__ = sorted(_EDA_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily expose analysis submodules to avoid eager module import warnings."""
    if name in _EDA_EXPORTS:
        from analysis import eda

        return getattr(eda, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
