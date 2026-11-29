"""Machine learning expense classification training and inference modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ml.predict import (
        ExpenseClassifier,
        ModelLoadError,
        PredictionError,
        PredictionResult,
        compose_expense_text,
        load_classifier,
        predict_expense,
        predict_invoice_category,
    )
    from ml.train import (
        ClassMetrics,
        ExpenseSample,
        MLTrainingError,
        TrainingReport,
        build_pipeline,
        build_synthetic_dataset,
        evaluate_on_ground_truth_labels,
        format_training_report,
        load_external_dataset,
        train_and_evaluate,
    )

_PREDICT_EXPORTS: frozenset[str] = frozenset(
    {
        "ExpenseClassifier",
        "ModelLoadError",
        "PredictionError",
        "PredictionResult",
        "compose_expense_text",
        "load_classifier",
        "predict_expense",
        "predict_invoice_category",
    }
)

_TRAIN_EXPORTS: frozenset[str] = frozenset(
    {
        "ClassMetrics",
        "ExpenseSample",
        "MLTrainingError",
        "TrainingReport",
        "build_pipeline",
        "build_synthetic_dataset",
        "evaluate_on_ground_truth_labels",
        "format_training_report",
        "load_external_dataset",
        "train_and_evaluate",
    }
)

__all__ = sorted(_PREDICT_EXPORTS | _TRAIN_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily expose ML submodules to avoid eager import warnings with ``python -m``."""
    if name in _PREDICT_EXPORTS:
        from ml import predict

        return getattr(predict, name)
    if name in _TRAIN_EXPORTS:
        from ml import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
