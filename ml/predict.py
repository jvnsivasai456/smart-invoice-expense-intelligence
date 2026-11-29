"""Inference utilities for trained TF-IDF + Logistic Regression expense classifier.

Loads a persisted ``joblib`` model bundle and exposes ``ExpenseClassifier`` plus
convenience prediction functions returning category labels, confidence scores,
and full per-class probability distributions.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import pickle
import re
import sys
from typing import Any

import joblib

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import (
    ML_CATEGORIES,
    ML_MIN_CONFIDENCE,
    ML_MODEL_PATH,
    get_logger,
)
from nlp.extract import ExtractedInvoice

logger = get_logger(__name__)

_MULTISPACE_RE = re.compile(r"\s+")
_CAMEL_LOWER_UPPER_RE = re.compile(r"([a-z])([A-Z])")
_CAMEL_UPPER_WORD_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_BOILERPLATE_LINE_RE = re.compile(
    r"(?i)^(?:"
    r"thank\s+you(?:\s+for\s+your\s+business)?|"
    r"[-=_*~]{3,}|"
    r"[(\[]?(?:item|1tem|desc(?:ription)?)\s+qty\s+amount|"
    r"(?:invoice|inv|receipt|order|ref|date|dated)\s*[:#]\s*.*|"
    r"(?:sub[\s\-]?total|sales\s+tax|tax|vat|gst|grand\s+total|total(?:\s+due)?|amount\s+due|balance\s+due)"
    r"(?=\s*(?:[:$€£₹¥]|\d+\.\d{2}|$)).*"
    r")$"
)


class ModelLoadError(Exception):
    """Raised when the trained ML model file is missing, unreadable, or corrupt."""


class PredictionError(Exception):
    """Raised when inference fails due to invalid model state or input."""


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Structured prediction returned by ``ExpenseClassifier``.

    Attributes:
        category: Predicted expense category label.
        confidence: Probability assigned to the predicted category in ``[0.0, 1.0]``.
        probabilities: Mapping of every known category label to its predicted probability.
        text: Normalized text representation fed into the classifier.
        is_low_confidence: True when ``confidence`` falls below ``min_confidence``.
    """

    category: str
    confidence: float
    probabilities: dict[str, float]
    text: str
    is_low_confidence: bool = False


def _validate_path_arg(value: Path | str, name: str) -> Path:
    """Validate that ``value`` is a non-empty ``Path`` or ``str``."""
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} must be a non-empty path string.")
        return Path(value)
    if isinstance(value, Path):
        if not str(value).strip():
            raise ValueError(f"{name} must be a non-empty Path.")
        return value
    raise ValueError(f"{name} must be Path or str, got {type(value).__name__}.")


def _validate_confidence_threshold(value: float) -> float:
    """Validate that a confidence threshold is a finite float in ``[0.0, 1.0]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"min_confidence must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"min_confidence must be between 0.0 and 1.0, got {value}.")
    return numeric


def _normalize_text_snippet(text: str) -> str:
    """Split merged CamelCase OCR tokens and collapse redundant whitespace."""
    expanded = _CAMEL_UPPER_WORD_RE.sub(r"\1 \2", text)
    expanded = _CAMEL_LOWER_UPPER_RE.sub(r"\1 \2", expanded)
    return _MULTISPACE_RE.sub(" ", expanded).strip()


def _strip_receipt_boilerplate(text: str) -> str:
    """Remove generic receipt footer/summary boilerplate lines before feature extraction."""
    kept_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if _BOILERPLATE_LINE_RE.match(stripped):
            continue
        kept_lines.append(stripped)
    return _normalize_text_snippet(" ".join(kept_lines))


def compose_expense_text(
    *,
    vendor: str | None = None,
    items: Sequence[str] | None = None,
    cleaned_text: str | None = None,
    raw_text: str | None = None,
) -> str:
    """Build a normalized feature string from structured receipt fields and text.

    Emphasizes vendor and line-item descriptions while also preserving non-boilerplate
    receipt body tokens so both full OCR receipts and short expense descriptions share
    a consistent representation.

    Args:
        vendor: Extracted or known vendor/merchant name.
        items: Sequence of line-item description strings.
        cleaned_text: Cleaned OCR text if available.
        raw_text: Raw receipt text fallback when ``cleaned_text`` is omitted.

    Returns:
        Normalized single-line text ready for TF-IDF vectorization, or empty string
        if no non-empty inputs were provided.

    Raises:
        ValueError: If any supplied argument has an invalid type.
    """
    parts: list[str] = []

    if vendor is not None:
        if not isinstance(vendor, str):
            raise ValueError(f"vendor must be a str or None, got {type(vendor).__name__}.")
        clean_vendor = _normalize_text_snippet(vendor)
        if clean_vendor:
            parts.append(clean_vendor)

    if items is not None:
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise ValueError("items must be a sequence of strings or None.")
        item_tokens: list[str] = []
        for idx, desc in enumerate(items):
            if not isinstance(desc, str):
                raise ValueError(
                    f"items[{idx}] must be a str, got {type(desc).__name__}."
                )
            clean_desc = _normalize_text_snippet(desc)
            if clean_desc:
                item_tokens.append(clean_desc)
        if item_tokens:
            parts.append(" ".join(item_tokens))

    if cleaned_text is not None and not isinstance(cleaned_text, str):
        raise ValueError(
            f"cleaned_text must be str or None, got {type(cleaned_text).__name__}."
        )
    if raw_text is not None and not isinstance(raw_text, str):
        raise ValueError(
            f"raw_text must be str or None, got {type(raw_text).__name__}."
        )

    body_source: str | None = None
    if cleaned_text is not None and cleaned_text.strip():
        body_source = cleaned_text
    elif raw_text is not None and raw_text.strip():
        body_source = raw_text

    if body_source is not None:
        clean_body = _strip_receipt_boilerplate(body_source)
        if clean_body:
            parts.append(clean_body)

    return _normalize_text_snippet(" ".join(parts))


class ExpenseClassifier:
    """Wrapper around a persisted scikit-learn expense classification pipeline."""

    def __init__(
        self,
        model_path: Path | str = ML_MODEL_PATH,
        *,
        min_confidence: float = ML_MIN_CONFIDENCE,
        auto_load: bool = True,
    ) -> None:
        """Initialize the expense classifier and optionally load the saved model.

        Args:
            model_path: Path to the ``joblib``-serialized model bundle.
            min_confidence: Threshold below which ``is_low_confidence`` is set to True.
            auto_load: Whether to immediately load the model from ``model_path``.

        Raises:
            ValueError: If ``model_path``, ``min_confidence``, or ``auto_load`` is invalid.
            ModelLoadError: If ``auto_load`` is True and loading fails.
        """
        if not isinstance(auto_load, bool):
            raise ValueError(f"auto_load must be a bool, got {type(auto_load).__name__}.")
        self.model_path: Path = _validate_path_arg(model_path, "model_path")
        self.min_confidence: float = _validate_confidence_threshold(min_confidence)
        self._pipeline: Any = None
        self._classes: tuple[str, ...] = ()
        self._metadata: dict[str, Any] = {}

        if auto_load:
            self.load()

    @property
    def is_loaded(self) -> bool:
        """Return True when a valid classification pipeline is loaded in memory."""
        return self._pipeline is not None

    @property
    def classes(self) -> tuple[str, ...]:
        """Return ordered class labels supported by the loaded model."""
        return self._classes

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a shallow copy of metadata stored with the trained model bundle."""
        return dict(self._metadata)

    def load(self, model_path: Path | str | None = None) -> None:
        """Load and validate a serialized model bundle from disk.

        Args:
            model_path: Optional override path to load instead of ``self.model_path``.

        Raises:
            ValueError: If ``model_path`` is empty or invalid.
            ModelLoadError: If the file does not exist, cannot be unpickled, or has
                an unexpected/corrupt structure.
        """
        target_path = (
            _validate_path_arg(model_path, "model_path")
            if model_path is not None
            else self.model_path
        )

        if not target_path.exists():
            raise ModelLoadError(f"Trained model file not found: {target_path}")
        if not target_path.is_file():
            raise ModelLoadError(f"Model path is not a file: {target_path}")

        try:
            payload = joblib.load(target_path)
        except (
            EOFError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            pickle.UnpicklingError,
        ) as exc:
            raise ModelLoadError(
                f"Failed to load model from '{target_path}': {exc}"
            ) from exc
        except Exception as exc:
            raise ModelLoadError(
                f"Corrupt or unreadable model artifact at '{target_path}': {exc}"
            ) from exc

        pipeline: Any
        metadata: dict[str, Any] = {}
        declared_classes: tuple[str, ...] = ()

        if isinstance(payload, dict):
            if "pipeline" not in payload:
                raise ModelLoadError(
                    f"Model bundle at '{target_path}' is missing required 'pipeline' key."
                )
            pipeline = payload["pipeline"]
            raw_classes = payload.get("classes")
            if raw_classes is not None:
                if not isinstance(raw_classes, (list, tuple)) or not raw_classes:
                    raise ModelLoadError(
                        f"Model bundle at '{target_path}' has invalid 'classes' entry."
                    )
                declared_classes = tuple(str(c) for c in raw_classes)
            metadata = {
                k: v for k, v in payload.items() if k not in {"pipeline", "classes"}
            }
        else:
            pipeline = payload

        if not (hasattr(pipeline, "predict") and callable(pipeline.predict)):
            raise ModelLoadError(
                f"Loaded artifact from '{target_path}' does not expose a callable predict()."
            )
        if not (hasattr(pipeline, "predict_proba") and callable(pipeline.predict_proba)):
            raise ModelLoadError(
                f"Loaded artifact from '{target_path}' does not expose predict_proba()."
            )

        pipeline_classes = getattr(pipeline, "classes_", None)
        if pipeline_classes is None or len(pipeline_classes) == 0:
            raise ModelLoadError(
                f"Loaded pipeline from '{target_path}' is not fitted (missing classes_)."
            )

        resolved_classes = tuple(str(c) for c in pipeline_classes)
        if len(set(resolved_classes)) != len(resolved_classes):
            raise ModelLoadError(
                f"Loaded pipeline from '{target_path}' contains duplicate class labels: {resolved_classes}."
            )
        if declared_classes and (
            len(declared_classes) != len(resolved_classes)
            or set(declared_classes) != set(resolved_classes)
        ):
            raise ModelLoadError(
                f"Model bundle classes {declared_classes} do not match pipeline classes {resolved_classes}."
            )

        self.model_path = target_path
        self._pipeline = pipeline
        self._classes = resolved_classes
        self._metadata = metadata
        logger.debug(
            "Loaded expense classifier from '%s' with classes=%s",
            target_path,
            resolved_classes,
        )

    def _ensure_loaded(self) -> None:
        """Ensure the classifier pipeline has been loaded before inference."""
        if self._pipeline is None:
            raise ModelLoadError(
                "Classifier model is not loaded. Call load() with a valid model file first."
            )

    def _build_result(self, text: str, prob_row: Any) -> PredictionResult:
        """Convert a probability vector into a ``PredictionResult``."""
        probs_list = [float(p) for p in prob_row]
        if len(probs_list) != len(self._classes):
            raise PredictionError(
                f"Probability vector length {len(probs_list)} does not match "
                f"{len(self._classes)} classes."
            )
        if any(not math.isfinite(p) or p < 0.0 for p in probs_list) or sum(probs_list) <= 0.0:
            raise PredictionError(
                f"Model produced invalid probability distribution: {probs_list!r}."
            )
        prob_map = {
            label: round(prob, 6)
            for label, prob in zip(self._classes, probs_list, strict=True)
        }
        best_idx = max(range(len(probs_list)), key=lambda i: probs_list[i])
        best_label = self._classes[best_idx]
        confidence = float(probs_list[best_idx])
        return PredictionResult(
            category=best_label,
            confidence=round(confidence, 6),
            probabilities=prob_map,
            text=text,
            is_low_confidence=confidence < self.min_confidence,
        )

    def predict_text(self, text: str) -> PredictionResult:
        """Predict expense category and class probabilities for a raw text string.

        Args:
            text: Expense description or receipt text.

        Returns:
            ``PredictionResult`` containing category, confidence, and probabilities.

        Raises:
            ModelLoadError: If no model is currently loaded.
            ValueError: If ``text`` is not a non-empty string.
            PredictionError: If model inference fails unexpectedly.
        """
        self._ensure_loaded()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        normalized = _normalize_text_snippet(text)
        try:
            prob_matrix = self._pipeline.predict_proba([normalized])
        except Exception as exc:
            raise PredictionError(f"Model prediction failed: {exc}") from exc

        return self._build_result(normalized, prob_matrix[0])

    def predict_batch(self, texts: Sequence[str]) -> list[PredictionResult]:
        """Predict expense categories for a sequence of non-empty text strings.

        Args:
            texts: Non-empty sequence of expense descriptions or receipt texts.

        Returns:
            List of ``PredictionResult`` items aligned with ``texts``.

        Raises:
            ModelLoadError: If no model is currently loaded.
            ValueError: If ``texts`` is empty or contains non-string/empty entries.
            PredictionError: If batch inference fails.
        """
        self._ensure_loaded()
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence) or len(texts) == 0:
            raise ValueError("texts must be a non-empty sequence of strings.")

        normalized_list: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"texts[{idx}] must be a non-empty string.")
            normalized_list.append(_normalize_text_snippet(item))

        try:
            prob_matrix = self._pipeline.predict_proba(normalized_list)
        except Exception as exc:
            raise PredictionError(f"Batch prediction failed: {exc}") from exc

        return [
            self._build_result(norm_text, prob_row)
            for norm_text, prob_row in zip(normalized_list, prob_matrix, strict=True)
        ]

    def predict_invoice(self, extracted: ExtractedInvoice) -> PredictionResult:
        """Predict expense category for an ``ExtractedInvoice`` instance.

        If ``extracted`` contains no non-empty text fields at all, returns a
        low-confidence fallback ``PredictionResult`` for ``'other'`` rather than
        raising so downstream pipelines remain resilient.

        Args:
            extracted: Structured invoice fields from ``nlp.extract``.

        Returns:
            ``PredictionResult`` with predicted category and probabilities.

        Raises:
            ModelLoadError: If no model is currently loaded.
            ValueError: If ``extracted`` is not an ``ExtractedInvoice`` instance.
            PredictionError: If model inference fails.
        """
        self._ensure_loaded()
        if not isinstance(extracted, ExtractedInvoice):
            raise ValueError(
                f"extracted must be an ExtractedInvoice, got {type(extracted).__name__}."
            )

        composed = compose_expense_text(
            vendor=extracted.vendor,
            items=[item.description for item in extracted.items],
            cleaned_text=extracted.cleaned_text,
            raw_text=extracted.raw_text,
        )
        if not composed:
            classes = self._classes or ML_CATEGORIES
            fallback_probs = {
                label: (1.0 if label == "other" else 0.0) for label in classes
            }
            fallback_cat = "other" if "other" in fallback_probs else classes[0]
            return PredictionResult(
                category=fallback_cat,
                confidence=0.0,
                probabilities=fallback_probs,
                text="",
                is_low_confidence=True,
            )

        return self.predict_text(composed)

    def __call__(self, extracted: ExtractedInvoice) -> str:
        """Callable adapter returning only the predicted category label."""
        return self.predict_invoice(extracted).category


def load_classifier(
    model_path: Path | str = ML_MODEL_PATH,
    *,
    min_confidence: float = ML_MIN_CONFIDENCE,
) -> ExpenseClassifier:
    """Load and return a ready-to-use ``ExpenseClassifier`` instance."""
    return ExpenseClassifier(model_path=model_path, min_confidence=min_confidence, auto_load=True)


def predict_expense(
    text: str,
    *,
    model_path: Path | str = ML_MODEL_PATH,
    min_confidence: float = ML_MIN_CONFIDENCE,
    classifier: ExpenseClassifier | None = None,
) -> PredictionResult:
    """Convenience function to classify a single expense text string."""
    if classifier is not None and not isinstance(classifier, ExpenseClassifier):
        raise ValueError(
            f"classifier must be an ExpenseClassifier or None, got {type(classifier).__name__}."
        )
    active = (
        classifier
        if classifier is not None
        else load_classifier(model_path=model_path, min_confidence=min_confidence)
    )
    return active.predict_text(text)


def predict_invoice_category(
    extracted: ExtractedInvoice,
    *,
    model_path: Path | str = ML_MODEL_PATH,
    min_confidence: float = ML_MIN_CONFIDENCE,
    classifier: ExpenseClassifier | None = None,
) -> PredictionResult:
    """Convenience function to classify an ``ExtractedInvoice`` instance."""
    if classifier is not None and not isinstance(classifier, ExpenseClassifier):
        raise ValueError(
            f"classifier must be an ExpenseClassifier or None, got {type(classifier).__name__}."
        )
    active = (
        classifier
        if classifier is not None
        else load_classifier(model_path=model_path, min_confidence=min_confidence)
    )
    return active.predict_invoice(extracted)


def _format_predictions_table(results: Sequence[PredictionResult]) -> str:
    """Format one or more prediction results as a readable CLI summary table."""
    lines = [
        "ML Expense Classification Inference",
        "=" * 92,
        f"{'Predicted':<12} {'Conf%':>7} {'LowConf':<8} {'Top Probabilities':<34} {'Input'}",
        "-" * 92,
    ]
    for res in results:
        top_probs = sorted(res.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
        prob_str = ", ".join(f"{cat}:{prob:.2f}" for cat, prob in top_probs)
        snippet = res.text if len(res.text) <= 36 else f"{res.text[:33]}..."
        lines.append(
            f"{res.category:<12} {res.confidence * 100:6.2f}% "
            f"{str(res.is_low_confidence):<8} {prob_str:<34} {snippet}"
        )
    lines.append("=" * 92)
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``python -m ml.predict``."""
    parser = argparse.ArgumentParser(
        description="Predict expense categories using the trained TF-IDF + Logistic Regression model."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ML_MODEL_PATH,
        help="Path to the trained joblib model file.",
    )
    parser.add_argument(
        "--text",
        action="append",
        dest="texts",
        default=None,
        help="Expense description or receipt text to classify (repeatable).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=ML_MIN_CONFIDENCE,
        help="Low-confidence threshold in [0.0, 1.0].",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit predictions as formatted JSON instead of a text table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to run expense category inference."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    sample_texts = args.texts or [
        "Peets Coffee iced oat latte and croissant breakfast",
        "Southwest Airlines roundtrip flight boarding pass and hotel stay",
        "Logitech ergonomic keyboard and laser toner cartridge for office",
        "Verizon Business monthly fiber internet and wireless data plan",
        "DHL Express courier parcel shipping label and packing tape",
    ]

    try:
        classifier = load_classifier(
            model_path=args.model,
            min_confidence=args.min_confidence,
        )
        results = classifier.predict_batch(sample_texts)
    except (ValueError, ModelLoadError, PredictionError) as exc:
        logger.error("Inference failed: %s", exc)
        return 1

    if args.as_json:
        payload = [
            {
                "category": res.category,
                "confidence": res.confidence,
                "is_low_confidence": res.is_low_confidence,
                "probabilities": res.probabilities,
                "text": res.text,
            }
            for res in results
        ]
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stdout.write(_format_predictions_table(results) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
