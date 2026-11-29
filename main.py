"""End-to-end invoice processing pipeline and CLI entrypoint.

Connects image loading, OpenCV preprocessing + Tesseract OCR (``vision.ocr.OCREngine``),
NLTK text cleaning and structured field extraction (``nlp.extract.extract_invoice_fields``),
ML expense classification (``ml.predict.ExpenseClassifier`` with rule-based fallback),
and SQLite persistence (``db.database.DatabaseManager``).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import (
    BASE_DIR,
    DB_PATH,
    DEFAULT_CURRENCY,
    IMAGES_DIR,
    LOG_LEVEL,
    ML_MODEL_PATH,
    SUPPORTED_IMAGE_SUFFIXES,
    get_logger,
)
from db.database import DatabaseError, DatabaseManager, Invoice, InvoiceItem
from ml.predict import ExpenseClassifier, ModelLoadError, PredictionError
from nlp.extract import ExtractedInvoice, ExtractionError, extract_invoice_fields
from vision.ocr import OCREngine, OCRError, OCRResult
from vision.preprocess import PreprocessingError

logger = get_logger(__name__)

_SUPPORTED_PREPROCESS_STAGES: frozenset[str] = frozenset({"deskewed", "thresholded"})

_CATEGORY_KEYWORD_RULES: dict[str, tuple[tuple[str, int], ...]] = {
    "other": (
        ("fedex", 3),
        ("ups store", 3),
        ("ups", 2),
        ("usps", 2),
        ("dhl", 2),
        ("parcel", 3),
        ("shipping", 3),
        ("freight", 3),
        ("courier", 3),
        ("packing", 2),
        ("bubble wrap", 2),
        ("hardware", 3),
        ("tool organizer", 3),
        ("tool", 2),
        ("tools", 2),
        ("tape", 1),
    ),
    "utilities": (
        ("electric", 3),
        ("electricity", 3),
        ("electric bill", 4),
        ("pg&e", 3),
        ("power", 2),
        ("water", 3),
        ("water bill", 4),
        ("sewer", 3),
        ("utility", 3),
        ("utilities", 3),
        ("internet", 3),
        ("fiber", 2),
        ("broadband", 2),
        ("comcast", 3),
        ("xfinity", 3),
        ("wireless", 3),
        ("telecom", 3),
        ("at&t", 3),
        ("verizon", 3),
        ("t-mobile", 3),
        ("modem", 2),
        ("data plan", 3),
        ("grid", 2),
    ),
    "travel": (
        ("uber", 3),
        ("lyft", 3),
        ("taxi", 3),
        ("taxis", 3),
        ("airport", 3),
        ("flight", 3),
        ("flights", 3),
        ("airline", 3),
        ("airlines", 3),
        ("air lines", 3),
        ("boarding pass", 3),
        ("delta", 2),
        ("hotel", 3),
        ("hotels", 3),
        ("marriott", 3),
        ("hilton", 3),
        ("hyatt", 3),
        ("room night", 3),
        ("valet", 2),
        ("parking", 2),
        ("amtrak", 3),
        ("rail", 3),
        ("train", 2),
        ("coach ticket", 3),
        ("fuel", 3),
        ("gasoline", 3),
        ("unleaded", 3),
        ("shell", 2),
        ("chevron", 3),
        ("exxon", 3),
        ("hertz", 3),
        ("avis", 3),
        ("rental car", 3),
        ("car wash", 2),
        ("ride", 2),
    ),
    "food": (
        ("uber eats", 6),
        ("doordash", 4),
        ("grubhub", 4),
        ("coffee", 3),
        ("cafe", 3),
        ("caffe", 3),
        ("starbucks", 3),
        ("dunkin", 3),
        ("blue bottle", 3),
        ("latte", 3),
        ("espresso", 3),
        ("croissant", 3),
        ("bakery", 3),
        ("bakeries", 3),
        ("bread", 3),
        ("panera", 3),
        ("grill", 3),
        ("chipotle", 3),
        ("restaurant", 3),
        ("restaurants", 3),
        ("dining", 3),
        ("sandwich", 3),
        ("soup", 3),
        ("bowl", 2),
        ("grocery", 3),
        ("groceries", 3),
        ("whole foods", 3),
        ("organic", 2),
        ("apples", 2),
        ("tart", 2),
        ("guac", 2),
        ("meal", 2),
        ("meals", 2),
    ),
    "office": (
        ("staples", 3),
        ("office depot", 3),
        ("amazon business", 3),
        ("best buy", 3),
        ("copy paper", 3),
        ("paper", 2),
        ("pen", 3),
        ("pens", 3),
        ("binder", 3),
        ("binders", 3),
        ("toner", 3),
        ("cartridge", 3),
        ("sticky notes", 3),
        ("keyboard", 3),
        ("keyboards", 3),
        ("mouse", 3),
        ("monitor", 3),
        ("monitors", 3),
        ("usb-c", 3),
        ("usb", 2),
        ("adobe", 3),
        ("creative cloud", 3),
        ("software", 3),
        ("stationery", 3),
        ("office", 1),
    ),
}

_COMPILED_CATEGORY_PATTERNS: dict[str, tuple[tuple[re.Pattern[str], int], ...]] = {
    category: tuple(
        (re.compile(rf"\b{re.escape(keyword)}\b", re.IGNORECASE), weight)
        for keyword, weight in rules
    )
    for category, rules in _CATEGORY_KEYWORD_RULES.items()
}


class PipelineError(Exception):
    """Raised for invalid pipeline configuration or unrecoverable batch-level errors."""


@dataclass(slots=True)
class PipelineItemResult:
    """Outcome record for processing a single receipt/invoice image."""

    image_path: str
    success: bool
    invoice_id: int | None = None
    vendor: str | None = None
    category: str | None = None
    invoice_date: str | None = None
    invoice_number: str | None = None
    total: float | None = None
    ocr_confidence: float | None = None
    item_count: int = 0
    error: str | None = None


@dataclass(slots=True)
class PipelineSummary:
    """Aggregate execution summary across one or more processed receipt images."""

    input_path: str
    total_files: int
    succeeded: int
    failed: int
    results: list[PipelineItemResult] = field(default_factory=list)

    @property
    def inserted_ids(self) -> list[int]:
        """Return database IDs for all successfully persisted invoices."""
        return [
            item.invoice_id
            for item in self.results
            if item.success and item.invoice_id is not None
        ]

    @property
    def failed_items(self) -> list[PipelineItemResult]:
        """Return result entries for images that failed processing."""
        return [item for item in self.results if not item.success]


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


def _format_stored_image_path(image_path: Path) -> str:
    """Convert an image path to a BASE_DIR-relative POSIX path when inside the repo."""
    try:
        resolved = image_path.resolve()
        base_resolved = BASE_DIR.resolve()
        if resolved.is_relative_to(base_resolved):
            return resolved.relative_to(base_resolved).as_posix()
    except OSError:
        pass
    return str(image_path)


def infer_category(extracted: ExtractedInvoice) -> str:
    """Infer an expense category from extracted receipt text using rule-based keywords.

    Serves as a deterministic fallback classifier until the Phase 7 ML model is
    integrated. Evaluates weighted keyword matches across the vendor name, line
    item descriptions, and cleaned transcript.

    Args:
        extracted: Structured invoice fields produced by ``extract_invoice_fields``.

    Returns:
        Inferred category name from ``('food', 'travel', 'office', 'utilities', 'other')``.

    Raises:
        ValueError: If ``extracted`` is not an ``ExtractedInvoice`` instance.
    """
    if not isinstance(extracted, ExtractedInvoice):
        raise ValueError(
            f"extracted must be an ExtractedInvoice, got {type(extracted).__name__}."
        )

    item_text = " ".join(item.description for item in extracted.items)
    combined_parts = [
        extracted.vendor or "",
        item_text,
        extracted.cleaned_text or extracted.raw_text or "",
    ]
    searchable = " \n ".join(part for part in combined_parts if part).strip()
    if not searchable:
        return "other"

    scores: dict[str, int] = {category: 0 for category in _COMPILED_CATEGORY_PATTERNS}
    for category, compiled_rules in _COMPILED_CATEGORY_PATTERNS.items():
        score = 0
        for pattern, weight in compiled_rules:
            if pattern.search(searchable):
                score += weight
        scores[category] = score

    best_category = "other"
    best_score = scores.get("other", 0)
    for category in ("food", "travel", "utilities", "office"):
        if scores[category] > best_score:
            best_score = scores[category]
            best_category = category

    return best_category if best_score > 0 else "other"


def _validate_extracted_for_persistence(extracted: ExtractedInvoice) -> list[str]:
    """Return a list of missing required fields needed before SQLite persistence."""
    missing: list[str] = []
    if not extracted.vendor or not extracted.vendor.strip():
        missing.append("vendor")
    if not extracted.invoice_date or not extracted.invoice_date.strip():
        missing.append("invoice_date")
    if extracted.total is None:
        missing.append("total")
    return missing


def _build_invoice_items(extracted: ExtractedInvoice) -> list[InvoiceItem]:
    """Convert extracted line items into validated database ``InvoiceItem`` objects."""
    return [
        InvoiceItem(
            description=item.description,
            quantity=item.quantity,
            unit_price=item.unit_price,
            line_total=item.line_total,
        )
        for item in extracted.items
    ]


class InvoicePipeline:
    """End-to-end receipt processing pipeline from image file to SQLite persistence."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager | None = None,
        db_path: Path | str = DB_PATH,
        ocr_engine: OCREngine | None = None,
        preprocess: bool = True,
        preprocess_stage: str | None = None,
        category_classifier: Callable[[ExtractedInvoice], str] | None = None,
        model_path: Path | str = ML_MODEL_PATH,
        auto_initialize_db: bool = True,
    ) -> None:
        """Configure pipeline components and ensure the target SQLite database is ready.

        Args:
            db_manager: Optional preconfigured ``DatabaseManager`` instance.
            db_path: SQLite database path used when ``db_manager`` is omitted.
            ocr_engine: Optional preconfigured ``OCREngine`` instance.
            preprocess: Whether to apply OpenCV preprocessing prior to Tesseract OCR.
            preprocess_stage: Optional preprocessing output stage (``'deskewed'`` or
                ``'thresholded'``).
            category_classifier: Optional callable mapping ``ExtractedInvoice`` to a
                category name; when omitted, attempts to load the trained ML model from
                ``model_path`` and falls back gracefully to rule-based ``infer_category``.
            model_path: Path to the trained ``joblib`` ML classifier bundle.
            auto_initialize_db: Whether to initialize schema and default categories
                upon pipeline construction.

        Raises:
            ValueError: If flags or component arguments have invalid types/values.
            PipelineError: If database initialization fails.
        """
        if not isinstance(preprocess, bool):
            raise ValueError(f"preprocess must be a bool, got {type(preprocess).__name__}.")
        if not isinstance(auto_initialize_db, bool):
            raise ValueError(
                f"auto_initialize_db must be a bool, got {type(auto_initialize_db).__name__}."
            )

        normalized_stage: str | None = None
        if preprocess_stage is not None:
            if not isinstance(preprocess_stage, str):
                raise ValueError("preprocess_stage must be a string or None.")
            normalized_stage = preprocess_stage.strip().lower()
            if normalized_stage not in _SUPPORTED_PREPROCESS_STAGES:
                raise ValueError(
                    f"preprocess_stage must be one of {sorted(_SUPPORTED_PREPROCESS_STAGES)}, "
                    f"got {preprocess_stage!r}."
                )

        if db_manager is not None and not isinstance(db_manager, DatabaseManager):
            raise ValueError(
                f"db_manager must be a DatabaseManager, got {type(db_manager).__name__}."
            )
        if ocr_engine is not None and not isinstance(ocr_engine, OCREngine):
            raise ValueError(
                f"ocr_engine must be an OCREngine, got {type(ocr_engine).__name__}."
            )
        if category_classifier is not None and not callable(category_classifier):
            raise ValueError("category_classifier must be callable.")
        resolved_model_path = _validate_path_arg(model_path, "model_path")

        self.db_manager: DatabaseManager = (
            db_manager if db_manager is not None else DatabaseManager(db_path=db_path)
        )
        self.ocr_engine: OCREngine = ocr_engine if ocr_engine is not None else OCREngine()
        self.preprocess: bool = preprocess
        self.preprocess_stage: str | None = normalized_stage
        self.model_path: Path = resolved_model_path
        self.ml_classifier: ExpenseClassifier | None = None

        if category_classifier is not None:
            self.category_classifier: Callable[[ExtractedInvoice], str] = category_classifier
            self.classifier_mode: str = "custom"
        else:
            try:
                ml_clf = ExpenseClassifier(model_path=resolved_model_path, auto_load=True)
            except ModelLoadError as exc:
                logger.warning(
                    "ML expense classifier unavailable at '%s' (%s); falling back to rule-based infer_category.",
                    resolved_model_path,
                    exc,
                )
                self.category_classifier = infer_category
                self.classifier_mode = "rule_fallback"
            else:
                self.ml_classifier = ml_clf
                self.category_classifier = ml_clf
                self.classifier_mode = "ml"
                logger.info("Using ML expense classifier from '%s'.", resolved_model_path)

        if auto_initialize_db:
            try:
                self.db_manager.initialize(seed_categories=True)
            except (FileNotFoundError, DatabaseError, OSError) as exc:
                raise PipelineError(f"Failed to initialize database: {exc}") from exc

    def process_image(self, image_path: Path | str) -> PipelineItemResult:
        """Run OCR, field extraction, category inference, and DB insert for one image.

        Never aborts on per-image runtime/data failures (missing file, corrupt image,
        OCR failure, unextractable required fields, or DB constraint error); instead logs
        the failure and returns a ``PipelineItemResult`` with ``success=False``.

        Args:
            image_path: Path to the receipt/invoice image file.

        Returns:
            ``PipelineItemResult`` describing the outcome and persisted ID on success.

        Raises:
            ValueError: If ``image_path`` is empty or not a ``Path``/``str``.
        """
        path = _validate_path_arg(image_path, "image_path")
        path_str = str(path)

        if not path.is_file():
            msg = f"Image file not found: {path}"
            logger.error(msg)
            return PipelineItemResult(image_path=path_str, success=False, error=msg)

        ocr_result: OCRResult | None = None
        extracted: ExtractedInvoice | None = None

        try:
            ocr_result = self.ocr_engine.recognize_file(
                path,
                preprocess=self.preprocess,
                preprocess_stage=self.preprocess_stage,
            )
            if ocr_result.is_low_confidence:
                logger.warning(
                    "Low OCR confidence (%.2f%%) for '%s'.",
                    ocr_result.confidence,
                    path.name,
                )

            if not ocr_result.text.strip():
                msg = "OCR produced empty text."
                logger.error("Skipping '%s': %s", path.name, msg)
                return PipelineItemResult(
                    image_path=path_str,
                    success=False,
                    ocr_confidence=ocr_result.confidence,
                    error=msg,
                )

            extracted = extract_invoice_fields(ocr_result.text)
            missing_fields = _validate_extracted_for_persistence(extracted)
            if missing_fields:
                msg = f"Missing required extracted field(s): {', '.join(missing_fields)}."
                logger.error("Skipping '%s': %s", path.name, msg)
                return PipelineItemResult(
                    image_path=path_str,
                    success=False,
                    vendor=extracted.vendor,
                    invoice_date=extracted.invoice_date,
                    invoice_number=extracted.invoice_number,
                    total=extracted.total,
                    ocr_confidence=ocr_result.confidence,
                    item_count=len(extracted.items),
                    error=msg,
                )

            if (
                self.classifier_mode == "ml"
                and self.ml_classifier is not None
                and self.category_classifier is self.ml_classifier
            ):
                pred_res = self.ml_classifier.predict_invoice(extracted)
                if pred_res.is_low_confidence:
                    logger.warning(
                        "Low ML category confidence (%.2f%% -> '%s') for '%s'.",
                        pred_res.confidence * 100.0,
                        pred_res.category,
                        path.name,
                    )
                inferred_cat = pred_res.category
            else:
                inferred_cat = self.category_classifier(extracted)
            category_name = (
                inferred_cat.strip().lower()
                if isinstance(inferred_cat, str) and inferred_cat.strip()
                else "other"
            )

            assert extracted.vendor is not None
            assert extracted.invoice_date is not None
            assert extracted.total is not None

            items = _build_invoice_items(extracted)

            # Validate Invoice domain fields before touching SQLite so validation errors
            # cannot leave orphan vendor or category records behind.
            invoice = Invoice(
                vendor_id=1,
                category_id=1,
                invoice_number=extracted.invoice_number,
                invoice_date=extracted.invoice_date,
                subtotal=extracted.subtotal,
                tax=extracted.tax if extracted.tax is not None else 0.0,
                total=extracted.total,
                currency=extracted.currency or DEFAULT_CURRENCY,
                image_path=_format_stored_image_path(path),
                raw_text=extracted.raw_text,
                ocr_confidence=ocr_result.confidence,
                items=items,
            )

            vendor_rec = self.db_manager.get_or_create_vendor(
                extracted.vendor, category_hint=category_name
            )
            category_rec = self.db_manager.get_or_create_category(category_name)
            if vendor_rec.id is None or category_rec.id is None:
                raise DatabaseError("Resolved vendor or category record is missing an ID.")

            invoice.vendor_id = vendor_rec.id
            invoice.category_id = category_rec.id
            invoice_id = self.db_manager.create_invoice(invoice)

            logger.info(
                "Persisted invoice_id=%d file='%s' vendor='%s' category='%s' date=%s total=%.2f items=%d conf=%.1f%%",
                invoice_id,
                path.name,
                vendor_rec.name,
                category_rec.name,
                invoice.invoice_date,
                invoice.total,
                len(items),
                ocr_result.confidence,
            )
            return PipelineItemResult(
                image_path=path_str,
                success=True,
                invoice_id=invoice_id,
                vendor=vendor_rec.name,
                category=category_rec.name,
                invoice_date=invoice.invoice_date,
                invoice_number=invoice.invoice_number,
                total=invoice.total,
                ocr_confidence=ocr_result.confidence,
                item_count=len(items),
            )
        except (
            FileNotFoundError,
            PreprocessingError,
            OCRError,
            ExtractionError,
            PredictionError,
            DatabaseError,
            ValueError,
            OSError,
            RuntimeError,
        ) as exc:
            msg = str(exc) or type(exc).__name__
            logger.error("Failed processing '%s': %s", path.name, msg)
            return PipelineItemResult(
                image_path=path_str,
                success=False,
                vendor=extracted.vendor if extracted else None,
                invoice_date=extracted.invoice_date if extracted else None,
                invoice_number=extracted.invoice_number if extracted else None,
                total=extracted.total if extracted else None,
                ocr_confidence=ocr_result.confidence if ocr_result else None,
                item_count=len(extracted.items) if extracted else 0,
                error=msg,
            )
        except Exception as exc:
            msg = f"Unexpected {type(exc).__name__}: {exc}"
            logger.exception("Unexpected failure processing '%s'", path.name)
            return PipelineItemResult(
                image_path=path_str,
                success=False,
                vendor=extracted.vendor if extracted else None,
                invoice_date=extracted.invoice_date if extracted else None,
                invoice_number=extracted.invoice_number if extracted else None,
                total=extracted.total if extracted else None,
                ocr_confidence=ocr_result.confidence if ocr_result else None,
                item_count=len(extracted.items) if extracted else 0,
                error=msg,
            )

    def process_directory(
        self,
        input_dir: Path | str,
        *,
        recursive: bool = False,
        limit: int | None = None,
    ) -> PipelineSummary:
        """Process all supported receipt images in a directory with per-file isolation.

        Args:
            input_dir: Directory containing receipt image files.
            recursive: Whether to search subdirectories recursively.
            limit: Optional maximum number of images to process (must be >= 1).

        Returns:
            ``PipelineSummary`` with counts and per-image ``PipelineItemResult`` items.

        Raises:
            ValueError: If arguments are invalid.
            FileNotFoundError: If ``input_dir`` does not exist or is not a directory.
        """
        dir_path = _validate_path_arg(input_dir, "input_dir")
        if not isinstance(recursive, bool):
            raise ValueError(f"recursive must be a bool, got {type(recursive).__name__}.")
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError(f"limit must be an integer >= 1, got {limit!r}.")
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Input directory not found: {dir_path}")

        iterator = dir_path.rglob("*") if recursive else dir_path.iterdir()
        suffix_set = {s.lower() for s in SUPPORTED_IMAGE_SUFFIXES}
        image_paths = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in suffix_set
        )
        if limit is not None:
            image_paths = image_paths[:limit]

        if not image_paths:
            logger.warning("No supported image files found in '%s'.", dir_path)
            return PipelineSummary(
                input_path=str(dir_path),
                total_files=0,
                succeeded=0,
                failed=0,
                results=[],
            )

        results: list[PipelineItemResult] = []
        succeeded = 0
        failed = 0
        for img_path in image_paths:
            item_res = self.process_image(img_path)
            results.append(item_res)
            if item_res.success:
                succeeded += 1
            else:
                failed += 1

        logger.info(
            "Batch complete for '%s': total=%d succeeded=%d failed=%d",
            dir_path,
            len(image_paths),
            succeeded,
            failed,
        )
        return PipelineSummary(
            input_path=str(dir_path),
            total_files=len(image_paths),
            succeeded=succeeded,
            failed=failed,
            results=results,
        )

    def process_path(
        self,
        input_path: Path | str,
        *,
        recursive: bool = False,
        limit: int | None = None,
    ) -> PipelineSummary:
        """Process either a single image file or a directory of images.

        Args:
            input_path: Path to an image file or directory.
            recursive: Scan subdirectories when ``input_path`` is a directory.
            limit: Optional maximum number of images when ``input_path`` is a directory.

        Returns:
            ``PipelineSummary`` containing one or more ``PipelineItemResult`` records.

        Raises:
            FileNotFoundError: If ``input_path`` does not exist.
            ValueError: If arguments are invalid.
        """
        path = _validate_path_arg(input_path, "input_path")
        if path.is_dir():
            return self.process_directory(path, recursive=recursive, limit=limit)
        if path.is_file():
            result = self.process_image(path)
            return PipelineSummary(
                input_path=str(path),
                total_files=1,
                succeeded=1 if result.success else 0,
                failed=0 if result.success else 1,
                results=[result],
            )
        raise FileNotFoundError(f"Input path not found: {path}")


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the invoice processing pipeline."""
    parser = argparse.ArgumentParser(
        description="Run Smart Invoice & Expense Intelligence pipeline on receipt images."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(IMAGES_DIR),
        help="Path to a receipt image file or directory of images (default: data/images).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(DB_PATH),
        help="Path to SQLite database file (default: data/invoices.db).",
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Disable OpenCV preprocessing before running Tesseract OCR.",
    )
    parser.add_argument(
        "--preprocess-stage",
        choices=sorted(_SUPPORTED_PREPROCESS_STAGES),
        default=None,
        help="Preprocessed image stage passed to Tesseract OCR.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories when --input is a directory.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images to process when --input is a directory.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(ML_MODEL_PATH),
        help="Path to trained joblib ML expense classifier bundle.",
    )
    parser.add_argument(
        "--log-level",
        default=LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    return parser


def _configure_logging(level_name: str) -> None:
    """Set logging level on package loggers consistently."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logger.setLevel(level)
    for module_name in (
        "db.database",
        "vision.preprocess",
        "vision.ocr",
        "nlp.clean",
        "nlp.extract",
        "ml.train",
        "ml.predict",
    ):
        logging.getLogger(module_name).setLevel(level)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to run the invoice pipeline on an image or directory."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    try:
        input_path = _validate_path_arg(args.input, "--input")
        db_path = _validate_path_arg(args.db, "--db")
        model_path = _validate_path_arg(args.model, "--model")
        pipeline = InvoicePipeline(
            db_path=db_path,
            preprocess=not args.no_preprocess,
            preprocess_stage=args.preprocess_stage,
            model_path=model_path,
        )
        summary = pipeline.process_path(
            input_path,
            recursive=args.recursive,
            limit=args.limit,
        )
    except (FileNotFoundError, ValueError, PipelineError, DatabaseError) as exc:
        logger.error("Pipeline execution failed: %s", exc)
        return 1

    if summary.total_files == 0:
        logger.error("No images were processed from '%s'.", args.input)
        return 1

    if summary.failed > 0:
        for failed_item in summary.failed_items:
            logger.warning("Failed item '%s': %s", failed_item.image_path, failed_item.error)

    logger.info(
        "Pipeline finished: db='%s' processed=%d inserted=%d failed=%d",
        args.db,
        summary.total_files,
        summary.succeeded,
        summary.failed,
    )
    return 0 if summary.succeeded > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
