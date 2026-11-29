"""Tesseract OCR wrapper and preprocessing comparison evaluation.

Runs Tesseract OCR via ``pytesseract.image_to_data`` to extract line-structured
text and mean word confidence in ``[0.0, 100.0]``, and evaluates character/word
accuracy and confidence with versus without OpenCV preprocessing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import (
    IMAGES_DIR,
    LABELS_DIR,
    OCR_BORDER_PADDING_PX,
    OCR_DEFAULT_LANG,
    OCR_DEFAULT_OEM,
    OCR_DEFAULT_PSM,
    OCR_MIN_CONFIDENCE,
    PREPROCESS_MIN_DIMENSION,
    get_logger,
    resolve_tesseract_cmd,
)
from vision.preprocess import (
    PreprocessResult,
    PreprocessingError,
    _validate_image,
    load_image,
    preprocess_image,
)

logger = get_logger(__name__)

_SUPPORTED_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)
_SUPPORTED_PREPROCESS_STAGES: frozenset[str] = frozenset({"deskewed", "thresholded"})
_RULE_CHAR_SET: frozenset[str] = frozenset({"-", "_", "=", "*", "~"})
_RULE_LINE_RE = re.compile(r"^\s*[-_=*~]{3,}\s*$", re.MULTILINE)


class OCRError(Exception):
    """Raised when Tesseract OCR configuration, execution, or output parsing fails."""


@dataclass(frozen=True, slots=True)
class OCRWord:
    """Single recognized token from Tesseract word-level output."""

    text: str
    confidence: float
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0
    block_num: int = 0
    par_num: int = 0
    line_num: int = 0
    word_num: int = 0


@dataclass(slots=True)
class OCRResult:
    """Container holding extracted OCR text, mean confidence, and metadata."""

    text: str
    confidence: float
    words: list[OCRWord] = field(default_factory=list)
    preprocessed: bool = False
    preprocess_stage: str = "raw"
    skew_angle: float = 0.0
    perspective_applied: bool = False
    source_path: str | None = None

    def __post_init__(self) -> None:
        """Validate and clamp OCRResult fields after initialization."""
        if not isinstance(self.text, str):
            raise ValueError(f"text must be str, got {type(self.text).__name__}.")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError(f"confidence must be numeric, got {self.confidence!r}.")
        conf = float(self.confidence)
        if not math.isfinite(conf):
            raise ValueError(f"confidence must be finite, got {self.confidence!r}.")
        self.confidence = max(0.0, min(100.0, conf))

    @property
    def word_count(self) -> int:
        """Return the number of recognized words with valid confidence."""
        return len(self.words)

    @property
    def is_low_confidence(self) -> bool:
        """Return True when mean confidence falls below configured threshold."""
        return self.confidence < OCR_MIN_CONFIDENCE


@dataclass(frozen=True, slots=True)
class OCRComparisonRow:
    """Per-receipt accuracy and confidence metrics comparing raw vs. preprocessed OCR."""

    receipt_id: str
    condition: str
    raw_char_accuracy: float
    raw_word_accuracy: float
    raw_confidence: float
    prep_char_accuracy: float
    prep_word_accuracy: float
    prep_confidence: float

    @property
    def char_accuracy_delta(self) -> float:
        """Return percentage-point change in character accuracy after preprocessing."""
        return self.prep_char_accuracy - self.raw_char_accuracy

    @property
    def word_accuracy_delta(self) -> float:
        """Return percentage-point change in word accuracy after preprocessing."""
        return self.prep_word_accuracy - self.raw_word_accuracy

    @property
    def confidence_delta(self) -> float:
        """Return change in mean OCR confidence after preprocessing."""
        return self.prep_confidence - self.raw_confidence


@dataclass(frozen=True, slots=True)
class OCRComparisonReport:
    """Aggregate evaluation report comparing raw and preprocessed OCR runs."""

    rows: tuple[OCRComparisonRow, ...]
    preprocess_stage: str
    ignore_rule_lines: bool

    @property
    def count(self) -> int:
        """Return number of evaluated receipt images."""
        return len(self.rows)

    @property
    def mean_raw_char_accuracy(self) -> float:
        """Return mean character accuracy without preprocessing."""
        return _mean([row.raw_char_accuracy for row in self.rows])

    @property
    def mean_prep_char_accuracy(self) -> float:
        """Return mean character accuracy with preprocessing."""
        return _mean([row.prep_char_accuracy for row in self.rows])

    @property
    def mean_raw_word_accuracy(self) -> float:
        """Return mean word accuracy without preprocessing."""
        return _mean([row.raw_word_accuracy for row in self.rows])

    @property
    def mean_prep_word_accuracy(self) -> float:
        """Return mean word accuracy with preprocessing."""
        return _mean([row.prep_word_accuracy for row in self.rows])

    @property
    def mean_raw_confidence(self) -> float:
        """Return mean Tesseract word confidence without preprocessing."""
        return _mean([row.raw_confidence for row in self.rows])

    @property
    def mean_prep_confidence(self) -> float:
        """Return mean Tesseract word confidence with preprocessing."""
        return _mean([row.prep_confidence for row in self.rows])


def _mean(values: Sequence[float]) -> float:
    """Compute arithmetic mean, returning 0.0 for empty sequences."""
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _validate_int_range(
    value: Any,
    name: str,
    minimum: int,
    maximum: int | None = None,
) -> int:
    """Validate an integer parameter (rejecting booleans) within bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be in {bound}, got {value}.")
    return value


def _safe_int(values: Sequence[Any] | None, idx: int, default: int = 0) -> int:
    """Safely extract an integer field from Tesseract output columns."""
    if values is None or idx >= len(values):
        return default
    raw = values[idx]
    if isinstance(raw, bool):
        return default
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = -1.0) -> float:
    """Safely parse a finite numeric confidence value (rejecting booleans)."""
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _add_quiet_zone_border(image: np.ndarray, padding_px: int) -> np.ndarray:
    """Pad an image with a white border so edge characters are not clipped by Tesseract."""
    if padding_px <= 0:
        return image
    if image.ndim == 2:
        border_val: int | tuple[int, ...] = 255
    elif image.shape[2] == 4:
        border_val = (255, 255, 255, 255)
    else:
        border_val = (255,) * image.shape[2]
    return cv2.copyMakeBorder(
        image,
        padding_px,
        padding_px,
        padding_px,
        padding_px,
        cv2.BORDER_CONSTANT,
        value=border_val,
    )


def parse_tesseract_data(data: Mapping[str, Sequence[Any]]) -> tuple[str, float, list[OCRWord]]:
    """Parse ``pytesseract.image_to_data`` dictionary output into text and confidence.

    Filters out structural/empty entries (``conf < 0`` or blank text), reconstructs
    lines using ``(block_num, par_num, line_num)``, and returns mean word confidence
    clamped to ``[0.0, 100.0]``.

    Args:
        data: Mapping produced by ``pytesseract.image_to_data(..., output_type=Output.DICT)``.

    Returns:
        Tuple of ``(extracted_text, mean_confidence, words)``.

    Raises:
        OCRError: If ``data`` is not a mapping or lacks required ``text``/``conf`` keys.
    """
    if not isinstance(data, Mapping):
        raise OCRError(f"Expected mapping from Tesseract output, got {type(data).__name__}.")
    if "text" not in data or "conf" not in data:
        raise OCRError("Tesseract output dictionary must contain 'text' and 'conf' keys.")

    texts = data["text"]
    confs = data["conf"]
    if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
        raise OCRError("Tesseract output 'text' field must be a sequence.")
    if not isinstance(confs, Sequence) or isinstance(confs, (str, bytes)):
        raise OCRError("Tesseract output 'conf' field must be a sequence.")
    if len(texts) != len(confs):
        raise OCRError(
            f"Tesseract output 'text' and 'conf' lengths must match, got {len(texts)} vs {len(confs)}."
        )

    count = len(texts)
    if count == 0:
        return "", 0.0, []

    blocks = data.get("block_num")
    pars = data.get("par_num")
    lines = data.get("line_num")
    word_nums = data.get("word_num")
    lefts = data.get("left")
    tops = data.get("top")
    widths = data.get("width")
    heights = data.get("height")

    grouped_lines: dict[tuple[int, int, int], list[str]] = {}
    parsed_words: list[OCRWord] = []

    for idx in range(count):
        raw_token = texts[idx]
        token = str(raw_token).strip() if raw_token is not None else ""
        conf = _safe_float(confs[idx], default=-1.0)
        if not token or conf < 0.0:
            continue

        clamped_conf = max(0.0, min(100.0, conf))
        block_num = _safe_int(blocks, idx, 0)
        par_num = _safe_int(pars, idx, 0)
        line_num = _safe_int(lines, idx, 0)
        word_num = _safe_int(word_nums, idx, idx)

        grouped_lines.setdefault((block_num, par_num, line_num), []).append(token)
        parsed_words.append(
            OCRWord(
                text=token,
                confidence=clamped_conf,
                left=_safe_int(lefts, idx, 0),
                top=_safe_int(tops, idx, 0),
                width=_safe_int(widths, idx, 0),
                height=_safe_int(heights, idx, 0),
                block_num=block_num,
                par_num=par_num,
                line_num=line_num,
                word_num=word_num,
            )
        )

    if not parsed_words:
        return "", 0.0, []

    reconstructed_text = "\n".join(" ".join(tokens) for tokens in grouped_lines.values())
    mean_confidence = sum(word.confidence for word in parsed_words) / len(parsed_words)
    return reconstructed_text, mean_confidence, parsed_words


def _normalize_text_for_eval(text: str, *, ignore_rule_lines: bool = True) -> str:
    """Normalize text casing, horizontal divider rules, and whitespace for evaluation."""
    if not isinstance(text, str):
        raise ValueError(f"Expected string for text normalization, got {type(text).__name__}.")
    cleaned = text
    if ignore_rule_lines:
        cleaned = _RULE_LINE_RE.sub("", cleaned)
    tokens = cleaned.lower().split()
    if ignore_rule_lines:
        tokens = [tok for tok in tokens if not (len(tok) >= 3 and set(tok) <= _RULE_CHAR_SET)]
    return " ".join(tokens)


def compute_text_accuracy(
    ground_truth: str,
    predicted: str,
    *,
    ignore_rule_lines: bool = True,
) -> tuple[float, float]:
    """Compute character-level and word-level OCR accuracy percentages in ``[0, 100]``.

    Args:
        ground_truth: Reference receipt text.
        predicted: OCR-extracted text.
        ignore_rule_lines: Whether to strip decorative horizontal separator rules
            (e.g., ``----``) before scoring semantic text accuracy.

    Returns:
        Tuple of ``(char_accuracy_pct, word_accuracy_pct)``.

    Raises:
        ValueError: If inputs are invalid types.
    """
    if not isinstance(ground_truth, str) or not isinstance(predicted, str):
        raise ValueError("ground_truth and predicted must both be strings.")
    if not isinstance(ignore_rule_lines, bool):
        raise ValueError(
            f"ignore_rule_lines must be a bool, got {type(ignore_rule_lines).__name__}."
        )

    gt_norm = _normalize_text_for_eval(ground_truth, ignore_rule_lines=ignore_rule_lines)
    pred_norm = _normalize_text_for_eval(predicted, ignore_rule_lines=ignore_rule_lines)

    if not gt_norm and not pred_norm:
        return 100.0, 100.0
    if not gt_norm or not pred_norm:
        return 0.0, 0.0

    # Disable SequenceMatcher autojunk heuristic so frequent characters/tokens in
    # long receipts (>= 200 items) are never misclassified as junk.
    char_accuracy = SequenceMatcher(None, gt_norm, pred_norm, autojunk=False).ratio() * 100.0
    gt_words = gt_norm.split()
    pred_words = pred_norm.split()
    word_accuracy = SequenceMatcher(None, gt_words, pred_words, autojunk=False).ratio() * 100.0
    return char_accuracy, word_accuracy


class OCREngine:
    """Tesseract OCR engine with portable binary discovery and OpenCV preprocessing."""

    def __init__(
        self,
        *,
        tesseract_cmd: str | Path | None = None,
        lang: str = OCR_DEFAULT_LANG,
        oem: int = OCR_DEFAULT_OEM,
        psm: int = OCR_DEFAULT_PSM,
        preprocess_stage: str = "deskewed",
        padding_px: int = OCR_BORDER_PADDING_PX,
    ) -> None:
        """Initialize Tesseract OCR settings and preprocessing defaults."""
        if not isinstance(lang, str) or not lang.strip():
            raise ValueError("lang must be a non-empty string.")
        normalized_stage = preprocess_stage.strip().lower() if isinstance(preprocess_stage, str) else ""
        if normalized_stage not in _SUPPORTED_PREPROCESS_STAGES:
            raise ValueError(
                f"preprocess_stage must be one of {sorted(_SUPPORTED_PREPROCESS_STAGES)}, "
                f"got {preprocess_stage!r}."
            )

        self.tesseract_cmd_override: str | Path | None = tesseract_cmd
        self.lang: str = lang.strip()
        self.oem: int = _validate_int_range(oem, "oem", 0, 3)
        self.psm: int = _validate_int_range(psm, "psm", 0, 13)
        self.preprocess_stage: str = normalized_stage
        self.padding_px: int = _validate_int_range(padding_px, "padding_px", 0)

    def build_config(self) -> str:
        """Build the Tesseract CLI configuration string."""
        return f"--oem {self.oem} --psm {self.psm}"

    def _resolve_binary(self) -> str:
        """Resolve and validate the Tesseract executable path."""
        resolved = resolve_tesseract_cmd(self.tesseract_cmd_override)
        if not resolved:
            raise OCRError(
                "Tesseract OCR executable not found. Set TESSERACT_CMD or install Tesseract."
            )
        return resolved

    def _select_preprocessed_image(
        self,
        prep_result: PreprocessResult,
        stage: str,
    ) -> np.ndarray:
        """Select and pad the requested OpenCV preprocessing output for Tesseract."""
        if stage == "deskewed":
            selected = prep_result.deskewed
        elif stage == "thresholded":
            selected = prep_result.thresholded
        else:
            raise ValueError(
                f"Unsupported preprocess_stage '{stage}'. Expected one of {sorted(_SUPPORTED_PREPROCESS_STAGES)}."
            )
        return _add_quiet_zone_border(selected, self.padding_px)

    def recognize_image(
        self,
        image: np.ndarray,
        *,
        preprocess: bool = True,
        preprocess_stage: str | None = None,
    ) -> OCRResult:
        """Run Tesseract OCR on an in-memory image array.

        Args:
            image: Input BGR or grayscale receipt image array.
            preprocess: Whether to apply Phase 2 OpenCV preprocessing before OCR.
            preprocess_stage: Optional override for preprocessed stage
                (``'deskewed'`` or ``'thresholded'``).

        Returns:
            OCRResult with extracted text, mean word confidence, and metadata.

        Raises:
            ValueError: If image or preprocess flags are invalid.
            OCRError: If Tesseract is missing or fails during recognition.
        """
        if not isinstance(preprocess, bool):
            raise ValueError(f"preprocess must be a bool, got {type(preprocess).__name__}.")
        valid_image = _validate_image(image, min_dim=PREPROCESS_MIN_DIMENSION)

        stage = self.preprocess_stage
        if preprocess_stage is not None:
            if not isinstance(preprocess_stage, str):
                raise ValueError("preprocess_stage must be a string.")
            stage = preprocess_stage.strip().lower()
            if stage not in _SUPPORTED_PREPROCESS_STAGES:
                raise ValueError(
                    f"preprocess_stage must be one of {sorted(_SUPPORTED_PREPROCESS_STAGES)}, "
                    f"got {preprocess_stage!r}."
                )

        skew_angle = 0.0
        perspective_applied = False
        used_stage = "raw"

        if preprocess:
            try:
                prep_result = preprocess_image(valid_image)
            except PreprocessingError as exc:
                logger.error("OpenCV preprocessing failed prior to OCR: %s", exc)
                raise OCRError(f"Image preprocessing failed before OCR: {exc}") from exc
            target_image = self._select_preprocessed_image(prep_result, stage)
            skew_angle = prep_result.skew_angle
            perspective_applied = prep_result.perspective_applied
            used_stage = stage
        else:
            target_image = valid_image

        cmd_path = self._resolve_binary()
        pytesseract.pytesseract.tesseract_cmd = cmd_path

        try:
            raw_data = pytesseract.image_to_data(
                target_image,
                lang=self.lang,
                config=self.build_config(),
                output_type=Output.DICT,
            )
        except pytesseract.TesseractNotFoundError as exc:
            logger.error("Tesseract binary not found at '%s': %s", cmd_path, exc)
            raise OCRError(f"Tesseract executable could not be executed: {exc}") from exc
        except (pytesseract.TesseractError, OSError, RuntimeError) as exc:
            logger.error("Tesseract OCR execution failed: %s", exc)
            raise OCRError(f"Tesseract OCR execution failed: {exc}") from exc

        text, mean_conf, words = parse_tesseract_data(raw_data)
        logger.debug(
            "OCR completed stage=%s words=%d mean_conf=%.2f skew=%.2f deg",
            used_stage,
            len(words),
            mean_conf,
            skew_angle,
        )
        return OCRResult(
            text=text,
            confidence=mean_conf,
            words=words,
            preprocessed=preprocess,
            preprocess_stage=used_stage,
            skew_angle=skew_angle,
            perspective_applied=perspective_applied,
        )

    def recognize_file(
        self,
        image_path: Path | str,
        *,
        preprocess: bool = True,
        preprocess_stage: str | None = None,
    ) -> OCRResult:
        """Load a receipt image from disk and run Tesseract OCR.

        Args:
            image_path: Path to receipt image file.
            preprocess: Whether to apply OpenCV preprocessing before OCR.
            preprocess_stage: Optional override for preprocessed stage.

        Returns:
            OCRResult populated with ``source_path``.

        Raises:
            FileNotFoundError: If the image file does not exist.
            ValueError: If ``image_path`` or flags are invalid.
            OCRError: If image decoding or OCR execution fails.
        """
        try:
            image = load_image(image_path)
        except PreprocessingError as exc:
            logger.error("Failed to load image '%s' for OCR: %s", image_path, exc)
            raise OCRError(f"Could not decode image '{image_path}': {exc}") from exc

        result = self.recognize_image(
            image,
            preprocess=preprocess,
            preprocess_stage=preprocess_stage,
        )
        result.source_path = str(image_path)
        return result


def run_ocr(
    image: np.ndarray,
    *,
    preprocess: bool = True,
    preprocess_stage: str | None = None,
    engine: OCREngine | None = None,
) -> OCRResult:
    """Run Tesseract OCR on an image array using a default or provided OCREngine."""
    active_engine = engine if engine is not None else OCREngine()
    return active_engine.recognize_image(
        image,
        preprocess=preprocess,
        preprocess_stage=preprocess_stage,
    )


def run_ocr_on_file(
    image_path: Path | str,
    *,
    preprocess: bool = True,
    preprocess_stage: str | None = None,
    engine: OCREngine | None = None,
) -> OCRResult:
    """Load an image file and run Tesseract OCR."""
    active_engine = engine if engine is not None else OCREngine()
    return active_engine.recognize_file(
        image_path,
        preprocess=preprocess,
        preprocess_stage=preprocess_stage,
    )


def _load_ground_truth_label(label_path: Path) -> tuple[str, str]:
    """Load ground-truth ``raw_text`` and ``condition`` from a receipt JSON label file."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Ground-truth label file not found: {label_path}")
    try:
        payload = json.loads(label_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OCRError(f"Failed to parse label JSON '{label_path}': {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("raw_text"), str):
        raise OCRError(f"Label '{label_path}' must be a JSON object with string 'raw_text'.")
    condition = str(payload.get("condition", "unknown"))
    return payload["raw_text"], condition


def compare_ocr_preprocessing(
    images_dir: Path | str = IMAGES_DIR,
    labels_dir: Path | str = LABELS_DIR,
    *,
    limit: int | None = None,
    engine: OCREngine | None = None,
    preprocess_stage: str | None = None,
    ignore_rule_lines: bool = True,
) -> OCRComparisonReport:
    """Compare OCR accuracy and confidence with vs. without preprocessing across receipts.

    Args:
        images_dir: Directory containing receipt image files.
        labels_dir: Directory containing matching ``<stem>.json`` ground-truth labels.
        limit: Optional maximum number of images to evaluate (must be >= 1 if set).
        engine: Optional preconfigured ``OCREngine`` instance.
        preprocess_stage: Optional preprocessing output stage (``'deskewed'`` or
            ``'thresholded'``).
        ignore_rule_lines: Whether to exclude decorative dashed separator lines when
            computing semantic character and word accuracy.

    Returns:
        ``OCRComparisonReport`` containing per-receipt rows and aggregate means.

    Raises:
        FileNotFoundError: If directories or matching label files are missing.
        ValueError: If ``limit`` is invalid.
        OCRError: If no images are found or OCR fails.
    """
    for name, raw_dir in (("images_dir", images_dir), ("labels_dir", labels_dir)):
        if isinstance(raw_dir, str):
            if not raw_dir.strip():
                raise ValueError(f"{name} must be a non-empty path.")
        elif not isinstance(raw_dir, Path):
            raise ValueError(f"{name} must be Path or str, got {type(raw_dir).__name__}.")

    if not isinstance(ignore_rule_lines, bool):
        raise ValueError(
            f"ignore_rule_lines must be a bool, got {type(ignore_rule_lines).__name__}."
        )

    img_dir = Path(images_dir)
    lbl_dir = Path(labels_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {lbl_dir}")

    if limit is not None:
        _validate_int_range(limit, "limit", 1)

    image_paths = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_IMAGE_SUFFIXES
    )
    if not image_paths:
        raise OCRError(f"No receipt images found in {img_dir}.")
    if limit is not None:
        image_paths = image_paths[:limit]

    active_engine = engine if engine is not None else OCREngine()
    if preprocess_stage is not None:
        if not isinstance(preprocess_stage, str):
            raise ValueError("preprocess_stage must be a string.")
        effective_stage = preprocess_stage.strip().lower()
    else:
        effective_stage = active_engine.preprocess_stage
    if effective_stage not in _SUPPORTED_PREPROCESS_STAGES:
        raise ValueError(
            f"preprocess_stage must be one of {sorted(_SUPPORTED_PREPROCESS_STAGES)}, "
            f"got {preprocess_stage!r}."
        )

    rows: list[OCRComparisonRow] = []
    for img_path in image_paths:
        label_path = lbl_dir / f"{img_path.stem}.json"
        gt_text, condition = _load_ground_truth_label(label_path)

        try:
            image = load_image(img_path)
        except PreprocessingError as exc:
            raise OCRError(f"Failed to load image '{img_path}': {exc}") from exc

        raw_res = active_engine.recognize_image(image, preprocess=False)
        prep_res = active_engine.recognize_image(
            image,
            preprocess=True,
            preprocess_stage=effective_stage,
        )

        raw_char_acc, raw_word_acc = compute_text_accuracy(
            gt_text, raw_res.text, ignore_rule_lines=ignore_rule_lines
        )
        prep_char_acc, prep_word_acc = compute_text_accuracy(
            gt_text, prep_res.text, ignore_rule_lines=ignore_rule_lines
        )

        row = OCRComparisonRow(
            receipt_id=img_path.stem,
            condition=condition,
            raw_char_accuracy=raw_char_acc,
            raw_word_accuracy=raw_word_acc,
            raw_confidence=raw_res.confidence,
            prep_char_accuracy=prep_char_acc,
            prep_word_accuracy=prep_word_acc,
            prep_confidence=prep_res.confidence,
        )
        rows.append(row)
        logger.info(
            "%s (%s): raw_word=%.1f%% -> prep_word=%.1f%% | raw_conf=%.1f -> prep_conf=%.1f",
            row.receipt_id,
            row.condition,
            row.raw_word_accuracy,
            row.prep_word_accuracy,
            row.raw_confidence,
            row.prep_confidence,
        )

    return OCRComparisonReport(
        rows=tuple(rows),
        preprocess_stage=effective_stage,
        ignore_rule_lines=ignore_rule_lines,
    )


def format_comparison_table(report: OCRComparisonReport) -> str:
    """Format an ``OCRComparisonReport`` as a readable fixed-width results table."""
    id_width = max([12, *(len(row.receipt_id) for row in report.rows)])
    cond_width = max([15, *(len(row.condition) for row in report.rows)])
    header = (
        f"{'Receipt':<{id_width}} {'Condition':<{cond_width}} "
        f"{'RawChar%':>8} {'PrepChar%':>9} {'dChar':>7} "
        f"{'RawWord%':>8} {'PrepWord%':>9} {'dWord':>7} "
        f"{'RawConf':>8} {'PrepConf':>8} {'dConf':>7}"
    )
    divider = "-" * len(header)
    lines = [
        f"OCR Preprocessing Comparison (n={report.count}, stage={report.preprocess_stage}, "
        f"ignore_rule_lines={report.ignore_rule_lines})",
        divider,
        header,
        divider,
    ]
    for row in report.rows:
        lines.append(
            f"{row.receipt_id:<{id_width}} {row.condition:<{cond_width}} "
            f"{row.raw_char_accuracy:7.2f}% {row.prep_char_accuracy:8.2f}% {row.char_accuracy_delta:+6.2f}% "
            f"{row.raw_word_accuracy:7.2f}% {row.prep_word_accuracy:8.2f}% {row.word_accuracy_delta:+6.2f}% "
            f"{row.raw_confidence:8.2f} {row.prep_confidence:8.2f} {row.confidence_delta:+7.2f}"
        )

    mean_d_char = report.mean_prep_char_accuracy - report.mean_raw_char_accuracy
    mean_d_word = report.mean_prep_word_accuracy - report.mean_raw_word_accuracy
    mean_d_conf = report.mean_prep_confidence - report.mean_raw_confidence
    lines.extend(
        [
            divider,
            f"{'MEAN':<{id_width}} {'all':<{cond_width}} "
            f"{report.mean_raw_char_accuracy:7.2f}% {report.mean_prep_char_accuracy:8.2f}% {mean_d_char:+6.2f}% "
            f"{report.mean_raw_word_accuracy:7.2f}% {report.mean_prep_word_accuracy:8.2f}% {mean_d_word:+6.2f}% "
            f"{report.mean_raw_confidence:8.2f} {report.mean_prep_confidence:8.2f} {mean_d_conf:+7.2f}",
            divider,
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to evaluate OCR accuracy with vs. without preprocessing."""
    parser = argparse.ArgumentParser(
        description="Run Tesseract OCR comparison with vs. without OpenCV preprocessing."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=IMAGES_DIR,
        help="Directory containing receipt images.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=LABELS_DIR,
        help="Directory containing ground-truth JSON labels.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of images to evaluate (default: all).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="deskewed",
        choices=sorted(_SUPPORTED_PREPROCESS_STAGES),
        help="Preprocessed OpenCV stage passed to Tesseract.",
    )
    parser.add_argument(
        "--psm",
        type=int,
        default=OCR_DEFAULT_PSM,
        help="Tesseract page segmentation mode (0-13).",
    )
    parser.add_argument(
        "--include-rule-lines",
        action="store_true",
        help="Include dashed horizontal separator lines in character/word accuracy scoring.",
    )
    args = parser.parse_args(argv)

    try:
        engine = OCREngine(psm=args.psm, preprocess_stage=args.stage)
        report = compare_ocr_preprocessing(
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            limit=args.limit,
            engine=engine,
            preprocess_stage=args.stage,
            ignore_rule_lines=not args.include_rule_lines,
        )
    except (FileNotFoundError, ValueError, OCRError) as exc:
        logger.error("OCR comparison failed: %s", exc)
        return 1

    table = format_comparison_table(report)
    sys.stdout.write(table + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
