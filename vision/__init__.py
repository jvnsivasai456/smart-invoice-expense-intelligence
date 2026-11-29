"""Computer vision preprocessing and OCR modules for receipt/invoice images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vision.ocr import (
        OCRComparisonReport,
        OCRComparisonRow,
        OCREngine,
        OCRError,
        OCRResult,
        OCRWord,
        compare_ocr_preprocessing,
        compute_text_accuracy,
        format_comparison_table,
        parse_tesseract_data,
        run_ocr,
        run_ocr_on_file,
    )
    from vision.preprocess import (
        PreprocessingError,
        PreprocessResult,
        apply_adaptive_threshold,
        create_before_after_comparison,
        crop_receipt_with_perspective,
        denoise_image,
        deskew_image,
        estimate_skew_angle,
        find_receipt_contour,
        four_point_perspective_transform,
        load_image,
        order_contour_points,
        preprocess_file,
        preprocess_image,
        save_image,
        to_grayscale,
    )

_OCR_EXPORTS: frozenset[str] = frozenset(
    {
        "OCRComparisonReport",
        "OCRComparisonRow",
        "OCREngine",
        "OCRError",
        "OCRResult",
        "OCRWord",
        "compare_ocr_preprocessing",
        "compute_text_accuracy",
        "format_comparison_table",
        "parse_tesseract_data",
        "run_ocr",
        "run_ocr_on_file",
    }
)

_PREPROCESS_EXPORTS: frozenset[str] = frozenset(
    {
        "PreprocessingError",
        "PreprocessResult",
        "apply_adaptive_threshold",
        "create_before_after_comparison",
        "crop_receipt_with_perspective",
        "denoise_image",
        "deskew_image",
        "estimate_skew_angle",
        "find_receipt_contour",
        "four_point_perspective_transform",
        "load_image",
        "order_contour_points",
        "preprocess_file",
        "preprocess_image",
        "save_image",
        "to_grayscale",
    }
)

__all__ = sorted(_OCR_EXPORTS | _PREPROCESS_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily expose vision submodules to avoid eager module import warnings."""
    if name in _OCR_EXPORTS:
        from vision import ocr

        return getattr(ocr, name)
    if name in _PREPROCESS_EXPORTS:
        from vision import preprocess

        return getattr(preprocess, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
