"""Computer vision preprocessing and OCR modules for receipt/invoice images."""

from __future__ import annotations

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

__all__ = [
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
]
