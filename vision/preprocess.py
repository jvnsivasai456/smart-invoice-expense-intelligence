"""OpenCV preprocessing pipeline for receipt and invoice images.

Implements grayscale conversion, denoising, contour-based receipt cropping with
4-point perspective correction, text-line skew estimation and deskewing, and
adaptive thresholding for OCR readiness.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import (
    IMAGES_DIR,
    PREPROCESS_ADAPTIVE_BLOCK_SIZE,
    PREPROCESS_ADAPTIVE_C,
    PREPROCESS_BILATERAL_D,
    PREPROCESS_BILATERAL_SIGMA_COLOR,
    PREPROCESS_BILATERAL_SIGMA_SPACE,
    PREPROCESS_CANNY_HIGH,
    PREPROCESS_CANNY_LOW,
    PREPROCESS_CONTOUR_MIN_AREA_RATIO,
    PREPROCESS_CONTOUR_MIN_CONTRAST,
    PREPROCESS_DESKEW_MAX_ANGLE,
    PREPROCESS_DESKEW_MIN_ANGLE,
    PREPROCESS_GAUSSIAN_KSIZE,
    PREPROCESS_MEDIAN_KSIZE,
    PREPROCESS_MIN_DIMENSION,
    PREPROCESS_SAMPLE_COUNT,
    PREPROCESS_SKEW_ADAPTIVE_BLOCK_SIZE,
    PREPROCESS_SKEW_ADAPTIVE_C,
    SAMPLES_DIR,
    get_logger,
)

logger = get_logger(__name__)


class PreprocessingError(Exception):
    """Raised when an image cannot be loaded, validated, processed, or saved."""


@dataclass(slots=True)
class PreprocessResult:
    """Container holding intermediate and final OpenCV preprocessing outputs."""

    original: np.ndarray
    cropped: np.ndarray
    grayscale: np.ndarray
    denoised: np.ndarray
    deskewed: np.ndarray
    thresholded: np.ndarray
    skew_angle: float
    perspective_applied: bool
    contour_points: np.ndarray | None = None


def _validate_image(image: np.ndarray, min_dim: int = 2) -> np.ndarray:
    """Validate that an image is a non-empty 2D or 3D numeric numpy array.

    Args:
        image: Input image array.
        min_dim: Minimum allowed width and height in pixels.

    Returns:
        Validated uint8 image array.

    Raises:
        ValueError: If input is not a valid non-empty image array.
    """
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray image, got {type(image).__name__}.")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(
            f"Image must be a non-empty 2D or 3D array, got shape={image.shape}."
        )
    if image.dtype == np.bool_ or not (
        np.issubdtype(image.dtype, np.integer) or np.issubdtype(image.dtype, np.floating)
    ):
        raise ValueError(f"Unsupported image dtype: {image.dtype}.")
    height, width = image.shape[:2]
    if height < min_dim or width < min_dim:
        raise ValueError(
            f"Image dimensions ({width}x{height}) must be at least {min_dim}x{min_dim}."
        )
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"Image channel count must be 1, 3, or 4; got {image.shape[2]}."
        )
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        if not np.all(np.isfinite(image)):
            raise ValueError("Floating-point image must contain only finite values (no NaN or Inf).")
        max_val = float(np.max(image))
        min_val = float(np.min(image))
        if min_val >= 0.0 and max_val <= 1.0:
            return np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def load_image(image_path: Path | str) -> np.ndarray:
    """Load an image from disk into a BGR numpy array.

    Args:
        image_path: Path to the image file.

    Returns:
        Decoded BGR image array.

    Raises:
        ValueError: If image_path is empty or invalid type.
        FileNotFoundError: If the file does not exist.
        PreprocessingError: If OpenCV fails to decode the image.
    """
    if isinstance(image_path, str):
        if not image_path.strip():
            raise ValueError("image_path must be a non-empty path.")
        path = Path(image_path)
    elif isinstance(image_path, Path):
        path = image_path
    else:
        raise ValueError(
            f"image_path must be Path or str, got {type(image_path).__name__}."
        )

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    except OSError as exc:
        raise PreprocessingError(f"Failed to read image file '{path}': {exc}") from exc

    if image is None or image.size == 0:
        raise PreprocessingError(f"Failed to decode image file: {path}")
    return image


def save_image(image: np.ndarray, output_path: Path | str) -> Path:
    """Save a numpy image array to disk, creating parent directories if needed.

    Args:
        image: Valid image array to write.
        output_path: Destination file path (extension determines encoding).

    Returns:
        Resolved output Path.

    Raises:
        ValueError: If image or output_path is invalid.
        PreprocessingError: If image encoding or file writing fails.
    """
    valid = _validate_image(image)
    if isinstance(output_path, str):
        if not output_path.strip():
            raise ValueError("output_path must be a non-empty path.")
        path = Path(output_path)
    elif isinstance(output_path, Path):
        path = output_path
    else:
        raise ValueError(
            f"output_path must be Path or str, got {type(output_path).__name__}."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    success, encoded = cv2.imencode(ext, valid)
    if not success:
        raise PreprocessingError(f"Failed to encode image with extension '{ext}'.")
    try:
        path.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise PreprocessingError(f"Failed to write image to '{path}': {exc}") from exc
    return path


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR, BGRA, or single-channel image to 2D uint8 grayscale.

    Args:
        image: Input BGR, BGRA, or grayscale image.

    Returns:
        2D uint8 grayscale image of shape (H, W).
    """
    valid = _validate_image(image)
    if valid.ndim == 2:
        return valid.copy()
    channels = valid.shape[2]
    if channels == 1:
        return valid[:, :, 0].copy()
    if channels == 3:
        return cv2.cvtColor(valid, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(valid, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported channel count: {channels}")


def denoise_image(
    image: np.ndarray,
    method: str = "combined",
    median_ksize: int = PREPROCESS_MEDIAN_KSIZE,
    gaussian_ksize: tuple[int, int] = PREPROCESS_GAUSSIAN_KSIZE,
) -> np.ndarray:
    """Reduce noise while preserving receipt text stroke edges.

    Args:
        image: Input grayscale or BGR image.
        method: Denoising strategy ('combined', 'bilateral', 'median', 'gaussian', 'nlmeans').
        median_ksize: Odd kernel size >= 3 for median filtering.
        gaussian_ksize: Odd (width, height) kernel tuple for Gaussian smoothing.

    Returns:
        Denoised uint8 image.

    Raises:
        ValueError: If method or kernel parameters are invalid.
    """
    valid = _validate_image(image)
    if isinstance(median_ksize, bool) or not isinstance(median_ksize, int) or median_ksize < 3 or median_ksize % 2 == 0:
        raise ValueError(f"median_ksize must be an odd integer >= 3, got {median_ksize}.")
    if (
        not isinstance(gaussian_ksize, tuple)
        or len(gaussian_ksize) != 2
        or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 or k % 2 == 0 for k in gaussian_ksize)
    ):
        raise ValueError(f"gaussian_ksize must be a tuple of two positive odd ints, got {gaussian_ksize}.")

    normalized_method = method.strip().lower()
    if normalized_method == "median":
        return cv2.medianBlur(valid, median_ksize)
    if normalized_method == "gaussian":
        return cv2.GaussianBlur(valid, gaussian_ksize, 0)
    if normalized_method == "bilateral":
        return cv2.bilateralFilter(
            valid,
            d=PREPROCESS_BILATERAL_D,
            sigmaColor=PREPROCESS_BILATERAL_SIGMA_COLOR,
            sigmaSpace=PREPROCESS_BILATERAL_SIGMA_SPACE,
        )
    if normalized_method == "nlmeans":
        if valid.ndim == 2:
            return cv2.fastNlMeansDenoising(valid, None, h=10.0, templateWindowSize=7, searchWindowSize=21)
        return cv2.fastNlMeansDenoisingColored(
            valid, None, h=10.0, hColor=10.0, templateWindowSize=7, searchWindowSize=21
        )
    if normalized_method == "combined":
        # Median suppresses isolated salt-and-pepper specks; bilateral smooths grain
        # without blunting character edges.
        speckle_free = cv2.medianBlur(valid, median_ksize)
        return cv2.bilateralFilter(
            speckle_free,
            d=PREPROCESS_BILATERAL_D,
            sigmaColor=PREPROCESS_BILATERAL_SIGMA_COLOR,
            sigmaSpace=PREPROCESS_BILATERAL_SIGMA_SPACE,
        )
    raise ValueError(
        f"Unsupported denoise method '{method}'. Expected one of: "
        "'combined', 'bilateral', 'median', 'gaussian', 'nlmeans'."
    )


def order_contour_points(points: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left].

    Args:
        points: Array of 4 (x, y) coordinates with shape (4, 2) or (4, 1, 2).

    Returns:
        Float32 array of shape (4, 2) ordered [tl, tr, br, bl].

    Raises:
        ValueError: If points does not contain exactly 4 finite 2D coordinates.
    """
    arr = np.asarray(points, dtype=np.float32)
    if arr.shape == (4, 1, 2):
        arr = arr.reshape(4, 2)
    elif arr.shape != (4, 2):
        raise ValueError(f"Expected 4 corner points with shape (4, 2), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Corner points must contain finite coordinates.")

    center = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    clockwise = arr[np.argsort(angles)]

    # Rotate cyclic clockwise ordering so top-left (minimum x + y) is index 0 -> [tl, tr, br, bl].
    tl_idx = int(np.argmin(clockwise.sum(axis=1)))
    return np.roll(clockwise, -tl_idx, axis=0).astype(np.float32)


def _is_image_border_contour(
    ordered_pts: np.ndarray, width: int, height: int, margin: float = 4.0
) -> bool:
    """Return True if a 4-point contour essentially traces the outer image frame."""
    xs = ordered_pts[:, 0]
    ys = ordered_pts[:, 1]
    near_left = bool(np.sum(xs <= margin) >= 2)
    near_right = bool(np.sum(xs >= (width - 1 - margin)) >= 2)
    near_top = bool(np.sum(ys <= margin) >= 2)
    near_bottom = bool(np.sum(ys >= (height - 1 - margin)) >= 2)
    return near_left and near_right and near_top and near_bottom


def _has_background_contrast(
    image: np.ndarray,
    quad: np.ndarray,
    min_contrast: float = PREPROCESS_CONTOUR_MIN_CONTRAST,
) -> bool:
    """Verify that a candidate quadrilateral separates distinct interior/exterior regions.

    Prevents interior bordered tables or boxes printed inside a full-frame receipt
    from being misidentified as the outer receipt boundary.
    """
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.round(quad).astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)

    band_px = max(5, min(height, width) // 80)
    k_small = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k_large = cv2.getStructuringElement(cv2.MORPH_RECT, (band_px * 2 + 1, band_px * 2 + 1))

    inner_band = cv2.subtract(cv2.erode(mask, k_small), cv2.erode(mask, k_large))
    outer_band = cv2.subtract(cv2.dilate(mask, k_large), cv2.dilate(mask, k_small))

    inner_idx = inner_band > 0
    outer_idx = outer_band > 0
    if int(np.sum(outer_idx)) < 50 or int(np.sum(inner_idx)) < 50:
        return False

    if image.ndim == 3 and image.shape[2] >= 3:
        in_med = np.median(image[inner_idx][:, :3], axis=0)
        out_med = np.median(image[outer_idx][:, :3], axis=0)
        return float(np.linalg.norm(in_med - out_med)) >= min_contrast

    gray = to_grayscale(image)
    in_med_gray = float(np.median(gray[inner_idx]))
    out_med_gray = float(np.median(gray[outer_idx]))
    return abs(in_med_gray - out_med_gray) >= min_contrast


def _extract_best_quad_from_contours(
    contours: list[np.ndarray],
    width: int,
    height: int,
    min_area: float,
    source_image: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | None:
    """Search contours sorted by area for the largest convex 4-corner polygon."""
    best_quad: np.ndarray | None = None
    best_area = 0.0
    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for contour in sorted_contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            break
        peri = float(cv2.arcLength(contour, True))
        if peri <= 0:
            continue
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(contour, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                ordered = order_contour_points(approx)
                if _is_image_border_contour(ordered, width, height) and area > 0.96 * width * height:
                    break
                if source_image is not None and not _has_background_contrast(source_image, ordered):
                    break
                if area > best_area:
                    best_quad = ordered
                    best_area = area
                break
    if best_quad is None:
        return None
    return best_quad, best_area


def _has_perimeter_edge_support(
    quad: np.ndarray,
    edges_dilated: np.ndarray,
    grad_mag: np.ndarray,
    min_support: float = 0.50,
) -> bool:
    """Verify that a candidate quadrilateral aligns with real image edges, not smooth shadows."""
    height, width = edges_dilated.shape[:2]
    interior_hits = 0
    interior_total = 0
    samples_per_side = 40

    for idx in range(4):
        p1 = quad[idx]
        p2 = quad[(idx + 1) % 4]
        for t in np.linspace(0.05, 0.95, samples_per_side):
            x = int(round(float(p1[0] * (1.0 - t) + p2[0] * t)))
            y = int(round(float(p1[1] * (1.0 - t) + p2[1] * t)))
            if x <= 2 or x >= width - 3 or y <= 2 or y >= height - 3:
                continue
            interior_total += 1
            if edges_dilated[y, x] > 0 or grad_mag[y, x] >= 30.0:
                interior_hits += 1

    if interior_total < 20:
        return False
    return (interior_hits / interior_total) >= min_support


def find_receipt_contour(
    image: np.ndarray,
    min_area_ratio: float = PREPROCESS_CONTOUR_MIN_AREA_RATIO,
) -> np.ndarray | None:
    """Detect the 4-corner boundary contour of a receipt against a contrasting background.

    Uses edge detection (Canny + morphological closing) and falls back to Otsu
    bright-object segmentation (validated against perimeter gradient support) when
    soft lighting reduces edge contrast.

    Args:
        image: Input BGR or grayscale image.
        min_area_ratio: Minimum fraction of total image area required for a receipt contour.

    Returns:
        Ordered (4, 2) float32 corner array [tl, tr, br, bl], or None if no valid
        4-point receipt boundary is detected.

    Raises:
        ValueError: If image is invalid or min_area_ratio is not in (0, 1].
    """
    if isinstance(min_area_ratio, bool) or not (0.0 < min_area_ratio <= 1.0):
        raise ValueError(f"min_area_ratio must be in (0, 1], got {min_area_ratio}.")

    valid = _validate_image(image)
    gray = to_grayscale(valid)
    height, width = gray.shape
    min_area = float(height * width) * min_area_ratio

    blurred = cv2.GaussianBlur(gray, PREPROCESS_GAUSSIAN_KSIZE, 0)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    # Pass 1: Canny edge detection + morphological closing to bridge small edge gaps
    edges = cv2.Canny(blurred, PREPROCESS_CANNY_LOW, PREPROCESS_CANNY_HIGH)
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    edge_contours, _ = cv2.findContours(
        edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    edge_match = _extract_best_quad_from_contours(
        list(edge_contours), width, height, min_area, source_image=valid
    )

    # Pass 2: Bright-receipt-on-dark-background segmentation via Otsu threshold,
    # guarded by perimeter gradient/edge verification to reject shadow gradients.
    _, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_closed = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    otsu_contours, _ = cv2.findContours(
        otsu_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    otsu_match = _extract_best_quad_from_contours(
        list(otsu_contours), width, height, min_area, source_image=valid
    )
    if otsu_match is not None:
        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)
        edges_dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        if not _has_perimeter_edge_support(otsu_match[0], edges_dilated, grad_mag):
            otsu_match = None

    if edge_match is not None and otsu_match is not None:
        return edge_match[0] if edge_match[1] >= otsu_match[1] else otsu_match[0]
    if edge_match is not None:
        return edge_match[0]
    if otsu_match is not None:
        return otsu_match[0]
    return None


def four_point_perspective_transform(
    image: np.ndarray,
    contour_points: np.ndarray,
) -> np.ndarray:
    """Warp a quadrilateral region to a top-down rectangular view.

    Args:
        image: Source BGR or grayscale image.
        contour_points: 4 corner coordinates of the receipt region.

    Returns:
        Perspective-corrected cropped image.

    Raises:
        ValueError: If image or contour_points produce degenerate dimensions.
    """
    valid = _validate_image(image)
    rect = order_contour_points(contour_points)
    tl, tr, br, bl = rect

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = int(round(max(width_bottom, width_top)))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = int(round(max(height_right, height_left)))

    if max_width < 2 or max_height < 2 or float(cv2.contourArea(rect)) < 4.0:
        raise ValueError(
            f"Degenerate perspective target dimensions: {max_width}x{max_height}."
        )

    dst = np.array(
        [
            [0.0, 0.0],
            [float(max_width - 1), 0.0],
            [float(max_width - 1), float(max_height - 1)],
            [0.0, float(max_height - 1)],
        ],
        dtype=np.float32,
    )
    transform_matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(
        valid,
        transform_matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def crop_receipt_with_perspective(
    image: np.ndarray,
    min_area_ratio: float = PREPROCESS_CONTOUR_MIN_AREA_RATIO,
) -> tuple[np.ndarray, bool, np.ndarray | None]:
    """Detect receipt boundary contour and apply 4-point perspective crop if found.

    Args:
        image: Input BGR or grayscale receipt image.
        min_area_ratio: Minimum fraction of total image area for a valid contour.

    Returns:
        Tuple of (cropped_image, perspective_applied, contour_points_or_None).
    """
    valid = _validate_image(image)
    contour = find_receipt_contour(valid, min_area_ratio=min_area_ratio)
    if contour is None:
        return valid.copy(), False, None

    try:
        warped = four_point_perspective_transform(valid, contour)
    except ValueError as exc:
        logger.warning("Skipping degenerate perspective transform: %s", exc)
        return valid.copy(), False, None

    return warped, True, contour


def _normalize_rect_angle(width: float, height: float, raw_angle: float) -> float:
    """Normalize a cv2.minAreaRect angle into the signed rotation needed to level text."""
    angle = float(raw_angle)
    if width < height:
        angle += 90.0
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0
    return angle


def estimate_skew_angle(
    image: np.ndarray,
    max_angle: float = PREPROCESS_DESKEW_MAX_ANGLE,
) -> float:
    """Estimate the dominant text-line skew angle in degrees.

    Positive returned angles indicate the correction rotation (counter-clockwise in
    cv2.getRotationMatrix2D) needed to bring text lines horizontal.

    Args:
        image: Input grayscale or BGR receipt image.
        max_angle: Maximum absolute skew angle (degrees) considered valid.

    Returns:
        Estimated correction angle in degrees (in [-max_angle, max_angle]).
    """
    if isinstance(max_angle, bool) or not (0.0 < max_angle <= 90.0):
        raise ValueError(f"max_angle must be in (0, 90], got {max_angle}.")

    gray = to_grayscale(image)
    denoised = cv2.medianBlur(gray, 3)

    # Use local adaptive thresholding so smooth shadow gradients do not create false
    # foreground regions. Detect polarity via 85th percentile (bright paper vs dark invert).
    thresh_type = (
        cv2.THRESH_BINARY_INV if float(np.percentile(denoised, 85)) >= 127.0 else cv2.THRESH_BINARY
    )
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresh_type,
        PREPROCESS_SKEW_ADAPTIVE_BLOCK_SIZE,
        PREPROCESS_SKEW_ADAPTIVE_C,
    )
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)

    # Connect characters horizontally into text-line bands (width-scaled for small/large scans).
    kx = max(15, min(45, (gray.shape[1] // 40) | 1))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3))
    dilated = cv2.dilate(cleaned, horiz_kernel, iterations=1)

    # Primary estimator: Hough line segments on dilated text-line edges.
    edges = cv2.Canny(dilated, 50, 150)
    min_line_len = max(25, gray.shape[1] // 8)
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=30,
        minLineLength=min_line_len,
        maxLineGap=15,
    )

    hough_angles: list[float] = []
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = (int(v) for v in line)
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0 and dy == 0:
                continue
            if dx < 0:
                dx, dy = -dx, -dy
            deg = math.degrees(math.atan2(dy, dx))
            if abs(deg) <= max_angle:
                hough_angles.append(deg)

    if len(hough_angles) >= 3:
        return float(np.median(hough_angles))

    # Fallback estimator: minAreaRect on elongated text-line components.
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect_angles: list[float] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 40.0:
            continue
        (_, _), (w, h), raw_angle = cv2.minAreaRect(cnt)
        if min(w, h) <= 0 or max(w, h) / min(w, h) < 2.0:
            continue
        norm_angle = _normalize_rect_angle(w, h, raw_angle)
        if abs(norm_angle) <= max_angle:
            rect_angles.append(norm_angle)

    if rect_angles:
        return float(np.median(rect_angles))

    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 10:
        return 0.0
    xy_coords = coords[:, ::-1].astype(np.float32)
    (_, _), (w, h), raw_angle = cv2.minAreaRect(xy_coords)
    fallback_angle = _normalize_rect_angle(w, h, raw_angle)
    return fallback_angle if abs(fallback_angle) <= max_angle else 0.0


def deskew_image(
    image: np.ndarray,
    angle: float | None = None,
    min_angle: float = PREPROCESS_DESKEW_MIN_ANGLE,
    max_angle: float = PREPROCESS_DESKEW_MAX_ANGLE,
) -> tuple[np.ndarray, float]:
    """Rotate an image to correct text skew while expanding bounds to avoid clipping.

    Args:
        image: Input BGR or grayscale image.
        angle: Optional explicit correction angle in degrees. Estimated if None.
        min_angle: Minimum absolute angle (degrees) required to perform rotation.
        max_angle: Maximum absolute angle (degrees) allowed for rotation.

    Returns:
        Tuple of (deskewed_image, applied_angle_degrees).

    Raises:
        ValueError: If explicit angle is non-finite or thresholds are invalid.
    """
    valid = _validate_image(image)
    if isinstance(min_angle, bool) or min_angle < 0.0:
        raise ValueError(f"min_angle must be >= 0, got {min_angle}.")
    if isinstance(max_angle, bool) or not (0.0 < max_angle <= 90.0):
        raise ValueError(f"max_angle must be in (0, 90], got {max_angle}.")

    if angle is None:
        estimated = estimate_skew_angle(valid, max_angle=max_angle)
    else:
        if isinstance(angle, bool) or not math.isfinite(float(angle)):
            raise ValueError(f"angle must be a finite number, got {angle!r}.")
        estimated = float(angle)

    if abs(estimated) < min_angle or abs(estimated) > max_angle:
        return valid.copy(), 0.0

    height, width = valid.shape[:2]
    center = (width / 2.0, height / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, estimated, 1.0)

    cos_val = abs(rot_matrix[0, 0])
    sin_val = abs(rot_matrix[0, 1])
    new_width = int(math.ceil((height * sin_val) + (width * cos_val)))
    new_height = int(math.ceil((height * cos_val) + (width * sin_val)))

    rot_matrix[0, 2] += (new_width / 2.0) - center[0]
    rot_matrix[1, 2] += (new_height / 2.0) - center[1]

    rotated = cv2.warpAffine(
        valid,
        rot_matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, estimated


def apply_adaptive_threshold(
    image: np.ndarray,
    block_size: int = PREPROCESS_ADAPTIVE_BLOCK_SIZE,
    c_value: int = PREPROCESS_ADAPTIVE_C,
    method: str = "gaussian",
) -> np.ndarray:
    """Binarize a receipt image using adaptive thresholding for uneven lighting.

    Args:
        image: Input grayscale or BGR image.
        block_size: Odd neighborhood size >= 3.
        c_value: Constant subtracted from local weighted mean.
        method: Adaptive method ('gaussian' or 'mean').

    Returns:
        Binary uint8 image (0 and 255) with dark text on light background.

    Raises:
        ValueError: If block_size or method is invalid.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"block_size must be an odd integer >= 3, got {block_size}.")
    if isinstance(c_value, bool):
        raise ValueError("c_value must be numeric, not bool.")

    normalized_method = method.strip().lower()
    if normalized_method == "gaussian":
        adaptive_flag = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    elif normalized_method == "mean":
        adaptive_flag = cv2.ADAPTIVE_THRESH_MEAN_C
    else:
        raise ValueError(
            f"Unsupported adaptive threshold method '{method}'; expected 'gaussian' or 'mean'."
        )

    gray = to_grayscale(image)
    return cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_flag,
        cv2.THRESH_BINARY,
        block_size,
        int(c_value),
    )


def preprocess_image(
    image: np.ndarray,
    *,
    apply_perspective_crop: bool = True,
    denoise_method: str = "combined",
    apply_deskew: bool = True,
    threshold_block_size: int = PREPROCESS_ADAPTIVE_BLOCK_SIZE,
    threshold_c: int = PREPROCESS_ADAPTIVE_C,
) -> PreprocessResult:
    """Run the full OpenCV preprocessing pipeline on a receipt image array.

    Pipeline order:
        1. Contour-based receipt crop with 4-point perspective correction
        2. Grayscale conversion
        3. Denoising
        4. Deskewing
        5. Adaptive thresholding

    Args:
        image: Raw BGR or grayscale receipt image.
        apply_perspective_crop: Whether to attempt contour-based perspective cropping.
        denoise_method: Denoising method passed to denoise_image.
        apply_deskew: Whether to estimate and correct text skew.
        threshold_block_size: Odd block size for adaptive thresholding.
        threshold_c: Constant C for adaptive thresholding.

    Returns:
        PreprocessResult containing intermediate and final images plus metadata.
    """
    original = _validate_image(image, min_dim=PREPROCESS_MIN_DIMENSION).copy()

    if apply_perspective_crop:
        cropped, perspective_applied, contour_points = crop_receipt_with_perspective(original)
    else:
        cropped, perspective_applied, contour_points = original.copy(), False, None

    grayscale = to_grayscale(cropped)
    denoised = denoise_image(grayscale, method=denoise_method)

    if apply_deskew:
        deskewed, skew_angle = deskew_image(denoised)
    else:
        deskewed, skew_angle = denoised.copy(), 0.0

    thresholded = apply_adaptive_threshold(
        deskewed,
        block_size=threshold_block_size,
        c_value=threshold_c,
    )

    logger.debug(
        "Preprocessed image shape=%s -> output=%s perspective=%s skew=%.2f deg",
        original.shape,
        thresholded.shape,
        perspective_applied,
        skew_angle,
    )
    return PreprocessResult(
        original=original,
        cropped=cropped,
        grayscale=grayscale,
        denoised=denoised,
        deskewed=deskewed,
        thresholded=thresholded,
        skew_angle=skew_angle,
        perspective_applied=perspective_applied,
        contour_points=contour_points,
    )


def preprocess_file(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    apply_perspective_crop: bool = True,
    denoise_method: str = "combined",
    apply_deskew: bool = True,
) -> PreprocessResult:
    """Load an image file, preprocess it, and optionally write the thresholded result.

    Args:
        input_path: Path to source image.
        output_path: Optional path to save the final thresholded image.
        apply_perspective_crop: Whether to run contour-based perspective cropping.
        denoise_method: Denoising algorithm name.
        apply_deskew: Whether to estimate and correct skew.

    Returns:
        PreprocessResult for the processed file.
    """
    raw = load_image(input_path)
    result = preprocess_image(
        raw,
        apply_perspective_crop=apply_perspective_crop,
        denoise_method=denoise_method,
        apply_deskew=apply_deskew,
    )
    if output_path is not None:
        save_image(result.thresholded, output_path)
    return result


def create_before_after_comparison(
    before: np.ndarray,
    after: np.ndarray,
    label_before: str = "BEFORE",
    label_after: str = "AFTER",
    target_height: int = 800,
) -> np.ndarray:
    """Create a side-by-side comparison image with headers for visual inspection.

    Args:
        before: Original input image.
        after: Preprocessed output image.
        label_before: Header label for the left panel.
        label_after: Header label for the right panel.
        target_height: Common panel height in pixels.

    Returns:
        Combined BGR side-by-side comparison image.
    """
    valid_before = _validate_image(before)
    valid_after = _validate_image(after)

    def _to_bgr(img: np.ndarray) -> np.ndarray:
        """Convert 2D or multi-channel image arrays to 3-channel BGR."""
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 1:
            return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def _resize_to_height(img: np.ndarray, height_px: int) -> np.ndarray:
        """Proportionally resize an image to target height."""
        h, w = img.shape[:2]
        scale = height_px / float(h)
        new_w = max(1, int(round(w * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        return cv2.resize(img, (new_w, height_px), interpolation=interp)

    left = _resize_to_height(_to_bgr(valid_before), target_height)
    right = _resize_to_height(_to_bgr(valid_after), target_height)

    header_h = 44
    divider_w = 8
    left_header = np.full((header_h, left.shape[1], 3), 35, dtype=np.uint8)
    right_header = np.full((header_h, right.shape[1], 3), 35, dtype=np.uint8)
    cv2.putText(
        left_header, label_before, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2
    )
    cv2.putText(
        right_header, label_after, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (140, 255, 140), 2
    )

    left_panel = np.vstack([left_header, left])
    right_panel = np.vstack([right_header, right])
    divider = np.full((left_panel.shape[0], divider_w, 3), 90, dtype=np.uint8)
    return np.hstack([left_panel, divider, right_panel])


def save_before_after_samples(
    image_paths: list[Path],
    output_dir: Path = SAMPLES_DIR,
    limit: int = 5,
) -> list[dict[str, str | float | bool]]:
    """Process sample receipt images and save before, after, and comparison PNGs.

    Args:
        image_paths: List of input receipt image paths.
        output_dir: Destination directory for sample outputs.
        limit: Maximum number of samples to save (must be >= 1).

    Returns:
        List of metadata dictionaries describing saved sample files.

    Raises:
        ValueError: If limit is not a positive integer.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive integer >= 1, got {limit!r}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, str | float | bool]] = []

    for idx, src_path in enumerate(image_paths[:limit], start=1):
        result = preprocess_file(src_path)
        stem = f"sample_{idx:02d}_{src_path.stem}"
        before_path = output_dir / f"{stem}_before.png"
        after_path = output_dir / f"{stem}_after.png"
        comp_path = output_dir / f"{stem}_comparison.png"

        save_image(result.original, before_path)
        save_image(result.thresholded, after_path)
        comparison = create_before_after_comparison(result.original, result.thresholded)
        save_image(comparison, comp_path)

        summaries.append(
            {
                "source": str(src_path),
                "before": str(before_path),
                "after": str(after_path),
                "comparison": str(comp_path),
                "perspective_applied": result.perspective_applied,
                "skew_angle": round(result.skew_angle, 2),
            }
        )
        logger.info(
            "Saved sample %d (%s): perspective=%s skew=%.2f deg",
            idx,
            src_path.name,
            result.perspective_applied,
            result.skew_angle,
        )
    return summaries


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to preprocess receipt images and save before/after samples."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Run OpenCV preprocessing on receipt images and save before/after samples."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=IMAGES_DIR,
        help="Directory containing input receipt images.",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=SAMPLES_DIR,
        help="Directory to write before/after sample comparisons.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=PREPROCESS_SAMPLE_COUNT,
        help="Number of sample images to export.",
    )
    args = parser.parse_args(argv)
    if args.limit < 1:
        logger.error("--limit must be >= 1, got %d.", args.limit)
        return 1

    image_paths = sorted(
        p for p in args.input_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )
    if not image_paths:
        logger.error("No receipt images found in %s.", args.input_dir)
        return 1

    summaries = save_before_after_samples(
        image_paths=image_paths,
        output_dir=args.samples_dir,
        limit=args.limit,
    )
    logger.info("Completed preprocessing for %d sample(s) into %s.", len(summaries), args.samples_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
