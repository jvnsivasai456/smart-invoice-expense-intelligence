"""Unit and integration tests for vision.preprocess and vision.synthetic_data."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config import IMAGES_DIR, LABELS_DIR, SAMPLES_DIR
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
    main as preprocess_main,
    order_contour_points,
    preprocess_file,
    preprocess_image,
    save_before_after_samples,
    save_image,
    to_grayscale,
)
from vision.synthetic_data import (
    DEFAULT_RECEIPT_SPECS,
    SyntheticReceiptSpec,
    generate_synthetic_dataset,
    render_synthetic_receipt,
)


def _make_text_canvas(
    width: int = 560,
    height: int = 360,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Create a white canvas with multi-line dark text, optionally rotated."""
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    lines = [
        "ACME COFFEE ROASTERS",
        "Invoice: INV-9001",
        "Date: 2026-10-15",
        "Espresso Double       $4.50",
        "Blueberry Muffin      $3.75",
        "TOTAL:                $8.25",
    ]
    for idx, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (40, 60 + idx * 46),
            cv2.FONT_HERSHEY_DUPLEX,
            0.78,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    if abs(angle_deg) > 0.01:
        rot_matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
        canvas = cv2.warpAffine(
            canvas,
            rot_matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return canvas


def test_to_grayscale_conversions_and_validation() -> None:
    """Verify grayscale conversion across BGR, BGRA, 1-ch, 2D, and invalid inputs."""
    bgr = np.full((40, 50, 3), (10, 120, 200), dtype=np.uint8)
    gray_bgr = to_grayscale(bgr)
    assert gray_bgr.shape == (40, 50)
    assert gray_bgr.dtype == np.uint8

    bgra = np.full((40, 50, 4), (10, 120, 200, 255), dtype=np.uint8)
    gray_bgra = to_grayscale(bgra)
    assert gray_bgra.shape == (40, 50)

    single_ch = np.full((30, 35, 1), 88, dtype=np.uint8)
    gray_1ch = to_grayscale(single_ch)
    assert gray_1ch.shape == (30, 35)
    assert int(gray_1ch[0, 0]) == 88

    already_2d = np.full((25, 30), 140, dtype=np.uint8)
    copied = to_grayscale(already_2d)
    copied[0, 0] = 0
    assert already_2d[0, 0] == 140  # Must return a copy, not a view

    for bad_input in (
        "not_an_array",
        np.array([], dtype=np.uint8),
        np.zeros((1, 1), dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.bool_),
        np.full((30, 30), np.nan, dtype=np.float32),
        np.full((30, 30), np.inf, dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            to_grayscale(bad_input)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        preprocess_image(np.full((15, 15, 3), 240, dtype=np.uint8))


def test_denoise_image_reduces_noise_across_methods() -> None:
    """Verify denoising reduces salt-and-pepper + Gaussian noise and validates args."""
    clean = to_grayscale(_make_text_canvas())
    rng = np.random.default_rng(7)
    noisy = clean.astype(np.float32) + rng.normal(0.0, 12.0, size=clean.shape).astype(np.float32)
    noisy_u8 = np.clip(noisy, 0, 255).astype(np.uint8)
    speckle_mask = rng.random(clean.shape)
    noisy_u8[speckle_mask < 0.01] = 0
    noisy_u8[speckle_mask > 0.99] = 255

    raw_mse = float(np.mean((noisy_u8.astype(np.float32) - clean.astype(np.float32)) ** 2))
    for method in ("combined", "bilateral", "median", "gaussian", "nlmeans"):
        denoised = denoise_image(noisy_u8, method=method)
        assert denoised.shape == clean.shape
        assert denoised.dtype == np.uint8
        denoised_mse = float(
            np.mean((denoised.astype(np.float32) - clean.astype(np.float32)) ** 2)
        )
        assert denoised_mse < raw_mse

    with pytest.raises(ValueError):
        denoise_image(noisy_u8, method="unknown")
    with pytest.raises(ValueError):
        denoise_image(noisy_u8, median_ksize=4)
    with pytest.raises(ValueError):
        denoise_image(noisy_u8, median_ksize=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        denoise_image(noisy_u8, gaussian_ksize=(4, 4))


def test_adaptive_threshold_handles_uneven_lighting() -> None:
    """Verify adaptive thresholding produces binary output even under shadow gradients."""
    clean = to_grayscale(_make_text_canvas())
    h, w = clean.shape
    gradient = np.linspace(0.45, 1.0, w, dtype=np.float32)[None, :]
    shadowed = np.clip(clean.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    for method in ("gaussian", "mean"):
        binary = apply_adaptive_threshold(shadowed, block_size=21, c_value=10, method=method)
        assert binary.shape == (h, w)
        assert binary.dtype == np.uint8
        assert set(np.unique(binary)).issubset({0, 255})
        # Paper background should stay predominantly white (255), text dark (0)
        assert float(np.mean(binary == 255)) > 0.80
        assert float(np.mean(binary == 0)) > 0.01

    with pytest.raises(ValueError):
        apply_adaptive_threshold(shadowed, block_size=20)
    with pytest.raises(ValueError):
        apply_adaptive_threshold(shadowed, block_size=1)
    with pytest.raises(ValueError):
        apply_adaptive_threshold(shadowed, c_value=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_adaptive_threshold(shadowed, method="otsu")


def test_order_contour_points_and_perspective_crop() -> None:
    """Verify contour point ordering, receipt contour detection, and 4-point warp."""
    pts = np.array([[500, 400], [100, 400], [500, 50], [100, 50]], dtype=np.float32)
    ordered = order_contour_points(pts)
    assert np.allclose(ordered, [[100, 50], [500, 50], [500, 400], [100, 400]])

    # Also accepts (4, 1, 2) OpenCV contour shape
    ordered_3d = order_contour_points(pts.reshape(4, 1, 2))
    assert np.allclose(ordered_3d, ordered)

    # Tilted trapezoid where argmin(x+y) and argmin(y-x) collide in naive heuristic
    tilted_quad = np.array([[300, 100], [450, 280], [250, 480], [120, 290]], dtype=np.float32)
    ordered_tilted = order_contour_points(tilted_quad)
    unique_vertices = {(float(x), float(y)) for x, y in ordered_tilted}
    assert len(unique_vertices) == 4
    assert np.allclose(ordered_tilted[0], [300.0, 100.0])

    with pytest.raises(ValueError):
        order_contour_points(np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        order_contour_points(np.array([[0, 0], [1, 0], [1, 1], [np.nan, 1]]))
    with pytest.raises(ValueError):
        four_point_perspective_transform(
            np.full((200, 200, 3), 255, dtype=np.uint8),
            np.array([[0, 0], [50, 50], [100, 100], [150, 150]], dtype=np.float32),
        )

    # Perspective receipt on dark desk
    spec = SyntheticReceiptSpec(
        receipt_id="persp_test",
        vendor="TEST CAFE",
        category="food",
        invoice_number="TC-01",
        iso_date="2026-10-01",
        display_date="2026-10-01",
        items=(("Coffee", 1, 4.50),),
        tax_rate=0.08,
        condition="perspective",
        angle_deg=9.0,
        seed=5,
    )
    img, _ = render_synthetic_receipt(spec)
    contour = find_receipt_contour(img)
    assert contour is not None and contour.shape == (4, 2)

    cropped, applied, found = crop_receipt_with_perspective(img)
    assert applied is True
    assert found is not None
    assert cropped.shape[0] < img.shape[0] and cropped.shape[1] < img.shape[1]

    # Full-frame shadowed receipt should NOT trigger false interior perspective crop
    shadow_spec = SyntheticReceiptSpec(
        receipt_id="shadow_test",
        vendor="TEST OFFICE",
        category="office",
        invoice_number="TO-01",
        iso_date="2026-10-01",
        display_date="2026-10-01",
        items=(("Paper", 2, 5.00),),
        tax_rate=0.08,
        condition="noisy_shadow",
        angle_deg=0.0,
        seed=6,
    )
    shadow_img, _ = render_synthetic_receipt(shadow_spec)
    _, shadow_applied, _ = crop_receipt_with_perspective(shadow_img)
    assert shadow_applied is False

    # Full-frame receipt containing a large interior bordered table should NOT crop to the table
    framed_receipt = np.full((900, 700, 3), 245, dtype=np.uint8)
    cv2.putText(framed_receipt, "ACME CORP INVOICE", (60, 70), cv2.FONT_HERSHEY_DUPLEX, 1.0, (20, 20, 20), 2)
    cv2.rectangle(framed_receipt, (50, 180), (650, 680), (25, 25, 25), 3)
    cv2.putText(framed_receipt, "TOTAL: $50.00", (60, 780), cv2.FONT_HERSHEY_DUPLEX, 0.9, (20, 20, 20), 2)
    _, table_cropped, _ = crop_receipt_with_perspective(framed_receipt)
    assert table_cropped is False

    # Uniform blank image has no receipt contour
    blank = np.full((200, 200, 3), 240, dtype=np.uint8)
    assert find_receipt_contour(blank) is None

    with pytest.raises(ValueError):
        find_receipt_contour(img, min_area_ratio=0.0)
    with pytest.raises(ValueError):
        four_point_perspective_transform(img, np.array([[10, 10], [10, 10], [10, 10], [10, 10]]))


@pytest.mark.parametrize("applied_tilt", [8.5, -10.5, 5.0, -25.0, 30.0])
def test_skew_estimation_and_deskew_correction(applied_tilt: float) -> None:
    """Verify skew estimation recovers tilt direction/magnitude and deskew levels text."""
    tilted = _make_text_canvas(width=700, height=450, angle_deg=applied_tilt)
    estimated = estimate_skew_angle(tilted)
    assert abs(estimated - (-applied_tilt)) <= 1.5

    deskewed, corrected_angle = deskew_image(tilted)
    assert abs(corrected_angle - (-applied_tilt)) <= 1.5
    residual = estimate_skew_angle(deskewed)
    assert abs(residual) <= 1.5


def test_skew_estimation_robust_to_uneven_shadow_and_edge_speckles() -> None:
    """Verify adaptive skew estimator ignores shadow gradients and deskew avoids border streaks."""
    for receipt_idx in (3, 9, 14, 18, 21):
        img = load_image(IMAGES_DIR / f"receipt_{receipt_idx:02d}.png")
        estimated = estimate_skew_angle(img)
        assert abs(estimated) <= 1.0, f"receipt_{receipt_idx:02d} false skew={estimated}"

    # Verify deskew_image keeps expanded margins free of mirrored text artifacts
    clean = _make_text_canvas(width=600, height=400, angle_deg=0.0)
    rotated, applied = deskew_image(clean, angle=7.0)
    assert applied == pytest.approx(7.0)
    assert int(np.min(rotated[:, -5:])) > 150


def test_deskew_skips_straight_images_and_validates_inputs() -> None:
    """Verify near-zero skew skips rotation and invalid angles raise ValueError."""
    straight = _make_text_canvas(angle_deg=0.0)
    out, angle = deskew_image(straight, min_angle=0.5)
    assert angle == 0.0
    assert out.shape == straight.shape

    with pytest.raises(ValueError):
        estimate_skew_angle(straight, max_angle=0.0)
    with pytest.raises(ValueError):
        deskew_image(straight, angle=float("nan"))
    with pytest.raises(ValueError):
        deskew_image(straight, angle=True)  # type: ignore[arg-type]


def test_image_io_and_full_preprocess_pipeline(tmp_path: Path) -> None:
    """Verify load_image, save_image, preprocess_image, preprocess_file, and samples."""
    sample = _make_text_canvas(angle_deg=6.0)
    src_path = tmp_path / "input_receipt.png"
    out_path = tmp_path / "nested" / "processed.png"

    saved_src = save_image(sample, src_path)
    assert saved_src.exists()
    loaded = load_image(src_path)
    assert loaded.shape == sample.shape

    result = preprocess_file(src_path, output_path=out_path)
    assert isinstance(result, PreprocessResult)
    assert out_path.exists()
    assert result.thresholded.ndim == 2
    assert set(np.unique(result.thresholded)).issubset({0, 255})
    assert abs(result.skew_angle - (-6.0)) <= 1.5

    comparison = create_before_after_comparison(result.original, result.thresholded)
    assert comparison.ndim == 3 and comparison.shape[2] == 3
    assert comparison.shape[1] > result.original.shape[1]

    summaries = save_before_after_samples([src_path], output_dir=tmp_path / "samples", limit=5)
    assert len(summaries) == 1
    assert Path(str(summaries[0]["comparison"])).exists()
    with pytest.raises(ValueError):
        save_before_after_samples([src_path], output_dir=tmp_path / "samples", limit=0)

    # Error paths for I/O
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does_not_exist.png")
    with pytest.raises(ValueError):
        load_image("   ")
    with pytest.raises(ValueError):
        save_image(sample, "  ")
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a valid png")
    with pytest.raises(PreprocessingError):
        load_image(corrupt)


def test_synthetic_dataset_generation_and_existing_artifacts(tmp_path: Path) -> None:
    """Verify synthetic dataset generator and saved Phase 2 repo artifacts."""
    out_imgs = tmp_path / "images"
    out_lbls = tmp_path / "labels"
    generated = generate_synthetic_dataset(
        images_dir=out_imgs,
        labels_dir=out_lbls,
        specs=DEFAULT_RECEIPT_SPECS[:3],
    )
    assert len(generated) == 3
    for entry in generated:
        assert entry["image"].exists()
        assert entry["label"].exists()
        payload = json.loads(entry["label"].read_text(encoding="utf-8"))
        assert payload["total"] == pytest.approx(payload["subtotal"] + payload["tax"], abs=0.02)

    bad_spec = SyntheticReceiptSpec(
        receipt_id="bad",
        vendor="X",
        category="other",
        invoice_number="1",
        iso_date="2026-10-01",
        display_date="2026-10-01",
        items=(("Item", 1, 1.0),),
        tax_rate=0.0,
        condition="invalid_mode",
    )
    with pytest.raises(ValueError):
        render_synthetic_receipt(bad_spec)

    # Verify Phase 2 generated dataset (>=20 images) and 5 before/after samples exist in repo
    repo_images = sorted(IMAGES_DIR.glob("*.png"))
    repo_labels = sorted(LABELS_DIR.glob("*.json"))
    sample_comparisons = sorted(SAMPLES_DIR.glob("*_comparison.png"))
    assert len(repo_images) >= 20
    assert len(repo_labels) == len(repo_images)
    assert len(sample_comparisons) == 5

    # Verify preprocessing succeeds across all repo images
    for img_path in repo_images:
        res = preprocess_image(load_image(img_path))
        assert res.thresholded.ndim == 2
        assert set(np.unique(res.thresholded)).issubset({0, 255})


def test_preprocess_cli_entrypoint(tmp_path: Path) -> None:
    """Verify CLI main() processes images into samples dir and returns 1 on empty dir."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert preprocess_main(["--input-dir", str(empty_dir), "--samples-dir", str(tmp_path / "s1")]) == 1

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    save_image(_make_text_canvas(angle_deg=4.0), in_dir / "sample_a.png")
    out_samples = tmp_path / "samples_out"
    exit_code = preprocess_main(
        ["--input-dir", str(in_dir), "--samples-dir", str(out_samples), "--limit", "1"]
    )
    assert exit_code == 0
    assert (out_samples / "sample_01_sample_a_before.png").exists()
    assert (out_samples / "sample_01_sample_a_after.png").exists()
    assert (out_samples / "sample_01_sample_a_comparison.png").exists()
    assert preprocess_main(["--input-dir", str(in_dir), "--samples-dir", str(out_samples), "--limit", "0"]) == 1
