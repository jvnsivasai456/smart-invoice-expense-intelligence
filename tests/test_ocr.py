"""Unit and integration tests for vision.ocr and portable Tesseract resolution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pytesseract

import config
from config import IMAGES_DIR, LABELS_DIR, OCR_MIN_CONFIDENCE, resolve_tesseract_cmd
from vision.ocr import (
    OCRComparisonReport,
    OCREngine,
    OCRError,
    OCRResult,
    compare_ocr_preprocessing,
    compute_text_accuracy,
    format_comparison_table,
    main as ocr_main,
    parse_tesseract_data,
    run_ocr,
    run_ocr_on_file,
)
from vision.preprocess import load_image, save_image


def _fake_tesseract_dict(lines: list[list[tuple[str, float]]]) -> dict[str, list[Any]]:
    """Build a synthetic pytesseract Output.DICT payload for deterministic unit tests."""
    payload: dict[str, list[Any]] = {
        "block_num": [],
        "par_num": [],
        "line_num": [],
        "word_num": [],
        "left": [],
        "top": [],
        "width": [],
        "height": [],
        "conf": [],
        "text": [],
    }
    for line_idx, words in enumerate(lines, start=1):
        # Structural line entry with conf=-1 like real Tesseract Output.DICT
        payload["block_num"].append(1)
        payload["par_num"].append(1)
        payload["line_num"].append(line_idx)
        payload["word_num"].append(0)
        payload["left"].append(0)
        payload["top"].append(line_idx * 20)
        payload["width"].append(100)
        payload["height"].append(16)
        payload["conf"].append(-1)
        payload["text"].append("")
        for word_idx, (word_text, conf) in enumerate(words, start=1):
            payload["block_num"].append(1)
            payload["par_num"].append(1)
            payload["line_num"].append(line_idx)
            payload["word_num"].append(word_idx)
            payload["left"].append(word_idx * 30)
            payload["top"].append(line_idx * 20)
            payload["width"].append(25)
            payload["height"].append(16)
            payload["conf"].append(conf)
            payload["text"].append(word_text)
    return payload


def test_resolve_tesseract_cmd_portable_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Tesseract resolution checks explicit arg, env var, PATH, and returns None if absent."""
    fake_exe = tmp_path / "tesseract.exe"
    fake_exe.write_text("stub", encoding="utf-8")

    assert resolve_tesseract_cmd(fake_exe) == str(fake_exe)
    assert resolve_tesseract_cmd("   ") is None
    assert resolve_tesseract_cmd(tmp_path / "missing_tesseract.exe") is None

    monkeypatch.setenv("TESSERACT_CMD", str(fake_exe))
    assert resolve_tesseract_cmd() == str(fake_exe)

    # Clear env, PATH, and standard OS dirs to verify None return when unavailable
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(config.shutil, "which", lambda _name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty_local"))
    monkeypatch.setenv("PROGRAMFILES", str(tmp_path / "empty_pf"))
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path / "empty_pf86"))
    monkeypatch.setattr(config.Path, "home", staticmethod(lambda: tmp_path / "empty_home"))
    monkeypatch.setattr(config.Path, "is_file", lambda _self: False)
    assert resolve_tesseract_cmd() is None


def test_parse_tesseract_data_reconstruction_and_edge_cases() -> None:
    """Verify Tesseract dictionary parsing, line grouping, clamping, and error handling."""
    raw = _fake_tesseract_dict(
        [
            [("STARBUCKS", 96.0), ("COFFEE", 94.0), ("  ", 80.0)],
            [("TOTAL:", "90.0"), ("$15.39", 105.0)],  # type: ignore[list-item]
        ]
    )
    text, mean_conf, words = parse_tesseract_data(raw)
    assert text == "STARBUCKS COFFEE\nTOTAL: $15.39"
    assert len(words) == 4
    # 105.0 clamped to 100.0 -> (96 + 94 + 90 + 100) / 4 = 95.0
    assert mean_conf == pytest.approx(95.0)

    # Empty or all-negative confidences yield empty text and 0.0 confidence
    empty_text, empty_conf, empty_words = parse_tesseract_data({"text": [], "conf": []})
    assert empty_text == ""
    assert empty_conf == 0.0
    assert empty_words == []

    neg_only = parse_tesseract_data({"text": ["noise", ""], "conf": [-1, -1]})
    assert neg_only == ("", 0.0, [])

    # Malformed structures raise OCRError
    for bad in (
        "not_a_dict",
        {"text": ["hi"]},
        {"text": "hi", "conf": [90]},
        {"text": ["hi"], "conf": "90"},
    ):
        with pytest.raises(OCRError):
            parse_tesseract_data(bad)  # type: ignore[arg-type]


def test_compute_text_accuracy_and_rule_line_handling() -> None:
    """Verify character/word accuracy metrics, boundary cases, and validation."""
    assert compute_text_accuracy("", "") == (100.0, 100.0)
    assert compute_text_accuracy("HELLO", "") == (0.0, 0.0)
    assert compute_text_accuracy("", "HELLO") == (0.0, 0.0)

    gt = "ACME CAFE\n----------------------------------------\nTOTAL: $10.00"
    pred = "acme cafe\ntotal: $10.00"
    char_no_rules, word_no_rules = compute_text_accuracy(gt, pred, ignore_rule_lines=True)
    assert char_no_rules == pytest.approx(100.0)
    assert word_no_rules == pytest.approx(100.0)

    char_with_rules, word_with_rules = compute_text_accuracy(gt, pred, ignore_rule_lines=False)
    assert char_with_rules < 100.0
    assert word_with_rules < 100.0

    with pytest.raises(ValueError):
        compute_text_accuracy(123, "abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_text_accuracy("abc", None)  # type: ignore[arg-type]


def test_ocr_result_and_engine_validation_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OCRResult validation, OCREngine argument checks, and wrapped errors."""
    res = OCRResult(text="TOTAL $12.00", confidence=110.0)
    assert res.confidence == 100.0
    assert res.word_count == 0
    assert res.is_low_confidence is False

    low = OCRResult(text="x", confidence=OCR_MIN_CONFIDENCE - 1.0)
    assert low.is_low_confidence is True

    with pytest.raises(ValueError):
        OCRResult(text=123, confidence=80.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OCRResult(text="ok", confidence=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OCRResult(text="ok", confidence=float("nan"))

    for kwargs in (
        {"lang": ""},
        {"oem": 4},
        {"oem": True},
        {"psm": 14},
        {"psm": -1},
        {"preprocess_stage": "blur"},
        {"padding_px": -1},
        {"padding_px": True},
    ):
        with pytest.raises(ValueError):
            OCREngine(**kwargs)  # type: ignore[arg-type]

    sample_img = np.full((120, 200, 3), 240, dtype=np.uint8)
    bad_engine = OCREngine(tesseract_cmd=tmp_path / "missing_tesseract.exe")
    with pytest.raises(OCRError):
        bad_engine.recognize_image(sample_img, preprocess=False)

    with pytest.raises(ValueError):
        bad_engine.recognize_image(sample_img, preprocess="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bad_engine.recognize_image(sample_img, preprocess_stage="invalid")
    with pytest.raises(FileNotFoundError):
        bad_engine.recognize_file(tmp_path / "nonexistent.png")

    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"bad png bytes")
    with pytest.raises(OCRError):
        bad_engine.recognize_file(corrupt_path)

    # Wrap pytesseract errors cleanly as OCRError
    monkeypatch.setattr("vision.ocr.resolve_tesseract_cmd", lambda _cmd=None: "tesseract")

    def _raise_tesseract_error(*_args: Any, **_kwargs: Any) -> dict[str, list[Any]]:
        raise pytesseract.TesseractError(1, "boom")

    monkeypatch.setattr(pytesseract, "image_to_data", _raise_tesseract_error)
    mock_engine = OCREngine()
    with pytest.raises(OCRError):
        mock_engine.recognize_image(sample_img, preprocess=False)


def test_real_tesseract_ocr_improves_tilted_and_perspective_receipts() -> None:
    """Integration test: run real Tesseract OCR on synthetic receipts with/without preprocessing."""
    if resolve_tesseract_cmd() is None:
        pytest.skip("Tesseract OCR binary not available in test environment.")

    engine = OCREngine()
    # receipt_04 is 12.5-degree tilted PG&E ELECTRIC receipt
    r04_path = IMAGES_DIR / "receipt_04.png"
    r04_label = json.loads((LABELS_DIR / "receipt_04.json").read_text(encoding="utf-8"))

    raw_res = engine.recognize_file(r04_path, preprocess=False)
    prep_res = engine.recognize_file(r04_path, preprocess=True)

    assert raw_res.preprocessed is False
    assert prep_res.preprocessed is True
    assert prep_res.preprocess_stage == "deskewed"
    assert prep_res.source_path == str(r04_path)
    assert 0.0 <= prep_res.confidence <= 100.0
    assert prep_res.word_count > 5
    assert "PG&E" in prep_res.text.upper()
    assert "155.82" in prep_res.text

    _, raw_word_acc = compute_text_accuracy(r04_label["raw_text"], raw_res.text)
    _, prep_word_acc = compute_text_accuracy(r04_label["raw_text"], prep_res.text)
    assert prep_word_acc > raw_word_acc
    assert prep_res.confidence > raw_res.confidence

    # Also verify convenience wrappers and thresholded stage option
    img = load_image(IMAGES_DIR / "receipt_13.png")
    r13_deskew = run_ocr(img, preprocess=True, preprocess_stage="deskewed", engine=engine)
    r13_thresh = run_ocr_on_file(
        IMAGES_DIR / "receipt_13.png",
        preprocess=True,
        preprocess_stage="thresholded",
        engine=engine,
    )
    assert "AMAZON BUSINESS" in r13_deskew.text.upper()
    assert "AMAZON" in r13_thresh.text.upper()


def test_compare_ocr_preprocessing_real_subset() -> None:
    """Verify compare_ocr_preprocessing on real dataset images and table formatting."""
    if resolve_tesseract_cmd() is None:
        pytest.skip("Tesseract OCR binary not available in test environment.")

    report = compare_ocr_preprocessing(IMAGES_DIR, LABELS_DIR, limit=4)
    assert isinstance(report, OCRComparisonReport)
    assert report.count == 4
    assert report.mean_prep_word_accuracy > report.mean_raw_word_accuracy
    assert report.mean_prep_confidence > report.mean_raw_confidence

    table = format_comparison_table(report)
    assert "receipt_01" in table
    assert "receipt_04" in table
    assert "MEAN" in table


def test_compare_ocr_preprocessing_and_cli_20_images_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify 20-image evaluation, error paths, and CLI table output deterministically."""
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    # Create 20 lightweight synthetic images + labels
    base_img = np.full((80, 160, 3), 245, dtype=np.uint8)
    for idx in range(1, 21):
        stem = f"r_{idx:02d}"
        save_image(base_img, img_dir / f"{stem}.png")
        (lbl_dir / f"{stem}.json").write_text(
            json.dumps(
                {
                    "raw_text": f"VENDOR {idx}\nTOTAL $10.00",
                    "condition": "clean" if idx % 2 == 0 else "tilted",
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr("vision.ocr.resolve_tesseract_cmd", lambda _cmd=None: "tesseract")

    def _mock_image_to_data(image: np.ndarray, **_kwargs: Any) -> dict[str, list[Any]]:
        # Preprocessed images arrive as 2D grayscale; raw arrives as 3D BGR
        if image.ndim == 2:
            return _fake_tesseract_dict([[("VENDOR", 95.0), ("1", 95.0)], [("TOTAL", 94.0), ("$10.00", 96.0)]])
        return _fake_tesseract_dict([[("VEND0R", 65.0)], [("TOTL", 60.0)]])

    monkeypatch.setattr(pytesseract, "image_to_data", _mock_image_to_data)

    exit_code = ocr_main(
        [
            "--images-dir",
            str(img_dir),
            "--labels-dir",
            str(lbl_dir),
            "--limit",
            "20",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "n=20" in captured
    assert "r_20" in captured
    assert "MEAN" in captured

    # CLI failure paths
    empty_dir = tmp_path / "empty_imgs"
    empty_dir.mkdir()
    assert ocr_main(["--images-dir", str(empty_dir), "--labels-dir", str(lbl_dir)]) == 1
    assert ocr_main(["--images-dir", str(img_dir), "--labels-dir", str(lbl_dir), "--limit", "0"]) == 1

    # Missing/corrupt label error path
    (lbl_dir / "r_01.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(OCRError):
        compare_ocr_preprocessing(img_dir, lbl_dir, limit=1)
