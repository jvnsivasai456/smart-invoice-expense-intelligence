"""Unit and integration tests for main.InvoicePipeline and CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from config import IMAGES_DIR, resolve_tesseract_cmd
from db.database import DatabaseManager
from main import (
    InvoicePipeline,
    PipelineError,
    PipelineItemResult,
    PipelineSummary,
    infer_category,
    main as pipeline_main,
)
from nlp.extract import ExtractedInvoice, ExtractedLineItem
from vision.ocr import OCREngine, OCRError, OCRResult
from vision.preprocess import save_image


def _render_text_image(lines: list[str], out_path: Path) -> Path:
    """Render a clean synthetic receipt PNG with arbitrary text lines for testing."""
    height = 70 + len(lines) * 44
    img = np.full((height, 760, 3), 248, dtype=np.uint8)
    y = 48
    for line in lines:
        cv2.putText(
            img,
            line,
            (32, y),
            cv2.FONT_HERSHEY_DUPLEX,
            0.78,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
        y += 44
    return save_image(img, out_path)


def test_infer_category_covers_all_categories_and_edge_cases() -> None:
    """Verify rule-based category inference across all 5 categories and edge cases."""
    food = ExtractedInvoice(
        vendor="STARBUCKS COFFEE",
        items=[ExtractedLineItem(description="Caffe Latte", quantity=1, unit_price=5.25, line_total=5.25)],
    )
    travel = ExtractedInvoice(
        vendor="DELTA AIR LINES",
        items=[ExtractedLineItem(description="Flight SFO-LAX", quantity=1, unit_price=245.0, line_total=245.0)],
    )
    office = ExtractedInvoice(
        vendor="STAPLES OFFICE",
        items=[ExtractedLineItem(description="Copy Paper Ream", quantity=2, unit_price=9.5, line_total=19.0)],
    )
    utilities = ExtractedInvoice(
        vendor="a UTILITY",
        items=[ExtractedLineItem(description="Water Supply Base", quantity=1, unit_price=42.5, line_total=42.5)],
    )
    fedex_other = ExtractedInvoice(
        vendor="FEDEX OFFICE",
        items=[ExtractedLineItem(description="Express Parcel", quantity=1, unit_price=26.8, line_total=26.8)],
    )
    unknown = ExtractedInvoice(
        vendor="ACME CONSULTING",
        items=[ExtractedLineItem(description="Advisory Retainer", quantity=1, unit_price=500.0, line_total=500.0)],
    )
    uber_eats = ExtractedInvoice(
        vendor="UBER EATS",
        items=[ExtractedLineItem(description="Chicken Bowl", quantity=1, unit_price=14.0, line_total=14.0)],
    )
    southwest = ExtractedInvoice(
        vendor="SOUTHWEST AIRLINES",
        items=[ExtractedLineItem(description="Boarding Pass SFO-DAL", quantity=1, unit_price=220.0, line_total=220.0)],
    )
    doordash = ExtractedInvoice(
        vendor="DOORDASH",
        items=[ExtractedLineItem(description="Lunch Order", quantity=1, unit_price=18.5, line_total=18.5)],
    )
    gel_pen = ExtractedInvoice(
        vendor="MUJI",
        items=[ExtractedLineItem(description="Black Gel Pen", quantity=2, unit_price=2.5, line_total=5.0)],
    )

    assert infer_category(food) == "food"
    assert infer_category(travel) == "travel"
    assert infer_category(office) == "office"
    assert infer_category(utilities) == "utilities"
    assert infer_category(fedex_other) == "other"
    assert infer_category(unknown) == "other"
    assert infer_category(uber_eats) == "food"
    assert infer_category(southwest) == "travel"
    assert infer_category(doordash) == "food"
    assert infer_category(gel_pen) == "office"
    assert infer_category(ExtractedInvoice()) == "other"

    with pytest.raises(ValueError):
        infer_category("not_an_extracted_invoice")  # type: ignore[arg-type]


def test_pipeline_single_image_real_ocr_and_db_persistence(tmp_path: Path) -> None:
    """Integration test: process a real synthetic receipt image into SQLite DB."""
    if resolve_tesseract_cmd() is None:
        pytest.skip("Tesseract OCR binary not available in test environment.")

    db_file = tmp_path / "single_test.db"
    pipeline = InvoicePipeline(db_path=db_file)
    result = pipeline.process_image(IMAGES_DIR / "receipt_01.png")

    assert isinstance(result, PipelineItemResult)
    assert result.success is True
    assert result.error is None
    assert result.invoice_id is not None
    assert result.vendor == "STARBUCKS COFFEE"
    assert result.category == "food"
    assert result.invoice_date == "2026-10-02"
    assert result.invoice_number == "INV-1001"
    assert result.total == pytest.approx(15.39)
    assert result.item_count == 2
    assert result.ocr_confidence is not None and result.ocr_confidence > 50.0

    # Verify persisted SQLite state via DatabaseManager
    db = DatabaseManager(db_path=db_file)
    fetched = db.get_invoice(result.invoice_id)
    assert fetched is not None
    assert fetched.total == pytest.approx(15.39)
    assert fetched.tax == pytest.approx(1.14)
    assert fetched.subtotal == pytest.approx(14.25)
    assert fetched.image_path == "data/images/receipt_01.png"
    assert len(fetched.items) == 2

    details = db.get_invoices_with_details()
    assert len(details) == 1
    assert details[0]["vendor_name"] == "STARBUCKS COFFEE"
    assert details[0]["category_name"] == "food"
    assert details[0]["item_count"] == 2


def test_pipeline_batch_mixed_valid_corrupt_and_unextractable_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify batch processing isolates corrupt, empty-OCR, and incomplete receipts."""
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()

    # 1. Valid food receipt
    valid_food = _render_text_image(
        [
            "BLUE BOTTLE COFFEE",
            "Invoice: BB-101",
            "Date: 2026-10-12",
            "Pour Over Coffee 2 $12.00",
            "TAX: $0.96",
            "TOTAL: $12.96",
        ],
        batch_dir / "01_valid_food.png",
    )
    # 2. Corrupt image bytes
    corrupt_img = batch_dir / "02_corrupt.png"
    corrupt_img.write_bytes(b"not a valid png image")

    # 3. Blank image yielding empty OCR text
    blank_img = save_image(np.full((120, 240, 3), 255, dtype=np.uint8), batch_dir / "03_blank.png")

    # 4. Unextractable required fields (missing date and total)
    missing_fields_img = save_image(
        np.full((120, 240, 3), 240, dtype=np.uint8),
        batch_dir / "04_missing_fields.png",
    )

    # 5. Valid receipt with no tax line (should default tax=0.0 cleanly)
    valid_no_tax = save_image(
        np.full((120, 240, 3), 240, dtype=np.uint8),
        batch_dir / "05_valid_no_tax.png",
    )

    # 6. Non-image file in directory must be ignored
    (batch_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    def _mock_recognize_file(
        _self: OCREngine,
        image_path: Path | str,
        *,
        preprocess: bool = True,
        preprocess_stage: str | None = None,
    ) -> OCRResult:
        """Return deterministic OCR outputs or errors per test image path."""
        p = Path(image_path)
        if p == corrupt_img:
            raise OCRError("Could not decode corrupt image")
        if p == blank_img:
            return OCRResult(text="", confidence=0.0, preprocessed=preprocess)
        if p == missing_fields_img:
            return OCRResult(
                text="MYSTERY STORE\nTHANK YOU",
                confidence=40.0,
                preprocessed=preprocess,
            )
        if p == valid_food:
            return OCRResult(
                text=(
                    "BLUE BOTTLE COFFEE\n"
                    "Invoice: BB-101\n"
                    "Date: 2026-10-12\n"
                    "Pour Over Coffee 2 $12.00\n"
                    "TAX: $0.96\n"
                    "TOTAL: $12.96"
                ),
                confidence=92.5,
                preprocessed=preprocess,
            )
        if p == valid_no_tax:
            return OCRResult(
                text=(
                    "ADOBE SYSTEMS\n"
                    "Date: Oct 27, 2026\n"
                    "Creative Cloud Plan 1 $59.99\n"
                    "TOTAL: $59.99"
                ),
                confidence=89.0,
                preprocessed=preprocess,
            )
        raise AssertionError(f"Unexpected file passed to OCR: {p}")

    monkeypatch.setattr(OCREngine, "recognize_file", _mock_recognize_file)

    with DatabaseManager(db_path=":memory:") as mem_db:
        pipeline = InvoicePipeline(db_manager=mem_db)
        summary = pipeline.process_directory(batch_dir)

        assert isinstance(summary, PipelineSummary)
        assert summary.total_files == 5
        assert summary.succeeded == 2
        assert summary.failed == 3
        assert len(summary.inserted_ids) == 2
        assert len(summary.failed_items) == 3

        by_name = {Path(r.image_path).name: r for r in summary.results}
        assert by_name["01_valid_food.png"].success is True
        assert by_name["01_valid_food.png"].category == "food"
        assert by_name["02_corrupt.png"].success is False
        assert "corrupt" in (by_name["02_corrupt.png"].error or "").lower()
        assert by_name["03_blank.png"].success is False
        assert "empty" in (by_name["03_blank.png"].error or "").lower()
        assert by_name["04_missing_fields.png"].success is False
        assert "invoice_date" in (by_name["04_missing_fields.png"].error or "")
        assert "total" in (by_name["04_missing_fields.png"].error or "")
        assert by_name["05_valid_no_tax.png"].success is True
        assert by_name["05_valid_no_tax.png"].category == "office"

        # DB should contain ONLY the 2 valid invoices and 2 vendors (no orphan 'MYSTERY STORE')
        invoices = mem_db.list_invoices()
        assert len(invoices) == 2
        vendors = mem_db.list_vendors()
        assert {v.name for v in vendors} == {"BLUE BOTTLE COFFEE", "ADOBE SYSTEMS"}
        no_tax_inv = next(inv for inv in invoices if inv.invoice_date == "2026-10-27")
        assert no_tax_inv.tax == pytest.approx(0.0)
        assert no_tax_inv.total == pytest.approx(59.99)


def test_pipeline_validation_error_paths_and_custom_classifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify argument validation, missing file/dir handling, recursive mode, and hooks."""
    with pytest.raises(ValueError):
        InvoicePipeline(preprocess="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InvoicePipeline(auto_initialize_db="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InvoicePipeline(preprocess_stage="blur")
    with pytest.raises(ValueError):
        InvoicePipeline(db_manager="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InvoicePipeline(ocr_engine="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InvoicePipeline(category_classifier="not_callable")  # type: ignore[arg-type]
    with pytest.raises(PipelineError):
        InvoicePipeline(db_path=tmp_path)  # Directory cannot be opened as SQLite file

    pipeline = InvoicePipeline(
        db_path=tmp_path / "validation.db",
        category_classifier=lambda _ext: "custom_travel",
    )

    with pytest.raises(ValueError):
        pipeline.process_image("")
    with pytest.raises(ValueError):
        pipeline.process_image(123)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        pipeline.process_directory(tmp_path / "does_not_exist")
    with pytest.raises(ValueError):
        pipeline.process_directory(tmp_path, limit=0)
    with pytest.raises(ValueError):
        pipeline.process_directory(tmp_path, recursive="yes")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        pipeline.process_path(tmp_path / "missing.png")

    missing_res = pipeline.process_image(tmp_path / "missing_single.png")
    assert missing_res.success is False
    assert "not found" in (missing_res.error or "").lower()

    empty_dir = tmp_path / "empty_imgs"
    empty_dir.mkdir()
    empty_summary = pipeline.process_directory(empty_dir)
    assert empty_summary.total_files == 0
    assert empty_summary.succeeded == 0

    # Recursive scan + custom category classifier + limit
    sub_dir = empty_dir / "nested"
    sub_dir.mkdir()
    img1 = save_image(np.full((60, 120, 3), 245, dtype=np.uint8), sub_dir / "a.png")
    save_image(np.full((60, 120, 3), 245, dtype=np.uint8), sub_dir / "b.png")

    monkeypatch.setattr(
        OCREngine,
        "recognize_file",
        lambda _self, _p, **_kw: OCRResult(
            text="UBER TRIP\nDate: 2026-10-04\nTOTAL: $25.00",
            confidence=95.0,
        ),
    )

    rec_summary = pipeline.process_path(empty_dir, recursive=True, limit=1)
    assert rec_summary.total_files == 1
    assert rec_summary.succeeded == 1
    assert rec_summary.results[0].image_path == str(img1)
    assert rec_summary.results[0].category == "custom_travel"


def test_pipeline_cli_entrypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify CLI execution for single file, directory batch, and failure exit codes."""
    img_dir = tmp_path / "cli_images"
    img_dir.mkdir()
    img_a = save_image(np.full((60, 120, 3), 245, dtype=np.uint8), img_dir / "r1.png")
    img_b = save_image(np.full((60, 120, 3), 245, dtype=np.uint8), img_dir / "r2.png")
    db_file = tmp_path / "cli_invoices.db"

    def _mock_recognize_file(
        _self: OCREngine,
        image_path: Path | str,
        **_kwargs: Any,
    ) -> OCRResult:
        """Return valid OCR text for img_a and empty text for img_b."""
        if Path(image_path) == img_a:
            return OCRResult(
                text="STARBUCKS COFFEE\nDate: 2026-10-02\nTOTAL: $15.39",
                confidence=91.0,
            )
        return OCRResult(text="", confidence=0.0)

    monkeypatch.setattr(OCREngine, "recognize_file", _mock_recognize_file)

    with caplog.at_level("INFO"):
        exit_code = pipeline_main(
            ["--input", str(img_dir), "--db", str(db_file), "--log-level", "INFO"]
        )
    assert exit_code == 0
    assert "processed=2 inserted=1 failed=1" in caplog.text

    # Single-file CLI run
    single_db = tmp_path / "single_cli.db"
    assert pipeline_main(["--input", str(img_a), "--db", str(single_db)]) == 0
    assert len(DatabaseManager(db_path=single_db).list_invoices()) == 1

    # All-failed run returns 1
    all_fail_db = tmp_path / "fail_cli.db"
    assert pipeline_main(["--input", str(img_b), "--db", str(all_fail_db)]) == 1

    # Missing input path, empty strings, empty dir, and invalid limit return 1
    assert pipeline_main(["--input", str(tmp_path / "missing"), "--db", str(db_file)]) == 1
    assert pipeline_main(["--input", "", "--db", str(db_file)]) == 1
    assert pipeline_main(["--input", str(img_dir), "--db", ""]) == 1
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert pipeline_main(["--input", str(empty_dir), "--db", str(db_file)]) == 1
    assert pipeline_main(["--input", str(img_dir), "--db", str(db_file), "--limit", "0"]) == 1

    # Verify --no-preprocess and --preprocess-stage flags propagate cleanly
    seen_flags: list[tuple[bool, str | None]] = []

    def _capture_flags(
        _self: OCREngine,
        image_path: Path | str,
        *,
        preprocess: bool = True,
        preprocess_stage: str | None = None,
    ) -> OCRResult:
        """Record preprocessing flags passed by the CLI."""
        seen_flags.append((preprocess, preprocess_stage))
        return OCRResult(
            text="STARBUCKS COFFEE\nDate: 2026-10-02\nTOTAL: $15.39",
            confidence=91.0,
        )

    monkeypatch.setattr(OCREngine, "recognize_file", _capture_flags)
    flags_db = tmp_path / "flags_cli.db"
    assert (
        pipeline_main(
            [
                "--input",
                str(img_a),
                "--db",
                str(flags_db),
                "--no-preprocess",
                "--preprocess-stage",
                "thresholded",
            ]
        )
        == 0
    )
    assert seen_flags == [(False, "thresholded")]


def test_pipeline_orphan_prevention_on_validation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify failed Invoice domain validation leaves no orphan vendor/category rows."""
    import main as main_mod

    img = save_image(np.full((60, 120, 3), 245, dtype=np.uint8), tmp_path / "bad_date.png")
    monkeypatch.setattr(
        OCREngine,
        "recognize_file",
        lambda _self, _p, **_kw: OCRResult(text="ORPHAN CORP", confidence=90.0),
    )
    monkeypatch.setattr(
        main_mod,
        "extract_invoice_fields",
        lambda _text: ExtractedInvoice(
            vendor="ORPHAN CORP",
            invoice_date="2026-02-30",
            total=10.0,
        ),
    )

    with DatabaseManager(db_path=":memory:") as mem_db:
        pipeline = InvoicePipeline(
            db_manager=mem_db,
            category_classifier=lambda _ext: "ephemeral_category",
        )
        res = pipeline.process_image(img)
        assert res.success is False
        assert "invoice_date" in (res.error or "").lower()
        assert mem_db.list_vendors() == []
        assert mem_db.get_category_by_name("ephemeral_category") is None
        assert mem_db.list_invoices() == []


def test_pipeline_real_ocr_batch_with_corrupt_tiny_and_blank_images(tmp_path: Path) -> None:
    """End-to-end unmocked batch isolation with real valid, corrupt, tiny, and blank images."""
    if resolve_tesseract_cmd() is None:
        pytest.skip("Tesseract OCR binary not available in test environment.")

    batch_dir = tmp_path / "real_batch"
    batch_dir.mkdir()
    (batch_dir / "01_valid.png").write_bytes((IMAGES_DIR / "receipt_01.png").read_bytes())
    (batch_dir / "02_corrupt.png").write_bytes(b"\x89PNG\r\n\x1a\ncorrupt_bytes")
    save_image(np.full((5, 5, 3), 255, dtype=np.uint8), batch_dir / "03_tiny.png")
    save_image(np.full((200, 200, 3), 255, dtype=np.uint8), batch_dir / "04_blank.png")

    db_file = tmp_path / "real_batch.db"
    pipeline = InvoicePipeline(db_path=db_file)
    summary = pipeline.process_directory(batch_dir)

    assert summary.total_files == 4
    assert summary.succeeded == 1
    assert summary.failed == 3
    by_name = {Path(r.image_path).name: r for r in summary.results}
    assert by_name["01_valid.png"].success is True
    assert by_name["01_valid.png"].vendor == "STARBUCKS COFFEE"
    assert by_name["02_corrupt.png"].success is False
    assert by_name["03_tiny.png"].success is False
    assert by_name["04_blank.png"].success is False
    assert len(DatabaseManager(db_path=db_file).list_invoices()) == 1


def test_pipeline_ml_classifier_and_rule_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify InvoicePipeline uses ML model when present and falls back when missing/corrupt."""
    from ml.predict import ExpenseClassifier
    from ml.train import train_and_evaluate

    img = save_image(np.full((60, 120, 3), 245, dtype=np.uint8), tmp_path / "ml_test.png")
    monkeypatch.setattr(
        OCREngine,
        "recognize_file",
        lambda _self, _p, **_kw: OCRResult(
            text="VERIZON WIRELESS\nDate: 2026-11-01\nUnlimited Data Plan 1 $85.00\nTOTAL: $85.00",
            confidence=92.0,
        ),
    )

    model_file = tmp_path / "pipeline_model.joblib"
    train_and_evaluate(
        samples_per_class=16,
        cv_folds=3,
        random_state=42,
        model_path=model_file,
        save_model=True,
        eval_labels_dir=None,
    )

    # 1. Valid trained model -> uses ML classifier
    ml_pipeline = InvoicePipeline(db_path=tmp_path / "ml.db", model_path=model_file)
    assert ml_pipeline.classifier_mode == "ml"
    assert isinstance(ml_pipeline.ml_classifier, ExpenseClassifier)
    ml_res = ml_pipeline.process_image(img)
    assert ml_res.success is True
    assert ml_res.category == "utilities"

    # 2. Missing model -> graceful fallback to infer_category
    with caplog.at_level("WARNING"):
        fallback_pipeline = InvoicePipeline(
            db_path=tmp_path / "fallback.db",
            model_path=tmp_path / "missing_model.joblib",
        )
    assert fallback_pipeline.classifier_mode == "rule_fallback"
    assert fallback_pipeline.ml_classifier is None
    assert "falling back to rule-based infer_category" in caplog.text
    fb_res = fallback_pipeline.process_image(img)
    assert fb_res.success is True
    assert fb_res.category == "utilities"

    # 3. Corrupt model -> graceful fallback to infer_category
    corrupt_model = tmp_path / "corrupt.joblib"
    corrupt_model.write_bytes(b"not a valid joblib file")
    corrupt_pipeline = InvoicePipeline(
        db_path=tmp_path / "corrupt_fb.db",
        model_path=corrupt_model,
    )
    assert corrupt_pipeline.classifier_mode == "rule_fallback"
    assert corrupt_pipeline.process_image(img).category == "utilities"

    # 4. Custom classifier takes precedence
    custom_pipeline = InvoicePipeline(
        db_path=tmp_path / "custom.db",
        model_path=model_file,
        category_classifier=lambda _ext: "other",
    )
    assert custom_pipeline.classifier_mode == "custom"
    assert custom_pipeline.process_image(img).category == "other"

    # 5. PredictionError inside ML inference is isolated per image without crashing batch
    from ml.predict import PredictionError, PredictionResult

    monkeypatch.setattr(
        ml_pipeline.ml_classifier,
        "predict_invoice",
        lambda _ext: (_ for _ in ()).throw(PredictionError("corrupt probability vector")),
    )
    err_res = ml_pipeline.process_image(img)
    assert err_res.success is False
    assert "corrupt probability vector" in (err_res.error or "")

    # 6. Low-confidence ML prediction emits a warning log
    monkeypatch.setattr(
        ml_pipeline.ml_classifier,
        "predict_invoice",
        lambda _ext: PredictionResult(
            category="other",
            confidence=0.21,
            probabilities={"other": 0.21},
            text="ambiguous",
            is_low_confidence=True,
        ),
    )
    with caplog.at_level("WARNING"):
        low_res = ml_pipeline.process_image(img)
    assert low_res.success is True
    assert low_res.category == "other"
    assert "Low ML category confidence" in caplog.text
