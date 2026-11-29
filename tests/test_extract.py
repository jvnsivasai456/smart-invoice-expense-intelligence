"""Unit and integration tests for nlp.extract structured field extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import IMAGES_DIR, LABELS_DIR
from nlp.extract import (
    ExtractedInvoice,
    ExtractedLineItem,
    ExtractionError,
    evaluate_on_ground_truth_text,
    evaluate_on_ocr_images,
    extract_currency,
    extract_invoice_date,
    extract_invoice_fields,
    extract_invoice_number,
    extract_line_items,
    extract_noun_chunks,
    extract_totals,
    extract_vendor,
    format_evaluation_report,
    main as extract_main,
)


def test_extract_invoice_fields_complete_receipt() -> None:
    """Verify full structured extraction on noisy OCR receipt text."""
    ocr_text = (
        ":\n"
        "_ STAPLES OFFICE\n"
        "Invoice: ST-3309\n"
        "Date: Oct 06, 2026\n"
        "(TEM QTY AMOUNT\n"
        "Gel Pens 12pk 2 $22.50\n"
        "WirelessMouse 1 $29.95\n"
        "SUBTOTAL: $ 52.45\n"
        "TAX: $ 4.46\n"
        "TOTAL: $ 56.91\n"
        "THANK YOU FOR YOUR BUSINESS\n"
    )
    result = extract_invoice_fields(ocr_text)
    assert isinstance(result, ExtractedInvoice)
    assert result.vendor == "STAPLES OFFICE"
    assert result.invoice_number == "ST-3309"
    assert result.invoice_date == "2026-10-06"
    assert result.currency == "USD"
    assert result.subtotal == pytest.approx(52.45)
    assert result.tax == pytest.approx(4.46)
    assert result.total == pytest.approx(56.91)
    assert len(result.items) == 2
    assert result.items[0].description == "Gel Pens 12pk"
    assert result.items[0].quantity == 2.0
    assert result.items[0].unit_price == pytest.approx(11.25)
    assert result.items[0].line_total == pytest.approx(22.50)
    assert result.items[1].description == "WirelessMouse"
    assert result.items[1].line_total == pytest.approx(29.95)
    assert result.tokens
    assert result.pos_tags
    assert result.noun_chunks
    as_dict = result.to_dict()
    assert as_dict["vendor"] == "STAPLES OFFICE"
    assert len(as_dict["items"]) == 2


def test_extract_empty_and_invalid_inputs() -> None:
    """Verify empty text returns empty ExtractedInvoice and invalid types raise."""
    empty = extract_invoice_fields("   \n----\n  ")
    assert empty.vendor is None
    assert empty.total is None
    assert empty.items == []
    assert empty.currency == "USD"

    with pytest.raises(ValueError):
        extract_invoice_fields(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExtractedLineItem(description="   ", quantity=1, unit_price=1.0, line_total=1.0)
    with pytest.raises(ValueError):
        ExtractedLineItem(description="Coffee", quantity=0, unit_price=1.0, line_total=1.0)
    with pytest.raises(ValueError):
        ExtractedLineItem(description="Coffee", quantity=1, unit_price=-1.0, line_total=1.0)


def test_extract_date_formats_and_invalid_dates() -> None:
    """Verify normalization across ISO, US/EU numeric, and month-name date formats."""
    assert extract_invoice_date("Date: 2026-10-02") == "2026-10-02"
    assert extract_invoice_date("Date: 2026-10-01T14:22:00") == "2026-10-01"
    assert extract_invoice_date("Date: 10/04/2026") == "2026-10-04"
    assert extract_invoice_date("Issued: 21/10/2026") == "2026-10-21"
    assert extract_invoice_date("Date: Oct 08, 2026") == "2026-10-08"
    assert extract_invoice_date("Date: Oct 8th, 2026") == "2026-10-08"
    assert extract_invoice_date("Date: 08-Nov-2026") == "2026-11-08"
    assert extract_invoice_date("October 9, 2026") == "2026-10-09"
    assert extract_invoice_date("Tel: 01-02-03") is None
    assert extract_invoice_date("Date: 2026-02-30") is None
    assert extract_invoice_date("Date: 99/99/2026") is None


def test_extract_currency_invoice_number_and_totals_edge_cases() -> None:
    """Verify currency codes/symbols, invoice numbers, and totals guardrails."""
    assert extract_currency("Total: €42.50") == "EUR"
    assert extract_currency("Total: £19.99") == "GBP"
    assert extract_currency("Amount due: INR 500.00") == "INR"
    assert extract_currency("Plain receipt without symbol") == "USD"

    assert extract_invoice_number("invoice: PB-3905") == "PB-3905"
    assert extract_invoice_number("Receipt # 99812") == "99812"
    assert extract_invoice_number("Invoice #7") == "7"
    assert extract_invoice_number("Invoice 2026-10-01") is None
    assert extract_invoice_number("Invoice: Unknown") is None

    # Subtotal must not be captured as total; zero tax preserved; Total Items ignored
    text = (
        "Total Items: 3\n"
        "SUBTOTAL: $79.98\n"
        "TAX: $0.00\n"
        "GRAND TOTAL: $79.98\n"
    )
    sub, tax, total = extract_totals(text)
    assert sub == pytest.approx(79.98)
    assert tax == pytest.approx(0.0)
    assert total == pytest.approx(79.98)

    # Tax rate percentage must not be mistaken for the tax amount
    sub_r, tax_r, total_r = extract_totals(
        "SUBTOTAL: $50.00\nSales Tax 8.25%: $4.13\nTotal Savings: $5.00\nTOTAL: $54.13"
    )
    assert sub_r == pytest.approx(50.00)
    assert tax_r == pytest.approx(4.13)
    assert total_r == pytest.approx(54.13)

    # Infer total from subtotal + tax if explicit total line is absent
    sub2, tax2, total2 = extract_totals("SUBTOTAL: $20.00\nTAX: $1.60")
    assert (sub2, tax2, total2) == (20.0, 1.6, 21.6)


def test_extract_line_items_variants_and_vendor_selection() -> None:
    """Verify line item formats (x unit price, qty+total, no-qty) and vendor scoring."""
    lines = [
        "INVOICE",
        "| PG&E ELECTRIC",
        "Invoice: PGE-8812",
        "Date: Oct 08, 2026",
        "ITEM QTY AMOUNT",
        "Total Items: 5",
        "Widget Pro 3 x $5.00 = $15.00",
        "2x Espresso $7.00",
        "Total Cereal 1 $4.99",
        "Monthly Electric Usage 1 $132.40",
        "Service Fee $14.60",
        "SUBTOTAL: $173.99",
    ]
    assert extract_vendor(lines) == "PG&E ELECTRIC"
    items = extract_line_items(lines)
    assert len(items) == 5
    assert items[0].quantity == 3.0 and items[0].unit_price == 5.0 and items[0].line_total == 15.0
    assert items[1].description == "Espresso" and items[1].quantity == 2.0 and items[1].line_total == 7.0
    assert items[2].description == "Total Cereal" and items[2].line_total == 4.99
    assert items[3].description == "Monthly Electric Usage" and items[3].line_total == 132.40
    assert items[4].description == "Service Fee" and items[4].quantity == 1.0

    chunks = extract_noun_chunks([("PG&E", "NNP"), ("ELECTRIC", "NNP"), ("total", "NN")])
    assert "PG&E ELECTRIC" in chunks


def test_evaluate_on_ground_truth_text_all_labels(tmp_path: Path) -> None:
    """Verify extraction achieves 100% accuracy on all 22 ground-truth label transcripts."""
    report = evaluate_on_ground_truth_text(LABELS_DIR)
    assert report.count == 22
    assert report.vendor_accuracy == pytest.approx(100.0)
    assert report.date_accuracy == pytest.approx(100.0)
    assert report.total_accuracy == pytest.approx(100.0)
    assert report.invoice_number_accuracy == pytest.approx(100.0)
    assert report.line_items_normalized_accuracy == pytest.approx(100.0)
    assert report.line_items_strict_accuracy == pytest.approx(100.0)

    # Error handling for missing or malformed labels
    with pytest.raises(FileNotFoundError):
        evaluate_on_ground_truth_text(tmp_path / "missing_labels")
    with pytest.raises(ValueError):
        evaluate_on_ground_truth_text(LABELS_DIR, limit=0)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ExtractionError):
        evaluate_on_ground_truth_text(empty_dir)

    bad_json = empty_dir / "bad.json"
    bad_json.write_text(json.dumps({"vendor": "ONLY_VENDOR"}), encoding="utf-8")
    with pytest.raises(ExtractionError):
        evaluate_on_ground_truth_text(empty_dir)

    bad_json.write_text(
        json.dumps(
            {
                "vendor": "ACME",
                "date": "2026-10-01",
                "total": 10.0,
                "items": [{"description": "Missing qty"}],
                "raw_text": "ACME",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ExtractionError):
        evaluate_on_ground_truth_text(empty_dir)


def test_evaluate_on_ocr_images_real_subset_and_cli(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify end-to-end OCR + NLP extraction on real images and CLI execution."""
    ocr_report = evaluate_on_ocr_images(
        images_dir=IMAGES_DIR,
        labels_dir=LABELS_DIR,
        limit=3,
    )
    assert ocr_report.count == 3
    assert ocr_report.vendor_accuracy == pytest.approx(100.0)
    assert ocr_report.date_accuracy == pytest.approx(100.0)
    assert ocr_report.total_accuracy == pytest.approx(100.0)
    assert ocr_report.line_items_normalized_accuracy == pytest.approx(100.0)

    gt_report = evaluate_on_ground_truth_text(LABELS_DIR, limit=3)
    formatted = format_evaluation_report(gt_report, ocr_report)
    assert "NLP Field Extraction Evaluation Summary" in formatted
    assert "ground_truth_text" in formatted
    assert "preprocessed_ocr" in formatted

    exit_code = extract_main(["--gt-only", "--limit", "5"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "ground_truth_text" in captured.out
    assert "100.00%" in captured.out

    assert extract_main(["--labels-dir", str(tmp_path / "missing")]) == 1
