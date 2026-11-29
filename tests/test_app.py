"""Unit and integration tests for app.py dashboard helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import (
    UploadedReceiptAnalysis,
    analyze_uploaded_bytes,
    get_db_manager,
    load_dashboard_snapshot,
    save_edited_invoice,
)
from db.database import DatabaseManager


def test_analyze_uploaded_bytes_and_validation() -> None:
    """Verify receipt bytes analysis runs full OpenCV -> OCR -> NLTK -> ML pipeline."""
    sample_img = Path(__file__).resolve().parent.parent / "data" / "images" / "receipt_01.png"
    if not sample_img.is_file():
        pytest.skip("data/images/receipt_01.png not found")

    raw_bytes = sample_img.read_bytes()
    analysis = analyze_uploaded_bytes(raw_bytes, filename="receipt_01.png")
    assert isinstance(analysis, UploadedReceiptAnalysis)
    assert analysis.ocr_result.confidence > 50.0
    assert analysis.extracted.vendor is not None
    assert analysis.extracted.total is not None
    assert analysis.predicted_category == "food"

    with pytest.raises(ValueError):
        analyze_uploaded_bytes(b"")
    with pytest.raises(ValueError):
        analyze_uploaded_bytes(b"not_an_image", filename="bad.png")


def test_save_edited_invoice_duplicate_warning_and_snapshot(tmp_path: Path) -> None:
    """Verify saving edited fields, duplicate detection, and dashboard snapshot."""
    db_file = tmp_path / "dash_test.db"
    db: DatabaseManager = get_db_manager(db_file)
    assert db_file.is_file()

    inv_id1, is_dup1 = save_edited_invoice(
        db=db,
        vendor_name="Delta Air Lines",
        category_name="travel",
        invoice_date="2026-10-15",
        total=301.00,
        invoice_number="DL-900",
        tax=21.00,
        items=[{"description": "Flight Ticket", "quantity": 1.0, "unit_price": 280.00}],
    )
    assert inv_id1 >= 1
    assert is_dup1 is False

    # Saving identical (vendor, date, total) reports potential duplicate
    inv_id2, is_dup2 = save_edited_invoice(
        db=db,
        vendor_name="delta air lines",
        category_name="travel",
        invoice_date="2026-10-15",
        total=301.00,
    )
    assert inv_id2 > inv_id1
    assert is_dup2 is True

    snap = load_dashboard_snapshot(db)
    assert len(snap["details"]) == 2
    assert snap["trie"].autocomplete("Del") == ["Delta Air Lines"]
    assert snap["top_vendors"][0].vendor_name == "Delta Air Lines"
    assert len(snap["duplicates"]) == 1

    # Invalid date raises ValueError cleanly without inserting
    with pytest.raises(ValueError):
        save_edited_invoice(
            db=db,
            vendor_name="Acme",
            category_name="office",
            invoice_date="2026-02-30",
            total=10.0,
        )


def test_streamlit_app_renders_without_exceptions() -> None:
    """Smoke-test the Streamlit app entrypoint and chatbot interaction via AppTest."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4

    # Trigger one chatbot preset query button and verify clean rerun
    top_btn = next((b for b in at.button if b.label == "Top 5 vendors"), None)
    assert top_btn is not None
    top_btn.click().run()
    assert not at.exception
    assert any("top_vendors" in m.value for m in at.markdown)

