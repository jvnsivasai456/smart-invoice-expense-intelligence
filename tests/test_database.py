"""Unit and integration tests for db.database."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import DEFAULT_CATEGORIES
from db.database import (
    Category,
    DatabaseError,
    DatabaseManager,
    Invoice,
    InvoiceItem,
    Vendor,
)


@pytest.fixture()
def db(tmp_path: Path) -> DatabaseManager:
    """Create and initialize an isolated temporary SQLite database."""
    db_file = tmp_path / "test_invoices.db"
    manager = DatabaseManager(db_path=db_file)
    manager.initialize(seed_categories=True)
    return manager


def test_initialize_seeds_default_categories_idempotently(tmp_path: Path) -> None:
    """Verify schema initialization creates tables and seeds categories once."""
    db_file = tmp_path / "seed_test.db"
    manager = DatabaseManager(db_path=db_file)
    manager.initialize(seed_categories=True)
    categories = manager.list_categories()
    assert len(categories) == len(DEFAULT_CATEGORIES)
    assert manager.seed_default_categories() == 0


def test_initialize_missing_schema_raises(tmp_path: Path) -> None:
    """Verify missing schema.sql fails explicitly with FileNotFoundError."""
    manager = DatabaseManager(
        db_path=tmp_path / "missing.db",
        schema_path=tmp_path / "nonexistent.sql",
    )
    with pytest.raises(FileNotFoundError):
        manager.initialize()


def test_in_memory_database_supported() -> None:
    """Verify :memory: database preserves state across operations."""
    with DatabaseManager(db_path=":memory:") as mem_db:
        mem_db.initialize(seed_categories=True)
        vendor = mem_db.get_or_create_vendor("Acme Cafe", category_hint="food")
        assert vendor.id is not None
        fetched = mem_db.get_vendor_by_name("acme cafe")
        assert fetched is not None
        assert fetched.id == vendor.id


def test_vendor_crud_and_case_insensitive_uniqueness(db: DatabaseManager) -> None:
    """Verify vendor create, read, update, delete, and duplicate handling."""
    vendor_id = db.create_vendor(Vendor(name="Starbucks", category_hint="food"))
    fetched = db.get_vendor(vendor_id)
    assert fetched is not None
    assert fetched.name == "Starbucks"
    assert fetched.category_hint == "food"

    # Case-insensitive lookup and duplicate protection
    by_name = db.get_vendor_by_name("starbucks")
    assert by_name is not None and by_name.id == vendor_id
    with pytest.raises(DatabaseError):
        db.create_vendor(Vendor(name="STARBUCKS"))

    # get_or_create returns existing without inserting duplicate
    existing = db.get_or_create_vendor("starbucks")
    assert existing.id == vendor_id

    # Update and list
    assert db.update_vendor(vendor_id, name="Starbucks Coffee", category_hint="food")
    assert db.get_vendor(vendor_id).name == "Starbucks Coffee"  # type: ignore[union-attr]
    assert len(db.list_vendors()) == 1

    # Delete
    assert db.delete_vendor(vendor_id) is True
    assert db.delete_vendor(vendor_id) is False
    assert db.get_vendor(vendor_id) is None


def test_category_crud(db: DatabaseManager) -> None:
    """Verify category create, lookup, update, and delete."""
    cat_id = db.create_category(Category(name="hardware", description="Computer parts"))
    cat = db.get_category(cat_id)
    assert cat is not None and cat.name == "hardware"

    same = db.get_or_create_category("HARDWARE")
    assert same.id == cat_id

    assert db.update_category(cat_id, description="IT hardware & peripherals")
    updated = db.get_category(cat_id)
    assert updated is not None and updated.description == "IT hardware & peripherals"

    assert db.delete_category(cat_id) is True
    assert db.delete_category(99999) is False


def test_invoice_and_items_crud_and_cascade(db: DatabaseManager) -> None:
    """Verify atomic invoice+items creation, retrieval, update, and cascade delete."""
    vendor = db.get_or_create_vendor("Delta Air Lines", category_hint="travel")
    category = db.get_category_by_name("travel")
    assert vendor.id is not None and category is not None and category.id is not None

    items = [
        InvoiceItem(description="Flight SFO-JFK", quantity=1, unit_price=350.00),
        InvoiceItem(description="Checked bag", quantity=2, unit_price=35.00),
    ]
    assert items[1].line_total == 70.00

    invoice = Invoice(
        vendor_id=vendor.id,
        category_id=category.id,
        invoice_number="DL-1001",
        invoice_date="2026-10-15",
        subtotal=420.00,
        tax=31.50,
        total=451.50,
        currency="usd",
        ocr_confidence=94.5,
        items=items,
    )
    invoice_id = db.create_invoice(invoice)

    fetched = db.get_invoice(invoice_id)
    assert fetched is not None
    assert fetched.invoice_number == "DL-1001"
    assert fetched.currency == "USD"
    assert fetched.total == pytest.approx(451.50)
    assert len(fetched.items) == 2
    assert fetched.items[0].description == "Flight SFO-JFK"

    # Foreign key RESTRICT prevents deleting referenced vendor/category
    with pytest.raises(DatabaseError):
        db.delete_vendor(vendor.id)
    with pytest.raises(DatabaseError):
        db.delete_category(category.id)

    # Item CRUD
    extra_item_id = db.add_item(
        invoice_id, InvoiceItem(description="Wi-Fi pass", quantity=1, unit_price=15.0)
    )
    assert len(db.get_items_for_invoice(invoice_id)) == 3
    assert db.update_item(extra_item_id, unit_price=18.0, line_total=18.0) is True
    assert db.delete_item(extra_item_id) is True
    assert len(db.get_items_for_invoice(invoice_id)) == 2

    # Update invoice
    assert db.update_invoice(
        invoice_id, total=460.00, is_anomaly=True, anomaly_reason="High fare"
    )
    updated = db.get_invoice(invoice_id)
    assert updated is not None
    assert updated.total == pytest.approx(460.00)
    assert updated.is_anomaly is True
    assert updated.anomaly_reason == "High fare"

    # Delete invoice cascades to items
    assert db.delete_invoice(invoice_id) is True
    assert db.get_invoice(invoice_id) is None
    assert db.get_items_for_invoice(invoice_id) == []


def test_monthly_spending_and_join_details_queries(db: DatabaseManager) -> None:
    """Verify monthly spending aggregation and JOIN detail queries with filters."""
    assert db.get_monthly_spending() == []
    assert db.get_invoices_with_details() == []

    v_cafe = db.get_or_create_vendor("Blue Bottle")
    v_uber = db.get_or_create_vendor("Uber")
    c_food = db.get_category_by_name("food")
    c_travel = db.get_category_by_name("travel")
    assert v_cafe.id and v_uber.id and c_food and c_food.id and c_travel and c_travel.id

    db.create_invoice(
        Invoice(
            vendor_id=v_cafe.id,
            category_id=c_food.id,
            invoice_date="2026-09-10",
            total=12.50,
            items=[InvoiceItem(description="Latte", quantity=2, unit_price=6.25)],
        )
    )
    db.create_invoice(
        Invoice(
            vendor_id=v_cafe.id,
            category_id=c_food.id,
            invoice_date="2026-10-05",
            total=20.00,
        )
    )
    db.create_invoice(
        Invoice(
            vendor_id=v_uber.id,
            category_id=c_travel.id,
            invoice_date="2026-10-18",
            total=180.00,
            is_anomaly=True,
            anomaly_reason="Z-score > 2.5",
        )
    )
    db.create_invoice(
        Invoice(
            vendor_id=v_uber.id,
            category_id=c_travel.id,
            invoice_date="2025-12-01",
            total=45.00,
        )
    )

    monthly_all = db.get_monthly_spending()
    assert [row["month"] for row in monthly_all] == ["2025-12", "2026-09", "2026-10"]
    oct_row = monthly_all[2]
    assert oct_row["invoice_count"] == 2
    assert oct_row["total_spent"] == pytest.approx(200.00)
    assert oct_row["avg_spent"] == pytest.approx(100.00)

    monthly_2026_food = db.get_monthly_spending(year=2026, category_name="FOOD")
    assert len(monthly_2026_food) == 2
    assert monthly_2026_food[1]["total_spent"] == pytest.approx(20.00)

    # JOIN query assertions
    joined_all = db.get_invoices_with_details()
    assert len(joined_all) == 4
    assert joined_all[0]["vendor_name"] == "Uber"
    assert joined_all[0]["category_name"] == "travel"

    # Item count for Blue Bottle 2026-09-10 invoice
    sept_rows = db.get_invoices_with_details(
        vendor_name="blue bottle", start_date="2026-09-01", end_date="2026-09-30"
    )
    assert len(sept_rows) == 1
    assert sept_rows[0]["item_count"] == 1

    anomalies = db.get_invoices_with_details(only_anomalies=True)
    assert len(anomalies) == 1
    assert anomalies[0]["anomaly_reason"] == "Z-score > 2.5"


def test_validation_and_error_paths(db: DatabaseManager) -> None:
    """Verify domain validation and database error handling on bad inputs."""
    with pytest.raises(ValueError):
        Vendor(name="   ")
    with pytest.raises(ValueError):
        Category(name="")
    with pytest.raises(ValueError):
        InvoiceItem(description="Coffee", quantity=0, unit_price=4.0)
    with pytest.raises(ValueError):
        InvoiceItem(description="Coffee", quantity=1, unit_price=-1.0)
    with pytest.raises(ValueError):
        Invoice(vendor_id=1, category_id=1, invoice_date="2026-02-30", total=10.0)
    with pytest.raises(ValueError):
        Invoice(vendor_id=1, category_id=1, invoice_date="2026-10-01", total=-5.0)
    with pytest.raises(ValueError):
        Invoice(
            vendor_id=1,
            category_id=1,
            invoice_date="2026-10-01",
            total=10.0,
            ocr_confidence=105.0,
        )

    # Invalid foreign key raises DatabaseError
    with pytest.raises(DatabaseError):
        db.create_invoice(
            Invoice(vendor_id=999, category_id=1, invoice_date="2026-10-01", total=10.0)
        )

    # Invalid query arguments
    with pytest.raises(ValueError):
        db.update_invoice(1)
    with pytest.raises(ValueError):
        db.update_invoice(1, nonexistent_col="x")
    with pytest.raises(ValueError):
        db.list_invoices(limit=-1)
    with pytest.raises(ValueError):
        db.get_monthly_spending(year=1800)
    with pytest.raises(ValueError):
        db.get_invoices_with_details(start_date="2026-10-10", end_date="2026-10-01")
    with pytest.raises(ValueError):
        Invoice(vendor_id=1, category_id=1, invoice_date="2026-10-01", total=float("nan"))
    with pytest.raises(ValueError):
        Invoice(vendor_id=1, category_id=1, invoice_date="2026-10-01", total=float("inf"))
    with pytest.raises(ValueError):
        Invoice(vendor_id=True, category_id=1, invoice_date="2026-10-01", total=10.0)
    with pytest.raises(ValueError):
        InvoiceItem(description="Pen", quantity=float("nan"), unit_price=1.0)


def test_pagination_and_nonexistent_updates(db: DatabaseManager) -> None:
    """Verify invoice pagination and False returns on missing IDs."""
    vendor = db.get_or_create_vendor("Staples")
    category = db.get_category_by_name("office")
    assert vendor.id and category and category.id

    for day in ("01", "02", "03"):
        db.create_invoice(
            Invoice(
                vendor_id=vendor.id,
                category_id=category.id,
                invoice_date=f"2026-11-{day}",
                total=10.0,
            )
        )

    page = db.list_invoices(limit=2, offset=1)
    assert len(page) == 2
    assert [inv.invoice_date for inv in page] == ["2026-11-02", "2026-11-01"]
    assert db.update_invoice(99999, total=50.0) is False
    assert db.delete_invoice(99999) is False
    assert db.update_item(99999, quantity=2.0) is False
    assert db.delete_item(99999) is False
