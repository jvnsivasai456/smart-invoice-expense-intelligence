"""SQLite database models, schema initialization, CRUD, and query operations."""

from __future__ import annotations

import math
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from config import (
    DB_PATH,
    DEFAULT_CATEGORIES,
    DEFAULT_CURRENCY,
    SCHEMA_PATH,
    get_logger,
)

logger = get_logger(__name__)


class DatabaseError(Exception):
    """Raised when a database operation fails or violates integrity constraints."""


def _validate_non_empty_text(value: str, field_name: str) -> str:
    """Validate and strip a required text field.

    Args:
        value: Input string to validate.
        field_name: Field label for error reporting.

    Returns:
        Stripped non-empty string.

    Raises:
        ValueError: If value is not a non-empty string after stripping.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_iso_date(date_str: str) -> str:
    """Validate an ISO-8601 calendar date string in YYYY-MM-DD format.

    Args:
        date_str: Date string to validate.

    Returns:
        Validated date string.

    Raises:
        ValueError: If date_str is not a valid YYYY-MM-DD calendar date.
    """
    if not isinstance(date_str, str) or len(date_str.strip()) != 10:
        raise ValueError(f"Invalid invoice_date '{date_str}'; expected YYYY-MM-DD.")
    cleaned = date_str.strip()
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(
            f"Invalid invoice_date '{date_str}'; expected valid YYYY-MM-DD date."
        ) from exc
    return cleaned


def _validate_non_negative(value: float | None, field_name: str) -> float | None:
    """Validate that a numeric value is finite and non-negative if provided.

    Args:
        value: Numeric value or None.
        field_name: Field label for error reporting.

    Returns:
        Float value or None.

    Raises:
        ValueError: If value is negative, NaN, infinite, or boolean.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not bool.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{field_name} must be a finite non-negative number, got {value}.")
    return numeric


def _validate_positive_id(value: int, field_name: str) -> int:
    """Validate that a foreign/primary key ID is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value}.")
    return value


@dataclass(slots=True)
class Vendor:
    """Domain model representing a merchant or supplier."""

    name: str
    category_hint: str | None = None
    id: int | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        """Normalize and validate vendor fields."""
        self.name = _validate_non_empty_text(self.name, "vendor.name")
        if self.category_hint is not None:
            stripped = self.category_hint.strip()
            self.category_hint = stripped or None


@dataclass(slots=True)
class Category:
    """Domain model representing an expense category."""

    name: str
    description: str | None = None
    id: int | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        """Normalize and validate category fields."""
        self.name = _validate_non_empty_text(self.name, "category.name")


@dataclass(slots=True)
class InvoiceItem:
    """Domain model representing a single line item on an invoice."""

    description: str
    quantity: float = 1.0
    unit_price: float = 0.0
    line_total: float | None = None
    id: int | None = None
    invoice_id: int | None = None

    def __post_init__(self) -> None:
        """Validate line item numbers and compute line_total when omitted."""
        self.description = _validate_non_empty_text(self.description, "item.description")
        if isinstance(self.quantity, bool):
            raise ValueError("item.quantity must be numeric, not bool.")
        self.quantity = float(self.quantity)
        if not math.isfinite(self.quantity) or self.quantity <= 0:
            raise ValueError(
                f"item.quantity must be a finite positive number, got {self.quantity}."
            )
        self.unit_price = float(_validate_non_negative(self.unit_price, "item.unit_price"))
        if self.line_total is None:
            self.line_total = round(self.quantity * self.unit_price, 2)
        else:
            self.line_total = float(
                _validate_non_negative(self.line_total, "item.line_total")
            )


@dataclass(slots=True)
class Invoice:
    """Domain model representing an invoice or receipt record."""

    vendor_id: int
    category_id: int
    invoice_date: str
    total: float
    invoice_number: str | None = None
    subtotal: float | None = None
    tax: float = 0.0
    currency: str = DEFAULT_CURRENCY
    image_path: str | None = None
    raw_text: str | None = None
    ocr_confidence: float | None = None
    is_anomaly: bool = False
    anomaly_reason: str | None = None
    notes: str | None = None
    items: list[InvoiceItem] = field(default_factory=list)
    id: int | None = None
    created_at: str | None = None
    updated_at: str | None = None

    def __post_init__(self) -> None:
        """Validate invoice fields upon instantiation."""
        self.vendor_id = _validate_positive_id(self.vendor_id, "vendor_id")
        self.category_id = _validate_positive_id(self.category_id, "category_id")
        self.invoice_date = _validate_iso_date(self.invoice_date)
        self.total = float(_validate_non_negative(self.total, "invoice.total"))
        self.subtotal = _validate_non_negative(self.subtotal, "invoice.subtotal")
        self.tax = float(_validate_non_negative(self.tax, "invoice.tax"))
        self.currency = _validate_non_empty_text(self.currency, "invoice.currency").upper()
        if self.ocr_confidence is not None:
            if isinstance(self.ocr_confidence, bool):
                raise ValueError("ocr_confidence must be numeric, not bool.")
            self.ocr_confidence = float(self.ocr_confidence)
            if not math.isfinite(self.ocr_confidence) or not (
                0.0 <= self.ocr_confidence <= 100.0
            ):
                raise ValueError(
                    f"ocr_confidence must be between 0 and 100, got {self.ocr_confidence}."
                )


class DatabaseManager:
    """Manages SQLite connections, schema initialization, CRUD, and analytics queries."""

    _ALLOWED_INVOICE_UPDATE_FIELDS: frozenset[str] = frozenset(
        {
            "vendor_id",
            "category_id",
            "invoice_number",
            "invoice_date",
            "subtotal",
            "tax",
            "total",
            "currency",
            "image_path",
            "raw_text",
            "ocr_confidence",
            "is_anomaly",
            "anomaly_reason",
            "notes",
        }
    )
    _ALLOWED_ITEM_UPDATE_FIELDS: frozenset[str] = frozenset(
        {"description", "quantity", "unit_price", "line_total"}
    )

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        schema_path: Path | str = SCHEMA_PATH,
    ) -> None:
        """Initialize the DatabaseManager with database and schema paths.

        Args:
            db_path: Path to SQLite database file or ':memory:'.
            schema_path: Path to SQL schema definition file.
        """
        self._is_memory: bool = str(db_path) == ":memory:"
        self.db_path: Path | str = ":memory:" if self._is_memory else Path(db_path)
        self.schema_path: Path = Path(schema_path)
        self._memory_conn: sqlite3.Connection | None = None

    def __enter__(self) -> DatabaseManager:
        """Enter context manager and return self."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Close any persistent in-memory connection on exit."""
        self.close()

    def close(self) -> None:
        """Close the persistent in-memory SQLite connection if open."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with foreign keys enabled.

        Yields:
            Active sqlite3.Connection with Row factory enabled.

        Raises:
            DatabaseError: If a SQLite error occurs during the transaction.
        """
        if self._is_memory:
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:")
                self._memory_conn.row_factory = sqlite3.Row
            conn = self._memory_conn
            close_on_exit = False
        else:
            db_file = Path(self.db_path)
            db_file.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(db_file)
            conn.row_factory = sqlite3.Row
            close_on_exit = True

        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            logger.error("SQLite error during transaction: %s", exc)
            raise DatabaseError(str(exc)) from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            if close_on_exit:
                conn.close()

    def initialize(self, seed_categories: bool = True) -> None:
        """Create database tables from schema.sql and optionally seed default categories.

        Args:
            seed_categories: Whether to insert default expense categories.

        Raises:
            FileNotFoundError: If schema.sql does not exist.
            DatabaseError: If schema execution fails.
        """
        if not self.schema_path.exists():
            raise FileNotFoundError(f"Schema file not found: {self.schema_path}")

        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)
        logger.info("Initialized database schema from %s", self.schema_path)

        if seed_categories:
            self.seed_default_categories()

    def seed_default_categories(self) -> int:
        """Insert default expense categories idempotently.

        Returns:
            Number of newly inserted categories.
        """
        inserted = 0
        with self._connect() as conn:
            for name, description in DEFAULT_CATEGORIES:
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO categories (name, description) VALUES (?, ?)",
                    (name, description),
                )
                inserted += cursor.rowcount
        logger.debug("Seeded %d default categories.", inserted)
        return inserted

    # ------------------------------------------------------------------
    # Vendor CRUD
    # ------------------------------------------------------------------

    def create_vendor(self, vendor: Vendor) -> int:
        """Insert a new vendor record.

        Args:
            vendor: Vendor dataclass instance.

        Returns:
            Newly created vendor ID.

        Raises:
            DatabaseError: If a vendor with the same name already exists.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO vendors (name, category_hint) VALUES (?, ?)",
                (vendor.name, vendor.category_hint),
            )
            vendor_id = int(cursor.lastrowid)
        logger.debug("Created vendor id=%d name=%s", vendor_id, vendor.name)
        return vendor_id

    def get_vendor(self, vendor_id: int) -> Vendor | None:
        """Fetch a vendor by primary key.

        Args:
            vendor_id: Vendor ID.

        Returns:
            Vendor instance or None if not found.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, category_hint, created_at FROM vendors WHERE id = ?",
                (vendor_id,),
            ).fetchone()
        return self._row_to_vendor(row) if row else None

    def get_vendor_by_name(self, name: str) -> Vendor | None:
        """Fetch a vendor by case-insensitive name.

        Args:
            name: Vendor name.

        Returns:
            Vendor instance or None if not found.
        """
        cleaned = _validate_non_empty_text(name, "vendor name")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, category_hint, created_at FROM vendors WHERE name = ?",
                (cleaned,),
            ).fetchone()
        return self._row_to_vendor(row) if row else None

    def get_or_create_vendor(
        self, name: str, category_hint: str | None = None
    ) -> Vendor:
        """Retrieve an existing vendor by name or insert a new one.

        Args:
            name: Vendor name.
            category_hint: Optional category hint for new vendor creation.

        Returns:
            Persisted Vendor instance with populated id.
        """
        existing = self.get_vendor_by_name(name)
        if existing is not None:
            return existing
        vendor_id = self.create_vendor(Vendor(name=name, category_hint=category_hint))
        created = self.get_vendor(vendor_id)
        if created is None:
            raise DatabaseError(f"Failed to retrieve created vendor id={vendor_id}")
        return created

    def list_vendors(self) -> list[Vendor]:
        """Return all vendors ordered alphabetically by name."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, category_hint, created_at FROM vendors ORDER BY name ASC"
            ).fetchall()
        return [self._row_to_vendor(row) for row in rows]

    def update_vendor(
        self,
        vendor_id: int,
        name: str | None = None,
        category_hint: str | None = None,
    ) -> bool:
        """Update vendor attributes by ID.

        Args:
            vendor_id: Vendor ID to update.
            name: Optional new vendor name.
            category_hint: Optional new category hint.

        Returns:
            True if a record was updated, False if vendor_id was not found.

        Raises:
            ValueError: If no fields are supplied or name is empty.
        """
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = _validate_non_empty_text(name, "vendor.name")
        if category_hint is not None:
            stripped = category_hint.strip()
            updates["category_hint"] = stripped or None
        if not updates:
            raise ValueError("At least one field must be provided to update_vendor.")

        assignments = ", ".join(f"{col} = ?" for col in updates)
        values = [*updates.values(), vendor_id]
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE vendors SET {assignments} WHERE id = ?",
                values,
            )
            return cursor.rowcount > 0

    def delete_vendor(self, vendor_id: int) -> bool:
        """Delete a vendor by ID if not referenced by any invoice.

        Args:
            vendor_id: Vendor ID to delete.

        Returns:
            True if deleted, False if not found.

        Raises:
            DatabaseError: If invoices still reference this vendor.
        """
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM vendors WHERE id = ?", (vendor_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Category CRUD
    # ------------------------------------------------------------------

    def create_category(self, category: Category) -> int:
        """Insert a new expense category.

        Args:
            category: Category dataclass instance.

        Returns:
            Newly created category ID.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO categories (name, description) VALUES (?, ?)",
                (category.name, category.description),
            )
            return int(cursor.lastrowid)

    def get_category(self, category_id: int) -> Category | None:
        """Fetch a category by primary key.

        Args:
            category_id: Category ID.

        Returns:
            Category instance or None if not found.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, description, created_at FROM categories WHERE id = ?",
                (category_id,),
            ).fetchone()
        return self._row_to_category(row) if row else None

    def get_category_by_name(self, name: str) -> Category | None:
        """Fetch a category by case-insensitive name.

        Args:
            name: Category name.

        Returns:
            Category instance or None if not found.
        """
        cleaned = _validate_non_empty_text(name, "category name")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, description, created_at FROM categories WHERE name = ?",
                (cleaned,),
            ).fetchone()
        return self._row_to_category(row) if row else None

    def get_or_create_category(
        self, name: str, description: str | None = None
    ) -> Category:
        """Retrieve an existing category by name or insert a new one.

        Args:
            name: Category name.
            description: Optional description for new category creation.

        Returns:
            Persisted Category instance with populated id.
        """
        existing = self.get_category_by_name(name)
        if existing is not None:
            return existing
        category_id = self.create_category(
            Category(name=name, description=description)
        )
        created = self.get_category(category_id)
        if created is None:
            raise DatabaseError(f"Failed to retrieve created category id={category_id}")
        return created

    def list_categories(self) -> list[Category]:
        """Return all categories ordered alphabetically by name."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, description, created_at FROM categories ORDER BY name ASC"
            ).fetchall()
        return [self._row_to_category(row) for row in rows]

    def update_category(
        self,
        category_id: int,
        name: str | None = None,
        description: str | None = None,
    ) -> bool:
        """Update category fields by ID.

        Args:
            category_id: Category ID to update.
            name: Optional new category name.
            description: Optional new category description.

        Returns:
            True if updated, False if category_id was not found.

        Raises:
            ValueError: If no fields are supplied or name is empty.
        """
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = _validate_non_empty_text(name, "category.name")
        if description is not None:
            updates["description"] = description.strip() or None
        if not updates:
            raise ValueError("At least one field must be provided to update_category.")

        assignments = ", ".join(f"{col} = ?" for col in updates)
        values = [*updates.values(), category_id]
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE categories SET {assignments} WHERE id = ?",
                values,
            )
            return cursor.rowcount > 0

    def delete_category(self, category_id: int) -> bool:
        """Delete a category by ID if not referenced by any invoice.

        Args:
            category_id: Category ID to delete.

        Returns:
            True if deleted, False if not found.

        Raises:
            DatabaseError: If invoices still reference this category.
        """
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM categories WHERE id = ?", (category_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Invoice & Item CRUD
    # ------------------------------------------------------------------

    def create_invoice(self, invoice: Invoice) -> int:
        """Insert an invoice and any attached line items atomically.

        Args:
            invoice: Invoice dataclass instance (may include InvoiceItem list).

        Returns:
            Newly created invoice ID.

        Raises:
            DatabaseError: If foreign keys or SQLite constraints fail.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO invoices (
                    vendor_id, category_id, invoice_number, invoice_date,
                    subtotal, tax, total, currency, image_path, raw_text,
                    ocr_confidence, is_anomaly, anomaly_reason, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    invoice.vendor_id,
                    invoice.category_id,
                    invoice.invoice_number,
                    invoice.invoice_date,
                    invoice.subtotal,
                    invoice.tax,
                    invoice.total,
                    invoice.currency,
                    invoice.image_path,
                    invoice.raw_text,
                    invoice.ocr_confidence,
                    1 if invoice.is_anomaly else 0,
                    invoice.anomaly_reason,
                    invoice.notes,
                ),
            )
            invoice_id = int(cursor.lastrowid)

            for item in invoice.items:
                conn.execute(
                    """
                    INSERT INTO items (invoice_id, description, quantity, unit_price, line_total)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        invoice_id,
                        item.description,
                        item.quantity,
                        item.unit_price,
                        item.line_total,
                    ),
                )
        logger.debug(
            "Created invoice id=%d vendor_id=%d total=%.2f items=%d",
            invoice_id,
            invoice.vendor_id,
            invoice.total,
            len(invoice.items),
        )
        return invoice_id

    def get_invoice(self, invoice_id: int) -> Invoice | None:
        """Fetch an invoice and its line items by ID.

        Args:
            invoice_id: Invoice primary key.

        Returns:
            Invoice instance with populated items list, or None if not found.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM invoices WHERE id = ?",
                (invoice_id,),
            ).fetchone()
            if row is None:
                return None
            item_rows = conn.execute(
                "SELECT * FROM items WHERE invoice_id = ? ORDER BY id ASC",
                (invoice_id,),
            ).fetchall()
        items = [self._row_to_item(r) for r in item_rows]
        return self._row_to_invoice(row, items=items)

    def list_invoices(
        self,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Invoice]:
        """Return invoices ordered by invoice_date descending, then id descending.

        Args:
            limit: Optional maximum number of rows to return.
            offset: Number of rows to skip when limit is provided.

        Returns:
            List of Invoice objects with their line items.

        Raises:
            ValueError: If limit or offset is negative.
        """
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}.")
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}.")

        query = "SELECT * FROM invoices ORDER BY invoice_date DESC, id DESC"
        params: list[Any] = []
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])

        with self._connect() as conn:
            invoice_rows = conn.execute(query, params).fetchall()
            if not invoice_rows:
                return []
            invoice_ids = [int(r["id"]) for r in invoice_rows]
            placeholders = ", ".join("?" for _ in invoice_ids)
            item_rows = conn.execute(
                f"SELECT * FROM items WHERE invoice_id IN ({placeholders}) ORDER BY id ASC",
                invoice_ids,
            ).fetchall()

        items_by_invoice: dict[int, list[InvoiceItem]] = {}
        for item_row in item_rows:
            inv_id = int(item_row["invoice_id"])
            items_by_invoice.setdefault(inv_id, []).append(self._row_to_item(item_row))

        return [
            self._row_to_invoice(row, items=items_by_invoice.get(int(row["id"]), []))
            for row in invoice_rows
        ]

    def update_invoice(self, invoice_id: int, **fields: Any) -> bool:
        """Update allowed columns on an existing invoice.

        Args:
            invoice_id: Invoice ID to update.
            **fields: Column-value pairs from allowed invoice fields.

        Returns:
            True if a row was updated, False if invoice_id does not exist.

        Raises:
            ValueError: If no fields are given, unknown columns are passed,
                or field values fail validation.
        """
        if not fields:
            raise ValueError("No fields provided to update_invoice.")

        unknown = set(fields) - self._ALLOWED_INVOICE_UPDATE_FIELDS
        if unknown:
            raise ValueError(f"Unsupported invoice update fields: {sorted(unknown)}")

        validated = self._validate_invoice_updates(fields)
        assignments = ", ".join(f"{col} = ?" for col in validated)
        values = [*validated.values(), invoice_id]

        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE invoices SET {assignments}, updated_at = datetime('now') WHERE id = ?",
                values,
            )
            return cursor.rowcount > 0

    def delete_invoice(self, invoice_id: int) -> bool:
        """Delete an invoice and its cascaded line items by ID.

        Args:
            invoice_id: Invoice ID to delete.

        Returns:
            True if deleted, False if not found.
        """
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM invoices WHERE id = ?", (invoice_id,))
            return cursor.rowcount > 0

    def add_item(self, invoice_id: int, item: InvoiceItem) -> int:
        """Attach a new line item to an existing invoice.

        Args:
            invoice_id: Parent invoice ID.
            item: InvoiceItem instance to insert.

        Returns:
            Newly created item ID.

        Raises:
            DatabaseError: If invoice_id does not exist.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO items (invoice_id, description, quantity, unit_price, line_total)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    invoice_id,
                    item.description,
                    item.quantity,
                    item.unit_price,
                    item.line_total,
                ),
            )
            return int(cursor.lastrowid)

    def get_items_for_invoice(self, invoice_id: int) -> list[InvoiceItem]:
        """Fetch all line items belonging to an invoice.

        Args:
            invoice_id: Parent invoice ID.

        Returns:
            List of InvoiceItem objects ordered by ID.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM items WHERE invoice_id = ? ORDER BY id ASC",
                (invoice_id,),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def update_item(self, item_id: int, **fields: Any) -> bool:
        """Update allowed columns on an existing line item.

        Args:
            item_id: Item ID to update.
            **fields: Column-value pairs from allowed item fields.

        Returns:
            True if updated, False if item_id was not found.

        Raises:
            ValueError: If fields are empty, unsupported, or fail validation.
        """
        if not fields:
            raise ValueError("No fields provided to update_item.")
        unknown = set(fields) - self._ALLOWED_ITEM_UPDATE_FIELDS
        if unknown:
            raise ValueError(f"Unsupported item update fields: {sorted(unknown)}")

        validated: dict[str, Any] = {}
        if "description" in fields:
            validated["description"] = _validate_non_empty_text(
                fields["description"], "item.description"
            )
        if "quantity" in fields:
            if isinstance(fields["quantity"], bool):
                raise ValueError("item.quantity must be numeric, not bool.")
            qty = float(fields["quantity"])
            if not math.isfinite(qty) or qty <= 0:
                raise ValueError(f"item.quantity must be a finite positive number, got {qty}.")
            validated["quantity"] = qty
        if "unit_price" in fields:
            validated["unit_price"] = float(
                _validate_non_negative(fields["unit_price"], "item.unit_price")
            )
        if "line_total" in fields:
            validated["line_total"] = float(
                _validate_non_negative(fields["line_total"], "item.line_total")
            )

        assignments = ", ".join(f"{col} = ?" for col in validated)
        values = [*validated.values(), item_id]
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE items SET {assignments} WHERE id = ?",
                values,
            )
            return cursor.rowcount > 0

    def delete_item(self, item_id: int) -> bool:
        """Delete a line item by ID.

        Args:
            item_id: Item primary key.

        Returns:
            True if deleted, False if not found.
        """
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Analytical & JOIN Queries
    # ------------------------------------------------------------------

    def get_monthly_spending(
        self,
        year: int | None = None,
        category_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Aggregate invoice counts and totals by calendar month (YYYY-MM).

        Args:
            year: Optional 4-digit year filter (e.g., 2026).
            category_name: Optional case-insensitive category name filter.

        Returns:
            List of dictionaries containing month, invoice_count, total_spent,
            and avg_spent ordered chronologically.

        Raises:
            ValueError: If year is out of valid range.
        """
        conditions: list[str] = []
        params: list[Any] = []

        if year is not None:
            if not (1900 <= year <= 2999):
                raise ValueError(f"year must be between 1900 and 2999, got {year}.")
            conditions.append("strftime('%Y', i.invoice_date) = ?")
            params.append(f"{year:04d}")

        if category_name is not None:
            cleaned_cat = _validate_non_empty_text(category_name, "category_name")
            conditions.append("c.name = ?")
            params.append(cleaned_cat)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT
                strftime('%Y-%m', i.invoice_date) AS month,
                COUNT(i.id) AS invoice_count,
                ROUND(SUM(i.total), 2) AS total_spent,
                ROUND(AVG(i.total), 2) AS avg_spent
            FROM invoices i
            JOIN categories c ON i.category_id = c.id
            {where_clause}
            GROUP BY month
            ORDER BY month ASC
        """
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_invoices_with_details(
        self,
        vendor_name: str | None = None,
        category_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        only_anomalies: bool = False,
    ) -> list[dict[str, Any]]:
        """Return invoices joined with vendor and category names plus item counts.

        Args:
            vendor_name: Optional case-insensitive vendor filter.
            category_name: Optional case-insensitive category filter.
            start_date: Optional inclusive lower bound (YYYY-MM-DD).
            end_date: Optional inclusive upper bound (YYYY-MM-DD).
            only_anomalies: When True, return only flagged anomalous invoices.

        Returns:
            List of joined invoice dictionaries ordered by invoice_date DESC.

        Raises:
            ValueError: If start_date or end_date is malformed, or start_date > end_date.
        """
        conditions: list[str] = []
        params: list[Any] = []

        if vendor_name is not None:
            conditions.append("v.name = ?")
            params.append(_validate_non_empty_text(vendor_name, "vendor_name"))
        if category_name is not None:
            conditions.append("c.name = ?")
            params.append(_validate_non_empty_text(category_name, "category_name"))

        validated_start = _validate_iso_date(start_date) if start_date is not None else None
        validated_end = _validate_iso_date(end_date) if end_date is not None else None
        if validated_start and validated_end and validated_start > validated_end:
            raise ValueError(
                f"start_date ({validated_start}) cannot be after end_date ({validated_end})."
            )
        if validated_start is not None:
            conditions.append("i.invoice_date >= ?")
            params.append(validated_start)
        if validated_end is not None:
            conditions.append("i.invoice_date <= ?")
            params.append(validated_end)
        if only_anomalies:
            conditions.append("i.is_anomaly = 1")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT
                i.id AS invoice_id,
                i.invoice_number,
                i.invoice_date,
                i.vendor_id,
                v.name AS vendor_name,
                i.category_id,
                c.name AS category_name,
                i.subtotal,
                i.tax,
                i.total,
                i.currency,
                i.image_path,
                i.ocr_confidence,
                i.is_anomaly,
                i.anomaly_reason,
                i.notes,
                COUNT(it.id) AS item_count,
                i.created_at,
                i.updated_at
            FROM invoices i
            JOIN vendors v ON i.vendor_id = v.id
            JOIN categories c ON i.category_id = c.id
            LEFT JOIN items it ON it.invoice_id = i.id
            {where_clause}
            GROUP BY i.id
            ORDER BY i.invoice_date DESC, i.id DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            record = dict(row)
            record["is_anomaly"] = bool(record["is_anomaly"])
            result.append(record)
        return result

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _validate_invoice_updates(self, fields: dict[str, Any]) -> dict[str, Any]:
        """Validate partial invoice field updates."""
        validated: dict[str, Any] = {}
        for key, value in fields.items():
            if key in {"vendor_id", "category_id"}:
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{key} must be a positive integer, got {value}.")
                validated[key] = value
            elif key == "invoice_date":
                validated[key] = _validate_iso_date(value)
            elif key == "total":
                validated[key] = float(_validate_non_negative(value, "invoice.total"))
            elif key == "subtotal":
                validated[key] = _validate_non_negative(value, "invoice.subtotal")
            elif key == "tax":
                validated[key] = float(_validate_non_negative(value, "invoice.tax"))
            elif key == "currency":
                validated[key] = _validate_non_empty_text(value, "invoice.currency").upper()
            elif key == "ocr_confidence":
                if value is None:
                    validated[key] = None
                elif isinstance(value, bool):
                    raise ValueError("ocr_confidence must be numeric, not bool.")
                else:
                    conf = float(value)
                    if not math.isfinite(conf) or not (0.0 <= conf <= 100.0):
                        raise ValueError(
                            f"ocr_confidence must be between 0 and 100, got {conf}."
                        )
                    validated[key] = conf
            elif key == "is_anomaly":
                validated[key] = 1 if bool(value) else 0
            else:
                validated[key] = value
        return validated

    @staticmethod
    def _row_to_vendor(row: sqlite3.Row) -> Vendor:
        """Map a sqlite3.Row to a Vendor dataclass."""
        return Vendor(
            id=int(row["id"]),
            name=str(row["name"]),
            category_hint=row["category_hint"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_category(row: sqlite3.Row) -> Category:
        """Map a sqlite3.Row to a Category dataclass."""
        return Category(
            id=int(row["id"]),
            name=str(row["name"]),
            description=row["description"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> InvoiceItem:
        """Map a sqlite3.Row to an InvoiceItem dataclass."""
        return InvoiceItem(
            id=int(row["id"]),
            invoice_id=int(row["invoice_id"]),
            description=str(row["description"]),
            quantity=float(row["quantity"]),
            unit_price=float(row["unit_price"]),
            line_total=float(row["line_total"]),
        )

    @staticmethod
    def _row_to_invoice(row: sqlite3.Row, items: list[InvoiceItem]) -> Invoice:
        """Map a sqlite3.Row and line items to an Invoice dataclass."""
        return Invoice(
            id=int(row["id"]),
            vendor_id=int(row["vendor_id"]),
            category_id=int(row["category_id"]),
            invoice_number=row["invoice_number"],
            invoice_date=str(row["invoice_date"]),
            subtotal=float(row["subtotal"]) if row["subtotal"] is not None else None,
            tax=float(row["tax"]),
            total=float(row["total"]),
            currency=str(row["currency"]),
            image_path=row["image_path"],
            raw_text=row["raw_text"],
            ocr_confidence=(
                float(row["ocr_confidence"])
                if row["ocr_confidence"] is not None
                else None
            ),
            is_anomaly=bool(row["is_anomaly"]),
            anomaly_reason=row["anomaly_reason"],
            notes=row["notes"],
            items=items,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


def main() -> None:
    """Initialize the default database and log seeded categories."""
    manager = DatabaseManager()
    manager.initialize(seed_categories=True)
    categories = manager.list_categories()
    logger.info(
        "Database ready at %s with %d categories.",
        manager.db_path,
        len(categories),
    )


if __name__ == "__main__":
    main()
