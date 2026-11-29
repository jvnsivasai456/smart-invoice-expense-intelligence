"""Database package for Smart Invoice & Expense Intelligence System."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from db.database import (
        Category,
        DatabaseError,
        DatabaseManager,
        Invoice,
        InvoiceItem,
        Vendor,
    )

__all__ = [
    "Category",
    "DatabaseError",
    "DatabaseManager",
    "Invoice",
    "InvoiceItem",
    "Vendor",
]


def __getattr__(name: str) -> Any:
    """Lazily expose database models and manager without eager submodule import."""
    if name in __all__:
        from db import database

        return getattr(database, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

