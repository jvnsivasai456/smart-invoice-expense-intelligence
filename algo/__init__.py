"""Algorithm and data structure modules for vendor autocomplete, deduplication, and ranking."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "DuplicateDetector",
    "DuplicateMatch",
    "InvoiceKey",
    "TopSpendersRanker",
    "VendorSpend",
    "VendorTrie",
    "top_n_vendors",
]

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "DuplicateDetector": ("algo.duplicates", "DuplicateDetector"),
    "DuplicateMatch": ("algo.duplicates", "DuplicateMatch"),
    "InvoiceKey": ("algo.duplicates", "InvoiceKey"),
    "TopSpendersRanker": ("algo.ranking", "TopSpendersRanker"),
    "VendorSpend": ("algo.ranking", "VendorSpend"),
    "top_n_vendors": ("algo.ranking", "top_n_vendors"),
    "VendorTrie": ("algo.trie", "VendorTrie"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve exported algo symbols to avoid runpy import warnings."""
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    return getattr(import_module(module_name), attr_name)
