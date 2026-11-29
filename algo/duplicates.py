"""Hash-map duplicate invoice detector keyed on (vendor, date, total).

Complexity Summary:
    - Normalization & key hashing: O(L) where L = len(vendor_name).
    - Lookup / insertion:          O(1) average time, O(N) total space for N unique keys.
    - Batch duplicate scan:        O(N) average time vs. O(N^2) brute-force pairwise comparison.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import get_logger

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class InvoiceKey:
    """Canonical hashable fingerprint of an invoice (vendor, date, integer cents)."""

    vendor_norm: str
    invoice_date: str
    total_cents: int


@dataclass(frozen=True, slots=True)
class DuplicateMatch:
    """Represents a duplicate invoice group sharing (vendor, date, total)."""

    key: InvoiceKey
    records: tuple[Any, ...]

    @property
    def count(self) -> int:
        """Return total number of records sharing this key."""
        return len(self.records)


def make_invoice_key(vendor_name: str, invoice_date: str, total: float) -> InvoiceKey:
    """Construct a normalized hash key from (vendor, date, total).

    Stores total in integer cents (``round(total * 100)``) to avoid floating-point
    equality drift while remaining O(1) hashable.

    Args:
        vendor_name: Merchant or vendor name.
        invoice_date: ISO calendar date string (``YYYY-MM-DD``).
        total: Finite non-negative invoice total.

    Returns:
        Immutable hashable ``InvoiceKey``.

    Raises:
        ValueError: If any field is invalid or missing.
    """
    if not isinstance(vendor_name, str) or not vendor_name.strip():
        raise ValueError("vendor_name must be a non-empty string.")
    if not isinstance(invoice_date, str) or not invoice_date.strip():
        raise ValueError("invoice_date must be a non-empty string.")
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        raise ValueError(f"total must be numeric, got {type(total).__name__}.")
    total_f = float(total)
    if not math.isfinite(total_f) or total_f < 0.0:
        raise ValueError(f"total must be finite and non-negative, got {total!r}.")

    vendor_norm = _WHITESPACE_RE.sub(" ", vendor_name.strip()).casefold()
    date_norm = invoice_date.strip()
    cents = int(round(total_f * 100))
    return InvoiceKey(vendor_norm=vendor_norm, invoice_date=date_norm, total_cents=cents)


class DuplicateDetector:
    """O(1)-average hash-map detector for duplicate invoices by (vendor, date, total)."""

    def __init__(self) -> None:
        """Initialize an empty hash-map index."""
        self._buckets: dict[InvoiceKey, list[Any]] = {}
        self._total_records: int = 0

    @property
    def unique_count(self) -> int:
        """Return number of unique (vendor, date, total) keys indexed."""
        return len(self._buckets)

    @property
    def total_count(self) -> int:
        """Return total number of invoice records indexed."""
        return self._total_records

    def clear(self) -> None:
        """Reset all indexed records."""
        self._buckets.clear()
        self._total_records = 0

    def is_duplicate(self, vendor_name: str, invoice_date: str, total: float) -> bool:
        """Return True if an invoice with matching (vendor, date, total) is already indexed.

        Time complexity: O(1) average.
        """
        key = make_invoice_key(vendor_name, invoice_date, total)
        return key in self._buckets

    def add(
        self,
        vendor_name: str,
        invoice_date: str,
        total: float,
        record: Any = None,
    ) -> bool:
        """Register an invoice in the hash index and report whether it is a duplicate.

        Time complexity: O(1) average.

        Args:
            vendor_name: Vendor name.
            invoice_date: Invoice date string.
            total: Invoice total amount.
            record: Optional payload (e.g., invoice ID or dict) to store in bucket.

        Returns:
            True if a matching key already existed (this record is a duplicate), else False.
        """
        key = make_invoice_key(vendor_name, invoice_date, total)
        bucket = self._buckets.get(key)
        payload = record if record is not None else key
        if bucket is None:
            self._buckets[key] = [payload]
            self._total_records += 1
            return False
        bucket.append(payload)
        self._total_records += 1
        return True

    def get_duplicates(self) -> list[DuplicateMatch]:
        """Return all duplicate groups having at least 2 matching records."""
        return [
            DuplicateMatch(key=key, records=tuple(records))
            for key, records in self._buckets.items()
            if len(records) > 1
        ]

    @classmethod
    def find_duplicates_in_records(
        cls,
        records: Iterable[Mapping[str, Any]],
    ) -> list[DuplicateMatch]:
        """Scan an iterable of invoice dicts in O(N) average time and return duplicates.

        Each mapping may provide ``vendor_name`` (or ``vendor``), ``invoice_date``
        (or ``date``), and ``total``.

        Args:
            records: Iterable of invoice dictionaries/mappings.

        Returns:
            List of ``DuplicateMatch`` groups.
        """
        detector = cls()
        for rec in records:
            vendor = rec.get("vendor_name") or rec.get("vendor")
            date_val = rec.get("invoice_date") or rec.get("date")
            total = rec.get("total")
            detector.add(str(vendor or ""), str(date_val or ""), float(total), record=rec)
        return detector.get_duplicates()


def benchmark_duplicates(n_invoices: int = 5_000) -> dict[str, float]:
    """Benchmark O(N) hash-map duplicate detection vs. O(N^2) pairwise scan.

    Args:
        n_invoices: Number of synthetic invoice records to check.

    Returns:
        Dict with ``hashmap_ms``, ``pairwise_ms``, and ``speedup``.
    """
    records = [
        (f"Vendor_{i % 250}", f"2026-10-{(i % 28) + 1:02d}", round(10.0 + (i % 500) * 0.25, 2))
        for i in range(n_invoices)
    ]

    t0 = time.perf_counter()
    detector = DuplicateDetector()
    for idx, (v, d, tot) in enumerate(records):
        detector.add(v, d, tot, record=idx)
    _ = detector.get_duplicates()
    hashmap_ms = (time.perf_counter() - t0) * 1000.0

    # Pairwise O(N^2) baseline (capped at 2,000 if huge to keep CLI snappy)
    pair_n = min(n_invoices, 2_000)
    pair_recs = records[:pair_n]
    t1 = time.perf_counter()
    seen_pairs = 0
    for i in range(pair_n):
        v1, d1, tot1 = pair_recs[i]
        for j in range(i + 1, pair_n):
            v2, d2, tot2 = pair_recs[j]
            if v1 == v2 and d1 == d2 and tot1 == tot2:
                seen_pairs += 1
    pairwise_ms = (time.perf_counter() - t1) * 1000.0
    # Scale pairwise estimate if n_invoices > pair_n
    scaled_pairwise_ms = pairwise_ms * ((n_invoices / pair_n) ** 2)

    return {
        "n_invoices": float(n_invoices),
        "hashmap_ms": hashmap_ms,
        "pairwise_ms": scaled_pairwise_ms,
        "speedup": scaled_pairwise_ms / max(hashmap_ms, 1e-9),
        "duplicate_groups": float(len(detector.get_duplicates())),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to run the DuplicateDetector benchmark."""
    parser = argparse.ArgumentParser(prog="algo.duplicates", description="Duplicate invoice detector benchmark.")
    parser.add_argument("--invoices", type=int, default=5_000, help="Number of invoices to scan.")
    args = parser.parse_args(argv)

    stats = benchmark_duplicates(n_invoices=args.invoices)
    logger.info("Duplicate benchmark complete: speedup=%.2fx", stats["speedup"])
    sys.stdout.write(
        f"DuplicateDetector Benchmark (n={int(stats['n_invoices'])})\n"
        f"  Hash Map Scan : {stats['hashmap_ms']:.2f} ms  [O(N)]\n"
        f"  Pairwise Scan : {stats['pairwise_ms']:.2f} ms  [O(N^2) scaled]\n"
        f"  Speedup       : {stats['speedup']:.2f}x\n"
        f"  Dup Groups    : {int(stats['duplicate_groups'])}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
