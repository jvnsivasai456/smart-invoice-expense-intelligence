"""Min-heap top-N spender ranking for vendors and invoices.

Complexity Summary:
    - Aggregating spend per vendor across R records: O(R) time, O(M) space (M = unique vendors).
    - Top-N selection via bounded min-heap (``heapq``): O(M log N) time, O(N) heap space,
      faster than O(M log M) full sorting when N << M.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import sys
import time
from typing import Any

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from algo.duplicates import benchmark_duplicates
from algo.trie import benchmark_trie
from config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class VendorSpend:
    """Aggregated spend summary for a single vendor."""

    vendor_name: str
    total_spent: float
    invoice_count: int


def top_n_vendors(
    records: Iterable[Mapping[str, Any]],
    n: int = 5,
) -> list[VendorSpend]:
    """Return top-N vendors by total spend using a bounded min-heap.

    Time complexity: O(R + M log N) where R is record count and M is unique vendors.
    Space complexity: O(M) for aggregation, O(N) for the min-heap.

    Args:
        records: Iterable of mappings containing ``vendor_name`` (or ``vendor``) and ``total``.
        n: Positive number of top spenders to return.

    Returns:
        List of ``VendorSpend`` sorted descending by ``total_spent``.

    Raises:
        ValueError: If n is not a positive integer or a record has invalid spend.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}.")

    totals_by_vendor: dict[str, tuple[str, float, int]] = {}
    for rec in records:
        raw_vendor = rec.get("vendor_name") or rec.get("vendor")
        if not isinstance(raw_vendor, str) or not raw_vendor.strip():
            raise ValueError("Each record must include a non-empty vendor_name.")
        raw_total = rec.get("total")
        if isinstance(raw_total, bool) or not isinstance(raw_total, (int, float)):
            raise ValueError(f"Record total must be numeric, got {raw_total!r}.")
        val = float(raw_total)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Record total must be finite and non-negative, got {raw_total!r}.")

        display = " ".join(raw_vendor.strip().split())
        key = display.casefold()
        if key in totals_by_vendor:
            prev_name, prev_sum, prev_cnt = totals_by_vendor[key]
            totals_by_vendor[key] = (prev_name, prev_sum + val, prev_cnt + 1)
        else:
            totals_by_vendor[key] = (display, val, 1)

    return _select_top_n_from_aggregates(totals_by_vendor.values(), n=n)


@dataclass(slots=True)
class _HeapEntry:
    """Wrapper ensuring min-heap evicts lowest spend, lowest count, and lexicographically last name."""

    total_spent: float
    count: int
    name_key: str
    display_name: str

    def __lt__(self, other: _HeapEntry) -> bool:
        """Return True when self has lower rank than other (so min-heap keeps highest ranks)."""
        if self.total_spent != other.total_spent:
            return self.total_spent < other.total_spent
        if self.count != other.count:
            return self.count < other.count
        return self.name_key > other.name_key


def _select_top_n_from_aggregates(
    aggregates: Iterable[tuple[str, float, int]],
    n: int,
) -> list[VendorSpend]:
    """Select top-N items from (vendor_name, total_spent, count) tuples using a min-heap."""
    min_heap: list[_HeapEntry] = []
    for name, total_spent, count in aggregates:
        entry = _HeapEntry(
            total_spent=round(total_spent, 6),
            count=count,
            name_key=name.casefold(),
            display_name=name,
        )
        if len(min_heap) < n:
            heapq.heappush(min_heap, entry)
        elif min_heap[0] < entry:
            heapq.heapreplace(min_heap, entry)

    ranked = sorted(
        min_heap,
        key=lambda item: (-item.total_spent, -item.count, item.name_key),
    )
    return [
        VendorSpend(
            vendor_name=item.display_name,
            total_spent=round(item.total_spent, 2),
            invoice_count=item.count,
        )
        for item in ranked
    ]


class TopSpendersRanker:
    """Incremental min-heap ranker maintaining top-N spenders in O(log N) per push."""

    def __init__(self) -> None:
        """Initialize empty spend totals."""
        self._totals: dict[str, tuple[str, float, int]] = {}

    @property
    def vendor_count(self) -> int:
        """Return number of distinct vendors tracked."""
        return len(self._totals)

    def record_spend(self, vendor_name: str, amount: float) -> None:
        """Add an invoice amount for ``vendor_name`` in O(1) average time.

        Args:
            vendor_name: Non-empty vendor name.
            amount: Finite non-negative spend amount.

        Raises:
            ValueError: If vendor_name or amount is invalid.
        """
        if not isinstance(vendor_name, str) or not vendor_name.strip():
            raise ValueError("vendor_name must be a non-empty string.")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise ValueError(f"amount must be numeric, got {type(amount).__name__}.")
        val = float(amount)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"amount must be finite and non-negative, got {amount!r}.")

        display = " ".join(vendor_name.strip().split())
        key = display.casefold()
        if key in self._totals:
            prev_name, prev_sum, prev_cnt = self._totals[key]
            self._totals[key] = (prev_name, prev_sum + val, prev_cnt + 1)
        else:
            self._totals[key] = (display, val, 1)

    def top_n(self, n: int = 5) -> list[VendorSpend]:
        """Extract top-N vendors via min-heap in O(M log N) time."""
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError(f"n must be a positive integer, got {n!r}.")
        return _select_top_n_from_aggregates(self._totals.values(), n=n)


def benchmark_ranking(n_vendors: int = 50_000, top_k: int = 10) -> dict[str, float]:
    """Benchmark O(M log K) min-heap top-K selection vs. O(M log M) full sort.

    Args:
        n_vendors: Number of distinct vendor totals to rank.
        top_k: Number of top spenders to select.

    Returns:
        Dict with ``heap_ms``, ``sort_ms``, and ``speedup``.
    """
    aggregates = [
        (f"Vendor_{i:06d}", float((i * 7919) % 100_000) / 10.0, (i % 12) + 1)
        for i in range(n_vendors)
    ]

    t0 = time.perf_counter()
    _ = _select_top_n_from_aggregates(aggregates, n=top_k)
    heap_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    _ = sorted(aggregates, key=lambda item: (-item[1], -item[2], item[0]))[:top_k]
    sort_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "n_vendors": float(n_vendors),
        "top_k": float(top_k),
        "heap_ms": heap_ms,
        "sort_ms": sort_ms,
        "speedup": sort_ms / max(heap_ms, 1e-9),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint running benchmarks for Trie, Hash Map, and Heap modules."""
    parser = argparse.ArgumentParser(prog="algo.ranking", description="Run Phase 9 DSA benchmarks.")
    parser.add_argument("--vendors", type=int, default=50_000, help="Vendors for heap benchmark.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K parameter for heap benchmark.")
    args = parser.parse_args(argv)

    trie_stats = benchmark_trie()
    dup_stats = benchmark_duplicates()
    heap_stats = benchmark_ranking(n_vendors=args.vendors, top_k=args.top_k)
    logger.info("Phase 9 benchmarks complete.")

    sys.stdout.write(
        "Phase 9 Data Structures & Algorithms Benchmark\n"
        "=====================================================================\n"
        f"1. Trie Autocomplete (n={int(trie_stats['n_vendors'])}, q={int(trie_stats['n_queries'])}):\n"
        f"   Trie O(P+S): {trie_stats['trie_query_ms']:.2f} ms  vs  Linear O(N*P): {trie_stats['linear_query_ms']:.2f} ms"
        f"  ({trie_stats['speedup']:.2f}x faster)\n"
        f"2. HashMap Duplicate Detection (n={int(dup_stats['n_invoices'])}):\n"
        f"   HashMap O(N): {dup_stats['hashmap_ms']:.2f} ms  vs  Pairwise O(N^2): {dup_stats['pairwise_ms']:.2f} ms"
        f"  ({dup_stats['speedup']:.2f}x faster)\n"
        f"3. Min-Heap Top-{int(heap_stats['top_k'])} Spenders (M={int(heap_stats['n_vendors'])}):\n"
        f"   Heap O(M log K): {heap_stats['heap_ms']:.2f} ms  vs  Sort O(M log M): {heap_stats['sort_ms']:.2f} ms"
        f"  ({heap_stats['speedup']:.2f}x faster)\n"
        "=====================================================================\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
