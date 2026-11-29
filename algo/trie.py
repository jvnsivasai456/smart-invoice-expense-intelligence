"""Trie (prefix tree) for fast case-insensitive vendor autocomplete.

Complexity Summary:
    - Insert(word):   O(L) time, O(L) worst-case new nodes, where L = len(word).
    - Contains(word): O(L) time, O(1) space.
    - Autocomplete(prefix, limit): O(P + S) time, where P = len(prefix) and S = nodes
      in the matching subtree (bounded early when collecting sorted/top results).
    - Space overall:  O(total characters across distinct vendor prefixes).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class TrieNode:
    """Single node in the vendor prefix tree."""

    children: dict[str, TrieNode] = field(default_factory=dict)
    is_end: bool = False
    display_name: str | None = None
    frequency: int = 0


class VendorTrie:
    """Case-insensitive Trie supporting vendor insertion, exact lookup, and prefix autocomplete."""

    def __init__(self) -> None:
        """Initialize an empty VendorTrie."""
        self._root: TrieNode = TrieNode()
        self._count: int = 0

    @property
    def size(self) -> int:
        """Return number of distinct vendors stored in the Trie."""
        return self._count

    def insert(self, vendor_name: str, weight: int = 1) -> None:
        """Insert a vendor name (or increment its frequency weight if present).

        Time complexity: O(L) where L is the normalized vendor name length.

        Args:
            vendor_name: Non-empty vendor name string.
            weight: Positive integer frequency increment (default 1).

        Raises:
            ValueError: If vendor_name is blank or weight is not a positive int.
        """
        if not isinstance(vendor_name, str) or not vendor_name.strip():
            raise ValueError("vendor_name must be a non-empty string.")
        if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
            raise ValueError(f"weight must be a positive integer, got {weight!r}.")

        display = " ".join(vendor_name.strip().split())
        normalized = display.casefold()

        node = self._root
        for ch in normalized:
            child = node.children.get(ch)
            if child is None:
                child = TrieNode()
                node.children[ch] = child
            node = child

        if not node.is_end:
            node.is_end = True
            node.display_name = display
            self._count += 1
        elif len(display) > 0 and node.display_name is None:
            node.display_name = display
        node.frequency += weight

    def insert_many(self, vendor_names: Iterable[str]) -> int:
        """Insert multiple vendor names into the Trie.

        Args:
            vendor_names: Iterable of vendor name strings.

        Returns:
            Number of insertions processed.
        """
        inserted = 0
        for name in vendor_names:
            self.insert(name)
            inserted += 1
        return inserted

    def contains(self, vendor_name: str) -> bool:
        """Return True if the exact vendor name (case-insensitive) exists in the Trie.

        Time complexity: O(L).
        """
        if not isinstance(vendor_name, str) or not vendor_name.strip():
            return False
        normalized = " ".join(vendor_name.strip().split()).casefold()
        node = self._find_node(normalized)
        return node is not None and node.is_end

    def autocomplete(self, prefix: str, limit: int = 10) -> list[str]:
        """Return up to ``limit`` vendor names matching ``prefix`` (case-insensitive).

        Results are ordered by descending frequency, then alphabetically.
        An empty/whitespace prefix returns top vendors overall up to ``limit``.

        Time complexity: O(P + S + M log M) where P = len(prefix), S = subtree size,
        and M = matched vendor count.

        Args:
            prefix: Prefix string to match.
            limit: Maximum suggestions to return (positive integer).

        Returns:
            List of matching vendor display names.

        Raises:
            ValueError: If prefix is not str or limit is not a positive integer.
        """
        if not isinstance(prefix, str):
            raise ValueError(f"prefix must be str, got {type(prefix).__name__}.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}.")

        normalized = " ".join(prefix.strip().split()).casefold()
        start_node = self._find_node(normalized) if normalized else self._root
        if start_node is None:
            return []

        matches: list[tuple[int, str]] = []
        self._collect(start_node, matches)
        matches.sort(key=lambda pair: (-pair[0], pair[1].casefold()))
        return [name for _, name in matches[:limit]]

    def delete(self, vendor_name: str) -> bool:
        """Remove a vendor from the Trie if present.

        Time complexity: O(L).

        Args:
            vendor_name: Vendor name to remove.

        Returns:
            True if removed, False if not found.
        """
        if not isinstance(vendor_name, str) or not vendor_name.strip():
            return False
        normalized = " ".join(vendor_name.strip().split()).casefold()
        path: list[tuple[TrieNode, str]] = []
        node = self._root
        for ch in normalized:
            child = node.children.get(ch)
            if child is None:
                return False
            path.append((node, ch))
            node = child
        if not node.is_end:
            return False

        node.is_end = False
        node.display_name = None
        node.frequency = 0
        self._count -= 1

        # Prune dangling leaf nodes bottom-up
        for parent, ch in reversed(path):
            child = parent.children[ch]
            if not child.is_end and not child.children:
                del parent.children[ch]
            else:
                break
        return True

    def _find_node(self, normalized_prefix: str) -> TrieNode | None:
        """Walk the Trie to the node corresponding to ``normalized_prefix``."""
        node = self._root
        for ch in normalized_prefix:
            child = node.children.get(ch)
            if child is None:
                return None
            node = child
        return node

    def _collect(self, node: TrieNode, out: list[tuple[int, str]]) -> None:
        """Collect all terminal vendor entries in the subtree rooted at ``node``."""
        stack: list[TrieNode] = [node]
        while stack:
            current = stack.pop()
            if current.is_end and current.display_name is not None:
                out.append((current.frequency, current.display_name))
            for ch in sorted(current.children.keys(), reverse=True):
                stack.append(current.children[ch])


def benchmark_trie(n_vendors: int = 10_000, n_queries: int = 500) -> dict[str, float]:
    """Benchmark Trie prefix autocomplete vs. linear list scan.

    Args:
        n_vendors: Number of synthetic vendors to index.
        n_queries: Number of prefix lookup queries to time.

    Returns:
        Dict with ``trie_build_ms``, ``trie_query_ms``, ``linear_query_ms``, and ``speedup``.
    """
    vendors = [f"Vendor_{i:05d}_Services" for i in range(n_vendors)]
    prefixes = [f"vendor_{i % 100:02d}" for i in range(n_queries)]

    t0 = time.perf_counter()
    trie = VendorTrie()
    trie.insert_many(vendors)
    build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for p in prefixes:
        trie.autocomplete(p, limit=10)
    trie_ms = (time.perf_counter() - t1) * 1000.0

    lowered = [v.casefold() for v in vendors]
    t2 = time.perf_counter()
    for p in prefixes:
        matches = [vendors[idx] for idx, v in enumerate(lowered) if v.startswith(p)]
        _ = sorted(matches)[:10]
    linear_ms = (time.perf_counter() - t2) * 1000.0

    speedup = linear_ms / max(trie_ms, 1e-9)
    return {
        "n_vendors": float(n_vendors),
        "n_queries": float(n_queries),
        "trie_build_ms": build_ms,
        "trie_query_ms": trie_ms,
        "linear_query_ms": linear_ms,
        "speedup": speedup,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to run the VendorTrie benchmark."""
    parser = argparse.ArgumentParser(prog="algo.trie", description="VendorTrie autocomplete benchmark.")
    parser.add_argument("--vendors", type=int, default=10_000, help="Number of vendors to index.")
    parser.add_argument("--queries", type=int, default=500, help="Number of prefix queries.")
    args = parser.parse_args(argv)

    stats = benchmark_trie(n_vendors=args.vendors, n_queries=args.queries)
    logger.info("Trie benchmark complete: speedup=%.2fx", stats["speedup"])
    sys.stdout.write(
        f"VendorTrie Benchmark (n={int(stats['n_vendors'])}, queries={int(stats['n_queries'])})\n"
        f"  Build Time  : {stats['trie_build_ms']:.2f} ms  [O(N * L)]\n"
        f"  Trie Query  : {stats['trie_query_ms']:.2f} ms  [O(P + S)]\n"
        f"  Linear Scan : {stats['linear_query_ms']:.2f} ms  [O(N * P)]\n"
        f"  Speedup     : {stats['speedup']:.2f}x\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
