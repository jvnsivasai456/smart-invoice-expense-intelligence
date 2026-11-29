"""Unit and benchmark tests for algo.trie."""

from __future__ import annotations

import pytest

from algo.trie import VendorTrie, benchmark_trie, main


def test_trie_insert_contains_and_autocomplete() -> None:
    """Verify Trie insertion, case-insensitive lookup, frequency ordering, and limits."""
    trie = VendorTrie()
    assert trie.size == 0

    trie.insert("Starbucks Coffee", weight=3)
    trie.insert("Staples Office", weight=2)
    trie.insert("Star Market", weight=1)
    trie.insert("Blue Bottle Coffee", weight=5)
    assert trie.size == 4

    # Case-insensitive and whitespace-normalized lookup
    assert trie.contains("  starbucks   coffee ") is True
    assert trie.contains("STAR") is False
    assert trie.contains("") is False

    # Prefix matching sorted by descending frequency then alpha
    assert trie.autocomplete("sta", limit=10) == [
        "Starbucks Coffee",
        "Staples Office",
        "Star Market",
    ]
    assert trie.autocomplete("st", limit=2) == ["Starbucks Coffee", "Staples Office"]
    assert trie.autocomplete("", limit=2) == ["Blue Bottle Coffee", "Starbucks Coffee"]
    assert trie.autocomplete("xyz") == []


def test_trie_delete_and_validation() -> None:
    """Verify node deletion prunes dangling branches and validates invalid arguments."""
    trie = VendorTrie()
    trie.insert_many(["Apple Store", "App Bakery"])
    assert trie.delete("Apple Store") is True
    assert trie.contains("Apple Store") is False
    assert trie.contains("App Bakery") is True
    assert trie.delete("Apple Store") is False
    assert trie.delete("") is False

    with pytest.raises(ValueError):
        trie.insert("   ")
    with pytest.raises(ValueError):
        trie.insert("Valid", weight=0)
    with pytest.raises(ValueError):
        trie.insert("Valid", weight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        trie.autocomplete("a", limit=0)
    with pytest.raises(ValueError):
        trie.autocomplete(123)  # type: ignore[arg-type]


def test_trie_benchmark_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify Trie benchmark and CLI execution."""
    stats = benchmark_trie(n_vendors=500, n_queries=50)
    assert stats["trie_query_ms"] >= 0.0
    assert stats["linear_query_ms"] >= 0.0
    assert main(["--vendors", "300", "--queries", "30"]) == 0
    out = capsys.readouterr().out
    assert "VendorTrie Benchmark" in out
    assert "O(P + S)" in out
