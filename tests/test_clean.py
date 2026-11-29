"""Unit tests for nlp.clean text normalization, OCR cleanup, and NLTK helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import nlp.clean as clean_mod
from nlp.clean import (
    NLPResourceError,
    clean_currency_token,
    clean_ocr_line,
    clean_ocr_text,
    lemmatize_tokens,
    normalize_for_comparison,
    normalize_whitespace,
    pos_tag_tokens,
    remove_stopwords,
    split_lines,
    strip_noise_characters,
    tokenize_text,
)


def test_normalize_whitespace_and_split_lines() -> None:
    """Verify whitespace normalization, Unicode cleanup, and line splitting."""
    raw = "  STARBUCKS\u00a0  COFFEE \r\n\r\n  Total:\t$15.39 \u2014 Paid  "
    assert normalize_whitespace(raw) == "STARBUCKS COFFEE Total: $15.39 - Paid"
    assert normalize_whitespace(raw, preserve_newlines=True) == (
        "STARBUCKS COFFEE\nTotal: $15.39 - Paid"
    )
    assert split_lines(raw, drop_empty=True) == [
        "STARBUCKS COFFEE",
        "Total: $15.39 - Paid",
    ]
    assert split_lines("a\n\nb", drop_empty=False) == ["a", "", "b"]

    with pytest.raises(ValueError):
        normalize_whitespace(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        normalize_whitespace("ok", preserve_newlines="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        split_lines("ok", drop_empty=1)  # type: ignore[arg-type]


def test_strip_noise_characters_and_clean_ocr_line() -> None:
    """Verify OCR border noise stripping preserves legitimate merchant punctuation."""
    assert strip_noise_characters("| COMCAST INTERNET") == "COMCAST INTERNET"
    assert strip_noise_characters("_ BEST BUY BUSINESS") == "BEST BUY BUSINESS"
    assert strip_noise_characters(". Monitor Stand 12 $44.50") == "Monitor Stand 12 $44.50"
    assert strip_noise_characters("\\\\\\a UTILITY") == "a UTILITY"
    assert strip_noise_characters("----------------------------------------") == ""
    assert strip_noise_characters("   :   ") == ""
    assert strip_noise_characters("PG&E ELECTRIC") == "PG&E ELECTRIC"
    assert strip_noise_characters("AT&T WIRELESS") == "AT&T WIRELESS"
    assert strip_noise_characters("- STARBUCKS COFFEE") == "STARBUCKS COFFEE"
    assert strip_noise_characters(", Sourdough Loaf a $5.49") == "Sourdough Loaf a $5.49"
    assert strip_noise_characters("COMCAST INTERNET :") == "COMCAST INTERNET"
    assert strip_noise_characters("AT&T WIRELESS ;") == "AT&T WIRELESS"
    assert strip_noise_characters("PANERA BREAD }") == "PANERA BREAD"
    assert strip_noise_characters("Organic Appics 2 $9.00 . |") == "Organic Appics 2 $9.00"
    assert strip_noise_characters("Acme Inc.") == "Acme Inc."
    assert strip_noise_characters("Widget (2pk)") == "Widget (2pk)"
    assert strip_noise_characters("- $5.00") == "- $5.00"

    assert clean_ocr_line("| SUBTOTAL:   $  101.99  ") == "SUBTOTAL: $101.99"
    assert clean_ocr_line("====") == ""


def test_clean_currency_token_and_clean_ocr_text() -> None:
    """Verify currency spacing cleanup, OCR digit repair, and multi-line cleaning."""
    assert clean_currency_token("TOTAL: $ 15.39") == "TOTAL: $15.39"
    assert clean_currency_token("SUBTOTAL: $  14.25") == "SUBTOTAL: $14.25"
    assert clean_currency_token("Item 10 . 50") == "Item 10.50"
    assert clean_currency_token("Total $1O.50 Order") == "Total $10.50 Order"
    assert clean_currency_token("Apples $5lbs $5INR") == "Apples $5lbs $5INR"

    raw_receipt = (
        ":\n"
        "_ BEST BUY BUSINESS\n"
        "----------------------------------------\n"
        "| Ergonomic Keyboard 1 $ 89.00\n"
        "TOTAL: $ 144.85\n"
    )
    assert clean_ocr_text(raw_receipt) == (
        "BEST BUY BUSINESS\n"
        "Ergonomic Keyboard 1 $89.00\n"
        "TOTAL: $144.85"
    )

    with pytest.raises(ValueError):
        clean_ocr_text(None)  # type: ignore[arg-type]


def test_nltk_tokenize_pos_stopwords_and_lemmatize() -> None:
    """Verify NLTK tokenization, POS tagging, stopword removal, and lemmatization."""
    tokens = tokenize_text("Buying Organic Apples & Croissants for $15.39!")
    assert "Apples" in tokens
    assert "15.39" in tokens

    lower_nopunct = tokenize_text(
        "Buying Organic Apples!",
        lowercase=True,
        strip_punctuation=True,
    )
    assert lower_nopunct == ["buying", "organic", "apples"]
    assert tokenize_text("   ") == []

    tagged = pos_tag_tokens(["Organic", "Apples"])
    assert len(tagged) == 2
    assert all(isinstance(tag, str) and tag for _, tag in tagged)

    filtered = remove_stopwords(["the", "coffee", "and", "croissant"], keep_words=["and"])
    assert filtered == ["coffee", "and", "croissant"]

    lemmas = lemmatize_tokens(["apples", "running"], pos_tags=[("apples", "NNS"), ("running", "VBG")])
    assert lemmas == ["apple", "run"]
    assert lemmatize_tokens(["croissants"]) == ["croissant"]

    with pytest.raises(ValueError):
        pos_tag_tokens("not-a-sequence")
    with pytest.raises(ValueError):
        lemmatize_tokens(["a", "b"], pos_tags=[("a", "NN")])


def test_nltk_fallback_and_strict_resource_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fallback behavior vs. NLPResourceError when NLTK corpora are inaccessible."""
    monkeypatch.setattr(
        clean_mod.nltk,
        "word_tokenize",
        lambda _t: (_ for _ in ()).throw(PermissionError("blocked")),
    )
    assert tokenize_text("Coffee $5.25", fallback=True) == ["Coffee", "$", "5.25"]
    with pytest.raises(NLPResourceError):
        tokenize_text("Coffee $5.25", fallback=False)

    monkeypatch.setattr(
        clean_mod.nltk,
        "pos_tag",
        lambda _t: (_ for _ in ()).throw(LookupError("missing tagger")),
    )
    fallback_tags = pos_tag_tokens(["Starbucks", "10.50", "$"], fallback=True)
    assert fallback_tags == [("Starbucks", "NNP"), ("10.50", "CD"), ("$", "$")]
    with pytest.raises(NLPResourceError):
        pos_tag_tokens(["Starbucks"], fallback=False)

    monkeypatch.setattr(
        clean_mod,
        "nltk_stopwords",
        SimpleNamespace(words=lambda _lang: (_ for _ in ()).throw(LookupError("missing stopwords"))),
    )
    assert remove_stopwords(["the", "latte"], fallback=True) == ["latte"]
    with pytest.raises(NLPResourceError):
        remove_stopwords(["the", "latte"], fallback=False)

    monkeypatch.setattr(
        clean_mod.WordNetLemmatizer,
        "lemmatize",
        lambda _self, _w, pos="n": (_ for _ in ()).throw(LookupError("missing wordnet")),
    )
    assert lemmatize_tokens(["Apples"], pos_tags=[("Apples", "NNS")], fallback=True) == ["apples"]
    with pytest.raises(NLPResourceError):
        lemmatize_tokens(["Apples"], pos_tags=[("Apples", "NNS")], fallback=False)


def test_normalize_for_comparison() -> None:
    """Verify case/spacing-insensitive comparison helper."""
    assert normalize_for_comparison("Butter Croissant") == normalize_for_comparison(
        "ButterCroissant"
    )
    assert normalize_for_comparison("USB-C Hub") == "usbchub"
