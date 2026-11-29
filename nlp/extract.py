"""Structured invoice and receipt field extraction using regex and NLTK.

Extracts vendor name, normalized ISO date, invoice number, subtotal, tax, total,
currency, and line items from raw or OCR receipt text, and evaluates field-level
accuracy against ground-truth JSON labels.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import nltk

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import (
    DEFAULT_CURRENCY,
    IMAGES_DIR,
    LABELS_DIR,
    NLP_CURRENCY_SYMBOLS,
    NLP_FUZZY_MATCH_THRESHOLD,
    NLP_MIN_VENDOR_CHARS,
    NLP_TOTAL_TOLERANCE,
    NLP_VENDOR_SCAN_LINES,
    get_logger,
)
from nlp.clean import (
    clean_ocr_line,
    clean_ocr_text,
    normalize_for_comparison,
    pos_tag_tokens,
    remove_stopwords,
    split_lines,
    tokenize_text,
)

logger = get_logger(__name__)

_SUPPORTED_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)

_METADATA_LINE_RE = re.compile(
    r"(?i)^(?:invoice|inv|receipt|sales\s+receipt|tax\s+invoice|customer\s+copy|merchant\s+copy|"
    r"order|ref|date|dated|time|tel|phone|fax|www\.|https?://|"
    r"sub[\s\-]?total|sales\s+tax|tax|vat|gst|grand\s+total|"
    r"total(?:\s+due)?(?=\s*(?:[:$€£₹¥]|items?\b|qty\b|quantity\b|count\b|weight\b|savings\b|discount\b|\d+\.\d{2}|$))|"
    r"amount|balance|change|cash|card|payment|thank\s+you)\b"
)
_TABLE_HEADER_RE = re.compile(
    r"(?i)^(?:item|\[?\(?[1i]tem|desc(?:ription)?)\b.*\b(?:qty|quantity|amount|price|total)\b"
)
_AMOUNT_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}"
_SUMMARY_START_RE = re.compile(
    rf"(?i)^(?:sub[\s\-]?total|sales\s+tax|tax|vat|gst|grand\s+total|"
    rf"total(?:\s+due)?(?=\s*(?:[:$€£₹¥]|{_AMOUNT_PATTERN}|$))|"
    rf"amount\s+due|balance\s+due|thank\s+you)\b"
)
_INVOICE_NUM_RE = re.compile(
    r"(?i)\b(?:invoice|inv|receipt|order|ref)(?P<sep>(?:\s*(?:no\.?|num(?:ber)?|#))?\s*[:#-]?\s*)"
    r"(?P<num>[A-Z0-9](?:[A-Z0-9\-_/]{0,24}[A-Z0-9])?)\b"
)
_DATE_LINE_HINT_RE = re.compile(r"(?i)\b(?:date|dated|issued|txn|invoice\s+date)\b")
_NON_DATE_LINE_RE = re.compile(r"(?i)^(?:tel|phone|fax|invoice|inv|receipt|order|ref)\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})(?!\d)")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")
_MONTH_NAME_DATE_RE = re.compile(
    r"\b((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{2,4})\b",
    re.IGNORECASE,
)
_DAY_MONTH_NAME_DATE_RE = re.compile(
    r"\b(\d{1,2}(?:st|nd|rd|th)?[\s-]+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)[\s,-]+\d{2,4})\b",
    re.IGNORECASE,
)

_MONEY_TOKEN_RE = re.compile(
    rf"(?<![\d.])([$€£₹¥]?\s*{_AMOUNT_PATTERN}|[$€£₹¥]\s*(?:\d{{1,3}}(?:,\d{{3}})+|\d+))(?!\s*%)"
)
_SUBTOTAL_LINE_RE = re.compile(
    rf"(?i)\bsub[\s\-]?total\b[^0-9\n]*([$€£₹¥]?\s*{_AMOUNT_PATTERN}|[$€£₹¥]\s*(?:\d{{1,3}}(?:,\d{{3}})+|\d+))(?!\s*%)"
)
_TAX_KEYWORD_RE = re.compile(r"(?i)\b(?:sales\s+)?(?:tax|vat|gst)\b")
_TOTAL_KEYWORD_RE = re.compile(
    r"(?i)\b(?:grand\s+total|total\s+due|amount\s+due|balance\s+due|"
    r"total(?!\s+(?:savings|discount|items?|qty|quantity|count|tax)\b))\b"
)

_ITEM_QTY_UNIT_TOTAL_RE = re.compile(
    rf"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s*[xX@]\s*[$€£₹¥]?\s*(?P<unit>{_AMOUNT_PATTERN})\s*(?:=\s*)?"
    rf"[$€£₹¥]?\s*(?P<total>{_AMOUNT_PATTERN})$"
)
_ITEM_QTY_TOTAL_RE = re.compile(
    rf"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s+[$€£₹¥]?\s*(?P<total>{_AMOUNT_PATTERN})$"
)
_ITEM_LEAD_QTY_TOTAL_RE = re.compile(
    rf"^(?P<qty>\d+(?:\.\d+)?)\s*[xX@]\s+(?P<desc>.+?)\s+[$€£₹¥]?\s*(?P<total>{_AMOUNT_PATTERN})$"
)
_ITEM_NO_QTY_TOTAL_RE = re.compile(
    rf"^(?P<desc>.+?)\s+[$€£₹¥]\s*(?P<total>{_AMOUNT_PATTERN})$"
)
_MONEY_ONLY_RE = re.compile(rf"[$€£₹¥]?\s*{_AMOUNT_PATTERN}")

_CHUNK_GRAMMAR: str = r"""
    VENDOR_NP: {<NNP|NNPS>+(?:<CC><NNP|NNPS>+)?}
    ITEM_NP: {<JJ|JJR|JJS|NN|NNS|NNP|NNPS>+}
"""


class ExtractionError(Exception):
    """Raised when structured extraction or evaluation encounters invalid inputs/files."""


@dataclass(slots=True)
class ExtractedLineItem:
    """Structured representation of a single extracted invoice line item."""

    description: str
    quantity: float = 1.0
    unit_price: float = 0.0
    line_total: float = 0.0

    def __post_init__(self) -> None:
        """Validate line item fields and numeric constraints."""
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("ExtractedLineItem.description must be a non-empty string.")
        self.description = self.description.strip()

        for attr in ("quantity", "unit_price", "line_total"):
            val = getattr(self, attr)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"ExtractedLineItem.{attr} must be numeric, got {val!r}.")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"ExtractedLineItem.{attr} must be finite, got {val!r}.")
            setattr(self, attr, fval)

        if self.quantity <= 0:
            raise ValueError(f"ExtractedLineItem.quantity must be > 0, got {self.quantity}.")
        if self.unit_price < 0 or self.line_total < 0:
            raise ValueError("ExtractedLineItem prices must be non-negative.")


@dataclass(slots=True)
class ExtractedInvoice:
    """Structured fields extracted from an invoice or receipt transcript."""

    vendor: str | None = None
    invoice_date: str | None = None
    invoice_number: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    currency: str = DEFAULT_CURRENCY
    items: list[ExtractedLineItem] = field(default_factory=list)
    raw_text: str = ""
    cleaned_text: str = ""
    tokens: list[str] = field(default_factory=list)
    pos_tags: list[tuple[str, str]] = field(default_factory=list)
    noun_chunks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert extracted invoice fields into a JSON-serializable dictionary."""
        return {
            "vendor": self.vendor,
            "invoice_date": self.invoice_date,
            "invoice_number": self.invoice_number,
            "subtotal": self.subtotal,
            "tax": self.tax,
            "total": self.total,
            "currency": self.currency,
            "items": [asdict(item) for item in self.items],
        }


@dataclass(frozen=True, slots=True)
class ExtractionEvalRow:
    """Per-receipt evaluation outcomes comparing extracted fields to ground truth."""

    receipt_id: str
    source: str
    vendor_match: bool
    date_match: bool
    total_match: bool
    invoice_number_match: bool
    items_strict_match: bool
    items_normalized_match: bool
    item_precision: float
    item_recall: float
    item_f1: float
    extracted_vendor: str | None
    expected_vendor: str
    extracted_date: str | None
    expected_date: str
    extracted_total: float | None
    expected_total: float


@dataclass(frozen=True, slots=True)
class ExtractionEvalReport:
    """Aggregate field-level accuracy report across evaluated receipts."""

    source: str
    rows: tuple[ExtractionEvalRow, ...]

    @property
    def count(self) -> int:
        """Return number of evaluated receipts."""
        return len(self.rows)

    @property
    def vendor_accuracy(self) -> float:
        """Return percentage of exact (case-insensitive) vendor matches."""
        return _pct(sum(1 for r in self.rows if r.vendor_match), self.count)

    @property
    def date_accuracy(self) -> float:
        """Return percentage of exact normalized ISO date matches."""
        return _pct(sum(1 for r in self.rows if r.date_match), self.count)

    @property
    def total_accuracy(self) -> float:
        """Return percentage of total amount matches within configured tolerance."""
        return _pct(sum(1 for r in self.rows if r.total_match), self.count)

    @property
    def invoice_number_accuracy(self) -> float:
        """Return percentage of exact invoice number matches."""
        return _pct(sum(1 for r in self.rows if r.invoice_number_match), self.count)

    @property
    def line_items_strict_accuracy(self) -> float:
        """Return percentage of receipts with all line items matching strictly."""
        return _pct(sum(1 for r in self.rows if r.items_strict_match), self.count)

    @property
    def line_items_normalized_accuracy(self) -> float:
        """Return percentage of receipts with all line items matching after normalization."""
        return _pct(sum(1 for r in self.rows if r.items_normalized_match), self.count)

    @property
    def mean_item_precision(self) -> float:
        """Return mean per-receipt line-item precision percentage."""
        return _mean([r.item_precision * 100.0 for r in self.rows])

    @property
    def mean_item_recall(self) -> float:
        """Return mean per-receipt line-item recall percentage."""
        return _mean([r.item_recall * 100.0 for r in self.rows])

    @property
    def mean_item_f1(self) -> float:
        """Return mean per-receipt line-item F1 percentage."""
        return _mean([r.item_f1 * 100.0 for r in self.rows])


def _pct(num: int, denom: int) -> float:
    """Compute percentage safely in ``[0.0, 100.0]``."""
    return (num / denom) * 100.0 if denom > 0 else 0.0


def _mean(values: Sequence[float]) -> float:
    """Compute arithmetic mean, returning 0.0 when empty."""
    return float(sum(values) / len(values)) if values else 0.0


def _parse_money(raw_amount: str) -> float | None:
    """Parse a currency/decimal string into a finite non-negative float."""
    cleaned = re.sub(r"[$€£₹¥,\s]", "", raw_amount)
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return round(val, 2)


def extract_noun_chunks(pos_tags: Sequence[tuple[str, str]]) -> list[str]:
    """Extract noun-phrase chunks from POS-tagged tokens using ``nltk.RegexpParser``.

    Args:
        pos_tags: Sequence of ``(token, Penn_Treebank_tag)`` tuples.

    Returns:
        Deduplicated list of noun-phrase chunk strings preserving order.

    Raises:
        ValueError: If ``pos_tags`` is not a sequence.
    """
    if isinstance(pos_tags, (str, bytes)) or not isinstance(pos_tags, Sequence):
        raise ValueError(f"pos_tags must be a sequence, got {type(pos_tags).__name__}.")
    if not pos_tags:
        return []

    parser = nltk.RegexpParser(_CHUNK_GRAMMAR)
    tree = parser.parse(list(pos_tags))
    chunks: list[str] = []
    seen: set[str] = set()
    for subtree in tree.subtrees(filter=lambda t: t.label() in {"VENDOR_NP", "ITEM_NP"}):
        phrase = " ".join(word for word, _ in subtree.leaves()).strip()
        key = phrase.lower()
        if phrase and key not in seen:
            seen.add(key)
            chunks.append(phrase)
    return chunks


def extract_currency(text: str) -> str:
    """Detect receipt currency code from symbols or ISO currency codes.

    Args:
        text: Cleaned or raw receipt text.

    Returns:
        ISO-4217 currency code (e.g., ``"USD"``), defaulting to ``DEFAULT_CURRENCY``.

    Raises:
        ValueError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}.")
    for symbol, code in NLP_CURRENCY_SYMBOLS.items():
        if len(symbol) == 1 and symbol in text:
            return code
    for token in tokenize_text(text, strip_punctuation=True):
        upper = token.upper()
        if upper in NLP_CURRENCY_SYMBOLS:
            return NLP_CURRENCY_SYMBOLS[upper]
    return DEFAULT_CURRENCY


def _score_vendor_candidate(line: str, index: int, noun_chunk_set: set[str]) -> float:
    """Score a candidate header line as the receipt merchant/vendor name."""
    alpha_chars = sum(1 for ch in line if ch.isalpha())
    if alpha_chars < NLP_MIN_VENDOR_CHARS:
        return -1.0
    if _METADATA_LINE_RE.match(line) or _TABLE_HEADER_RE.match(line):
        return -1.0
    if _ISO_DATE_RE.search(line) or _SLASH_DATE_RE.search(line) or _MONEY_ONLY_RE.search(line):
        return -1.0
    if ":" in line:
        prefix = line.split(":", 1)[0].strip().lower()
        if prefix in {"invoice", "inv", "date", "receipt", "order", "subtotal", "tax", "total"}:
            return -1.0

    tokens = tokenize_text(line, strip_punctuation=True)
    if not tokens:
        return -1.0
    tagged = pos_tag_tokens(tokens)
    proper_ratio = sum(1 for _, tag in tagged if tag.startswith("NN")) / len(tagged)
    alpha_ratio = alpha_chars / max(1, len(line.replace(" ", "")))

    score = max(0.0, 3.0 - 0.5 * index)
    score += 2.0 * proper_ratio
    score += 1.5 * alpha_ratio
    if line.isupper():
        score += 1.2
    elif line.istitle():
        score += 0.8
    if line.lower() in noun_chunk_set:
        score += 1.0
    return score


def extract_vendor(
    lines: Sequence[str],
    *,
    noun_chunks: Sequence[str] | None = None,
) -> str | None:
    """Extract the vendor/merchant name from the top lines of a receipt.

    Combines positional header heuristics with NLTK tokenization and POS tagging
    to identify the most likely merchant name while rejecting metadata headers.

    Args:
        lines: Cleaned non-empty lines of receipt text.
        noun_chunks: Optional precomputed noun chunks for reinforcement scoring.

    Returns:
        Extracted vendor name string, or None if no plausible vendor is found.

    Raises:
        ValueError: If ``lines`` is not a valid sequence of strings.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise ValueError(f"lines must be a sequence of strings, got {type(lines).__name__}.")

    chunk_set = {c.lower() for c in (noun_chunks or ())}
    best_line: str | None = None
    best_score = 0.0

    for idx, raw_line in enumerate(lines[:NLP_VENDOR_SCAN_LINES]):
        candidate = clean_ocr_line(raw_line)
        if not candidate:
            continue
        score = _score_vendor_candidate(candidate, idx, chunk_set)
        if score > best_score:
            best_score = score
            best_line = candidate

    return best_line


def _parse_date_candidate(candidate: str) -> str | None:
    """Parse a matched date substring into a validated ISO ``YYYY-MM-DD`` string."""
    cleaned = re.sub(r"\s+", " ", candidate.strip()).replace(",", "")
    cleaned = re.sub(r"(\d{1,2})(?:st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)

    # 1. Explicit ISO YYYY-MM-DD / YYYY/MM/DD
    iso_m = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", cleaned)
    if iso_m:
        y, m, d = int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3))
        try:
            return datetime(y, m, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    # 2. Numeric MM/DD/YYYY or DD/MM/YYYY (disambiguate when first part > 12)
    slash_m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", cleaned)
    if slash_m:
        p1, p2, p3 = slash_m.group(1), slash_m.group(2), slash_m.group(3)
        year_fmt = "%Y" if len(p3) == 4 else "%y"
        if int(p1) > 12:
            formats = [f"%d/%m/{year_fmt}"]
        elif int(p2) > 12:
            formats = [f"%m/%d/{year_fmt}"]
        else:
            formats = [f"%m/%d/{year_fmt}", f"%d/%m/{year_fmt}"]
        normalized_slash = f"{p1}/{p2}/{p3}"
        for fmt in formats:
            try:
                return datetime.strptime(normalized_slash, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        return None

    # 3. Month-name dates (e.g., 'Oct 08 2026', '08-Oct-2026', 'October 8 2026')
    normalized_text = re.sub(r"-+", " ", cleaned)
    for fmt in ("%b %d %Y", "%B %d %Y", "%b %d %y", "%B %d %y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(normalized_text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def extract_invoice_date(text: str) -> str | None:
    """Extract and normalize an invoice date to ISO ``YYYY-MM-DD`` format.

    Prioritizes lines containing date keywords (``Date:``, ``Dated:``, ``Issued:``)
    before scanning remaining lines, and ignores phone/fax/reference lines that
    lack explicit date keywords.

    Args:
        text: Cleaned or raw receipt text.

    Returns:
        Normalized ``YYYY-MM-DD`` date string, or None if no valid date is found.

    Raises:
        ValueError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}.")

    lines = split_lines(text, drop_empty=True)
    prioritized = sorted(
        lines,
        key=lambda ln: 0 if _DATE_LINE_HINT_RE.search(ln) else 1,
    )
    patterns = (_ISO_DATE_RE, _MONTH_NAME_DATE_RE, _DAY_MONTH_NAME_DATE_RE, _SLASH_DATE_RE)
    for line in prioritized:
        has_hint = bool(_DATE_LINE_HINT_RE.search(line))
        if not has_hint and _NON_DATE_LINE_RE.match(line):
            continue
        for pattern in patterns:
            for match in pattern.finditer(line):
                parsed = _parse_date_candidate(match.group(1))
                if parsed is not None:
                    return parsed
    return None


def extract_invoice_number(text: str) -> str | None:
    """Extract the invoice or receipt reference number.

    Args:
        text: Cleaned or raw receipt text.

    Returns:
        Invoice number string (must contain at least one digit), or None.

    Raises:
        ValueError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}.")

    for line in split_lines(text, drop_empty=True):
        match = _INVOICE_NUM_RE.search(line)
        if match:
            sep = match.group("sep")
            candidate = match.group("num").strip(".,;:")
            if not any(ch.isdigit() for ch in candidate):
                continue
            has_explicit_marker = any(ch in sep for ch in (":", "#", "-")) or bool(
                re.search(r"(?i)\b(?:no|num|number)\b", sep)
            )
            if not has_explicit_marker and (
                _ISO_DATE_RE.fullmatch(candidate) or _SLASH_DATE_RE.fullmatch(candidate)
            ):
                continue
            return candidate
    return None


def _extract_last_money_after(line: str, start_pos: int) -> float | None:
    """Return the last non-percentage monetary amount found after ``start_pos``."""
    matches = list(_MONEY_TOKEN_RE.finditer(line, pos=start_pos))
    if not matches:
        return None
    return _parse_money(matches[-1].group(1))


def extract_totals(text: str) -> tuple[float | None, float | None, float | None]:
    """Extract ``(subtotal, tax, total)`` monetary amounts from receipt text.

    Args:
        text: Cleaned or raw receipt text.

    Returns:
        Tuple of ``(subtotal, tax, total)`` floats (or None for absent fields).

    Raises:
        ValueError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}.")

    lines = [clean_ocr_line(ln) for ln in split_lines(text, drop_empty=True)]
    lines = [ln for ln in lines if ln]

    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None

    for line in reversed(lines):
        if subtotal is None:
            sub_m = _SUBTOTAL_LINE_RE.search(line)
            if sub_m:
                subtotal = _parse_money(sub_m.group(1))
                continue

        if tax is None:
            tax_kw = _TAX_KEYWORD_RE.search(line)
            if tax_kw:
                parsed_tax = _extract_last_money_after(line, tax_kw.end())
                if parsed_tax is not None:
                    tax = parsed_tax
                continue

        if total is None and not re.search(r"(?i)\bsub[\s\-]?total\b", line):
            tot_kw = _TOTAL_KEYWORD_RE.search(line)
            if tot_kw:
                parsed_total = _extract_last_money_after(line, tot_kw.end())
                if parsed_total is not None:
                    total = parsed_total

    if total is None and subtotal is not None and tax is not None:
        total = round(subtotal + tax, 2)

    return subtotal, tax, total


def _is_valid_item_description(description: str) -> bool:
    """Validate an item description using metadata guards and NLTK POS/stopword checks."""
    desc = description.strip(" .:-_|")
    if len(desc) < 2:
        return False
    if _METADATA_LINE_RE.match(desc) or _TABLE_HEADER_RE.match(desc):
        return False
    if sum(1 for ch in desc if ch.isalpha()) < 2:
        return False

    # Split joined CamelCase boundaries (e.g., OCR 'WirelessMouse') before POS tagging.
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", desc)
    tokens = tokenize_text(spaced, strip_punctuation=True)
    if not tokens:
        return False
    tagged = pos_tag_tokens(tokens)
    has_lexical = any(
        tag.startswith(("NN", "JJ", "VB", "RB")) and any(c.isalpha() for c in tok)
        for tok, tag in tagged
    )
    if has_lexical:
        return True
    non_stop_alpha = [tok for tok in remove_stopwords(tokens) if any(c.isalpha() for c in tok)]
    return bool(non_stop_alpha)


def extract_line_items(lines: Sequence[str]) -> list[ExtractedLineItem]:
    """Extract structured line items from cleaned receipt lines using regex and NLTK.

    Args:
        lines: Sequence of cleaned receipt lines.

    Returns:
        List of ``ExtractedLineItem`` objects parsed from the receipt body.

    Raises:
        ValueError: If ``lines`` is not a sequence of strings.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise ValueError(f"lines must be a sequence of strings, got {type(lines).__name__}.")

    cleaned_lines = [clean_ocr_line(ln) for ln in lines]
    cleaned_lines = [ln for ln in cleaned_lines if ln]
    if not cleaned_lines:
        return []

    start_idx = 0
    for idx, line in enumerate(cleaned_lines):
        if _TABLE_HEADER_RE.match(line):
            start_idx = idx + 1
            break

    items: list[ExtractedLineItem] = []
    for line in cleaned_lines[start_idx:]:
        if _SUMMARY_START_RE.match(line):
            break
        if _METADATA_LINE_RE.match(line) or _TABLE_HEADER_RE.match(line):
            continue

        desc: str | None = None
        qty: float = 1.0
        unit_price: float | None = None
        line_total: float | None = None

        m_full = _ITEM_QTY_UNIT_TOTAL_RE.match(line)
        if m_full:
            desc = m_full.group("desc")
            qty = float(m_full.group("qty"))
            unit_price = _parse_money(m_full.group("unit"))
            line_total = _parse_money(m_full.group("total"))
        else:
            m_lead = _ITEM_LEAD_QTY_TOTAL_RE.match(line)
            if m_lead:
                desc = m_lead.group("desc")
                qty = float(m_lead.group("qty"))
                line_total = _parse_money(m_lead.group("total"))
            else:
                m_qty = _ITEM_QTY_TOTAL_RE.match(line)
                if m_qty:
                    desc = m_qty.group("desc")
                    qty = float(m_qty.group("qty"))
                    line_total = _parse_money(m_qty.group("total"))
                else:
                    m_no_qty = _ITEM_NO_QTY_TOTAL_RE.match(line)
                    if m_no_qty:
                        desc = m_no_qty.group("desc")
                        qty = 1.0
                        line_total = _parse_money(m_no_qty.group("total"))

        if desc is None or line_total is None or qty <= 0:
            continue
        desc = desc.strip(" .:-_|")
        if not _is_valid_item_description(desc):
            continue

        resolved_unit = unit_price if unit_price is not None else round(line_total / qty, 2)
        items.append(
            ExtractedLineItem(
                description=desc,
                quantity=qty,
                unit_price=resolved_unit,
                line_total=line_total,
            )
        )

    return items


def extract_invoice_fields(text: str) -> ExtractedInvoice:
    """Run full cleaning, NLTK linguistic analysis, and structured field extraction.

    Args:
        text: Raw or OCR-produced receipt/invoice text.

    Returns:
        ``ExtractedInvoice`` populated with extracted fields and NLTK annotations.

    Raises:
        ValueError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}.")

    cleaned = clean_ocr_text(text)
    if not cleaned:
        return ExtractedInvoice(
            raw_text=text,
            cleaned_text="",
            currency=DEFAULT_CURRENCY,
        )

    lines = split_lines(cleaned, drop_empty=True)
    tokens = tokenize_text(cleaned, strip_punctuation=False)
    pos_tags = pos_tag_tokens(tokens)
    noun_chunks = extract_noun_chunks(pos_tags)

    vendor = extract_vendor(lines, noun_chunks=noun_chunks)
    invoice_date = extract_invoice_date(cleaned)
    invoice_number = extract_invoice_number(cleaned)
    currency = extract_currency(cleaned)
    subtotal, tax, total = extract_totals(cleaned)
    items = extract_line_items(lines)

    return ExtractedInvoice(
        vendor=vendor,
        invoice_date=invoice_date,
        invoice_number=invoice_number,
        subtotal=subtotal,
        tax=tax,
        total=total,
        currency=currency,
        items=items,
        raw_text=text,
        cleaned_text=cleaned,
        tokens=tokens,
        pos_tags=pos_tags,
        noun_chunks=noun_chunks,
    )


def _load_label_json(label_path: Path) -> dict[str, Any]:
    """Load and validate a ground-truth receipt JSON label file."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Ground-truth label file not found: {label_path}")
    try:
        payload = json.loads(label_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(f"Failed to parse label JSON '{label_path}': {exc}") from exc

    required_keys = ("vendor", "date", "total", "items", "raw_text")
    if not isinstance(payload, dict) or any(key not in payload for key in required_keys):
        raise ExtractionError(
            f"Label JSON '{label_path}' missing required keys {required_keys}."
        )
    if not isinstance(payload["items"], list) or not all(
        isinstance(item, dict)
        and {"description", "quantity", "line_total"}.issubset(item.keys())
        for item in payload["items"]
    ):
        raise ExtractionError(
            f"Label JSON '{label_path}' has malformed 'items' entries."
        )
    return payload


def _score_line_items(
    extracted_items: Sequence[ExtractedLineItem],
    expected_items: Sequence[dict[str, Any]],
) -> tuple[bool, bool, float, float, float]:
    """Compare extracted line items against ground truth (strict, normalized, P/R/F1)."""
    if not expected_items and not extracted_items:
        return True, True, 1.0, 1.0, 1.0
    if not expected_items or not extracted_items:
        return False, False, 0.0, 0.0, 0.0

    strict_match = len(extracted_items) == len(expected_items)
    if strict_match:
        for ext, exp in zip(extracted_items, expected_items):
            exp_desc = str(exp["description"]).strip().lower()
            exp_qty = float(exp["quantity"])
            exp_total = float(exp["line_total"])
            if (
                ext.description.strip().lower() != exp_desc
                or abs(ext.quantity - exp_qty) > 1e-3
                or abs(ext.line_total - exp_total) > NLP_TOTAL_TOLERANCE
            ):
                strict_match = False
                break

    # Normalized/fuzzy matching per expected item (one-to-one greedy matching)
    used_ext: set[int] = set()
    matched = 0
    for exp in expected_items:
        exp_norm = normalize_for_comparison(str(exp["description"]))
        exp_total = float(exp["line_total"])
        for idx, ext in enumerate(extracted_items):
            if idx in used_ext:
                continue
            if abs(ext.line_total - exp_total) > NLP_TOTAL_TOLERANCE:
                continue
            ext_norm = normalize_for_comparison(ext.description)
            sim = SequenceMatcher(None, ext_norm, exp_norm, autojunk=False).ratio()
            if ext_norm == exp_norm or sim >= NLP_FUZZY_MATCH_THRESHOLD:
                used_ext.add(idx)
                matched += 1
                break

    precision = matched / len(extracted_items)
    recall = matched / len(expected_items)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    normalized_match = (
        len(extracted_items) == len(expected_items) and matched == len(expected_items)
    )
    return strict_match, normalized_match, precision, recall, f1


def _build_eval_row(
    receipt_id: str,
    source: str,
    extracted: ExtractedInvoice,
    label: dict[str, Any],
) -> ExtractionEvalRow:
    """Score one ``ExtractedInvoice`` against a ground-truth label dictionary."""
    exp_vendor = str(label["vendor"]).strip()
    ext_vendor = extracted.vendor.strip() if extracted.vendor else None
    vendor_match = (
        ext_vendor is not None and ext_vendor.lower() == exp_vendor.lower()
    )

    exp_date = str(label["date"]).strip()
    date_match = extracted.invoice_date == exp_date

    exp_total = float(label["total"])
    total_match = (
        extracted.total is not None
        and abs(extracted.total - exp_total) <= NLP_TOTAL_TOLERANCE
    )

    exp_inv_num = str(label.get("invoice_number", "")).strip()
    ext_inv_num = extracted.invoice_number.strip() if extracted.invoice_number else None
    invoice_number_match = (
        bool(exp_inv_num)
        and ext_inv_num is not None
        and ext_inv_num.lower() == exp_inv_num.lower()
    )

    strict_ok, norm_ok, prec, rec, f1 = _score_line_items(
        extracted.items,
        label["items"],
    )

    return ExtractionEvalRow(
        receipt_id=receipt_id,
        source=source,
        vendor_match=vendor_match,
        date_match=date_match,
        total_match=total_match,
        invoice_number_match=invoice_number_match,
        items_strict_match=strict_ok,
        items_normalized_match=norm_ok,
        item_precision=prec,
        item_recall=rec,
        item_f1=f1,
        extracted_vendor=ext_vendor,
        expected_vendor=exp_vendor,
        extracted_date=extracted.invoice_date,
        expected_date=exp_date,
        extracted_total=extracted.total,
        expected_total=exp_total,
    )


def evaluate_on_ground_truth_text(
    labels_dir: Path | str = LABELS_DIR,
    *,
    limit: int | None = None,
) -> ExtractionEvalReport:
    """Evaluate NLP extraction directly on clean ground-truth ``raw_text`` labels.

    Args:
        labels_dir: Directory containing ground-truth ``*.json`` receipt labels.
        limit: Optional maximum number of labels to evaluate.

    Returns:
        ``ExtractionEvalReport`` summarizing field-level extraction accuracy.

    Raises:
        FileNotFoundError: If ``labels_dir`` does not exist.
        ValueError: If ``limit`` is invalid.
        ExtractionError: If no label files exist or JSON parsing fails.
    """
    lbl_dir = Path(labels_dir)
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {lbl_dir}")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")

    label_paths = sorted(p for p in lbl_dir.glob("*.json") if p.is_file())
    if not label_paths:
        raise ExtractionError(f"No JSON label files found in {lbl_dir}.")
    if limit is not None:
        label_paths = label_paths[:limit]

    rows: list[ExtractionEvalRow] = []
    for label_path in label_paths:
        payload = _load_label_json(label_path)
        receipt_id = str(payload.get("receipt_id") or label_path.stem)
        extracted = extract_invoice_fields(payload["raw_text"])
        rows.append(_build_eval_row(receipt_id, "ground_truth_text", extracted, payload))

    return ExtractionEvalReport(source="ground_truth_text", rows=tuple(rows))


def evaluate_on_ocr_images(
    images_dir: Path | str = IMAGES_DIR,
    labels_dir: Path | str = LABELS_DIR,
    *,
    limit: int | None = None,
    preprocess_stage: str = "deskewed",
    engine: Any | None = None,
) -> ExtractionEvalReport:
    """Evaluate end-to-end extraction from preprocessed Tesseract OCR outputs.

    Args:
        images_dir: Directory containing receipt images.
        labels_dir: Directory containing matching ``<stem>.json`` ground-truth labels.
        limit: Optional maximum number of images to evaluate.
        preprocess_stage: OpenCV preprocessing stage passed to ``OCREngine``.
        engine: Optional preconfigured ``OCREngine`` instance.

    Returns:
        ``ExtractionEvalReport`` summarizing end-to-end OCR + NLP accuracy.

    Raises:
        FileNotFoundError: If directories or matching label files are missing.
        ValueError: If ``limit`` is invalid.
        ExtractionError: If no images are found or OCR execution fails.
    """
    from vision.ocr import OCREngine, OCRError

    img_dir = Path(images_dir)
    lbl_dir = Path(labels_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {lbl_dir}")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")

    image_paths = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ExtractionError(f"No receipt images found in {img_dir}.")
    if limit is not None:
        image_paths = image_paths[:limit]

    active_engine = engine if engine is not None else OCREngine(preprocess_stage=preprocess_stage)
    rows: list[ExtractionEvalRow] = []

    for img_path in image_paths:
        label_path = lbl_dir / f"{img_path.stem}.json"
        payload = _load_label_json(label_path)
        try:
            ocr_result = active_engine.recognize_file(
                img_path,
                preprocess=True,
                preprocess_stage=preprocess_stage,
            )
        except OCRError as exc:
            raise ExtractionError(f"OCR failed for '{img_path}': {exc}") from exc

        extracted = extract_invoice_fields(ocr_result.text)
        row = _build_eval_row(img_path.stem, f"preprocessed_ocr:{preprocess_stage}", extracted, payload)
        rows.append(row)

    return ExtractionEvalReport(source=f"preprocessed_ocr ({preprocess_stage})", rows=tuple(rows))


def format_evaluation_report(
    gt_report: ExtractionEvalReport,
    ocr_report: ExtractionEvalReport | None = None,
) -> str:
    """Format field-level extraction accuracy reports into a readable table."""
    reports = [gt_report] + ([ocr_report] if ocr_report is not None else [])
    lines: list[str] = [
        "NLP Field Extraction Evaluation Summary",
        "=" * 96,
        f"{'Evaluation Source':<32} {'N':>3} {'Vendor%':>8} {'Date%':>8} {'Total%':>8} "
        f"{'InvNo%':>8} {'ItemsNorm%':>11} {'ItemF1%':>8} {'ItemsStrict%':>12}",
        "-" * 96,
    ]
    for rep in reports:
        lines.append(
            f"{rep.source:<32} {rep.count:>3} "
            f"{rep.vendor_accuracy:7.2f}% "
            f"{rep.date_accuracy:7.2f}% "
            f"{rep.total_accuracy:7.2f}% "
            f"{rep.invoice_number_accuracy:7.2f}% "
            f"{rep.line_items_normalized_accuracy:10.2f}% "
            f"{rep.mean_item_f1:7.2f}% "
            f"{rep.line_items_strict_accuracy:11.2f}%"
        )
    lines.append("=" * 96)

    for rep in reports:
        mismatches = [
            r
            for r in rep.rows
            if not (r.vendor_match and r.date_match and r.total_match and r.items_normalized_match)
        ]
        if mismatches:
            lines.append(f"Mismatches in {rep.source}:")
            for r in mismatches:
                issues: list[str] = []
                if not r.vendor_match:
                    issues.append(f"vendor={r.extracted_vendor!r} (expected {r.expected_vendor!r})")
                if not r.date_match:
                    issues.append(f"date={r.extracted_date!r} (expected {r.expected_date!r})")
                if not r.total_match:
                    issues.append(f"total={r.extracted_total!r} (expected {r.expected_total!r})")
                if not r.items_normalized_match:
                    issues.append(f"items_f1={r.item_f1 * 100:.1f}%")
                lines.append(f"  - {r.receipt_id}: {', '.join(issues)}")
        else:
            lines.append(f"Mismatches in {rep.source}: none")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to evaluate NLP extraction on ground-truth and OCR receipts."""
    parser = argparse.ArgumentParser(
        description="Evaluate regex + NLTK invoice field extraction against ground-truth labels."
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=LABELS_DIR,
        help="Directory containing ground-truth JSON labels.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=IMAGES_DIR,
        help="Directory containing receipt images for end-to-end OCR evaluation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of receipts to evaluate.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="deskewed",
        choices=("deskewed", "thresholded"),
        help="OpenCV preprocessing stage for OCR evaluation.",
    )
    parser.add_argument(
        "--gt-only",
        action="store_true",
        help="Evaluate only on ground-truth raw_text without running Tesseract OCR.",
    )
    args = parser.parse_args(argv)

    try:
        gt_report = evaluate_on_ground_truth_text(args.labels_dir, limit=args.limit)
        ocr_report = (
            None
            if args.gt_only
            else evaluate_on_ocr_images(
                images_dir=args.images_dir,
                labels_dir=args.labels_dir,
                limit=args.limit,
                preprocess_stage=args.stage,
            )
        )
    except (FileNotFoundError, ValueError, ExtractionError) as exc:
        logger.error("NLP extraction evaluation failed: %s", exc)
        return 1

    logger.info(
        "GT text accuracy (n=%d): vendor=%.2f%% date=%.2f%% total=%.2f%% items_norm=%.2f%% item_f1=%.2f%%",
        gt_report.count,
        gt_report.vendor_accuracy,
        gt_report.date_accuracy,
        gt_report.total_accuracy,
        gt_report.line_items_normalized_accuracy,
        gt_report.mean_item_f1,
    )
    if ocr_report is not None:
        logger.info(
            "Preprocessed OCR accuracy (n=%d): vendor=%.2f%% date=%.2f%% total=%.2f%% items_norm=%.2f%% item_f1=%.2f%%",
            ocr_report.count,
            ocr_report.vendor_accuracy,
            ocr_report.date_accuracy,
            ocr_report.total_accuracy,
            ocr_report.line_items_normalized_accuracy,
            ocr_report.mean_item_f1,
        )

    sys.stdout.write(format_evaluation_report(gt_report, ocr_report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
