"""Text normalization, OCR noise cleanup, and NLTK linguistic helpers.

Provides deterministic normalization for noisy receipt OCR lines alongside
NLTK-backed tokenization, POS tagging, stopword filtering, and WordNet
lemmatization helpers.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import re
import string
import sys
from pathlib import Path
from typing import Any

import nltk
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import NLP_STOPWORD_LANGUAGE, NLTK_DATA_DIR, get_logger

logger = get_logger(__name__)

if NLTK_DATA_DIR.is_dir():
    _nltk_data_path = str(NLTK_DATA_DIR)
    if _nltk_data_path not in nltk.data.path:
        nltk.data.path.insert(0, _nltk_data_path)

_RULE_LINE_RE = re.compile(r"^[\s\-_=*~•·.|:;/\\]{3,}$")
_LEADING_NOISE_RE = re.compile(
    r"^(?:[|\\/_:;~•·.`{}]+(?:\s+|$)|[|\\/_~•·`{}]{2,}|[-,;]\s+(?=[A-Za-z]))"
)
_LEADING_SINGLE_DOT_RE = re.compile(r"^\.\s+")
_TRAILING_NOISE_RE = re.compile(
    r"(?:\s+[|\\/_~•·`:;,.\}\]\)]+$|(?:^|\s+)[|\\/_~•·`\{\}]+$)"
)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_CURRENCY_SPACE_RE = re.compile(r"([$€£₹¥])\s+(\d)")
_DECIMAL_SPACE_RE = re.compile(r"(\d)\s*\.\s*(\d{2})\b")
_COMMA_DECIMAL_SPACE_RE = re.compile(r"(\d),\s+(\d{2})\b")
_CURRENCY_OCR_DIGIT_RE = re.compile(
    r"([$€£₹¥])\s*([0-9OoIl]+(?:[.,][0-9OoIl]{1,2})?)(?![A-Za-z])"
)
_FALLBACK_TOKEN_RE = re.compile(
    r"\d+(?:[.,]\d+)*|[A-Za-z0-9]+(?:['&-][A-Za-z0-9]+)*|[^\w\s]"
)
_PUNCTUATION_SET: frozenset[str] = frozenset(string.punctuation)
_WARNED_FALLBACKS: set[str] = set()

_BASIC_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


class NLPResourceError(Exception):
    """Raised when required NLTK corpora or taggers cannot be accessed."""


def _validate_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a ``str``."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str, got {type(value).__name__}.")
    return value


def _log_fallback_warning(resource: str, fallback_desc: str, exc: Exception) -> None:
    """Log a concise single-line fallback warning once per missing NLTK resource."""
    if resource in _WARNED_FALLBACKS:
        return
    _WARNED_FALLBACKS.add(resource)
    first_line = next(
        (ln.strip() for ln in str(exc).splitlines() if ln.strip() and set(ln.strip()) != {"*"}),
        type(exc).__name__,
    )
    logger.warning("NLTK %s unavailable (%s); using %s.", resource, first_line, fallback_desc)


def _normalize_unicode_chars(text: str) -> str:
    """Normalize common Unicode punctuation and non-breaking spaces to ASCII."""
    replacements = {
        "\xa0": " ",
        "\u200b": "",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
    out = text
    for src, dst in replacements.items():
        if src in out:
            out = out.replace(src, dst)
    return out


def normalize_whitespace(text: str, *, preserve_newlines: bool = False) -> str:
    """Collapse redundant whitespace in ``text``.

    Args:
        text: Input string to normalize.
        preserve_newlines: If True, normalize horizontal whitespace per line while
            preserving line breaks; otherwise collapse all whitespace to single spaces.

    Returns:
        Normalized string with leading/trailing whitespace stripped.

    Raises:
        ValueError: If ``text`` is not a string or ``preserve_newlines`` is not bool.
    """
    _validate_str(text, "text")
    if not isinstance(preserve_newlines, bool):
        raise ValueError(
            f"preserve_newlines must be a bool, got {type(preserve_newlines).__name__}."
        )
    normalized = _normalize_unicode_chars(text).replace("\r\n", "\n").replace("\r", "\n")
    if not preserve_newlines:
        return " ".join(normalized.split())
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line)


def split_lines(text: str, *, drop_empty: bool = True) -> list[str]:
    """Split normalized text into individual lines.

    Args:
        text: Input text block.
        drop_empty: When True, omit blank/whitespace-only lines.

    Returns:
        List of stripped lines.

    Raises:
        ValueError: If ``text`` is not a string or ``drop_empty`` is not bool.
    """
    _validate_str(text, "text")
    if not isinstance(drop_empty, bool):
        raise ValueError(f"drop_empty must be a bool, got {type(drop_empty).__name__}.")
    normalized = _normalize_unicode_chars(text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    if drop_empty:
        return [line for line in lines if line]
    return lines


def strip_noise_characters(line: str) -> str:
    """Remove border artifacts and decorative divider noise from a single OCR line.

    Args:
        line: Single line of receipt text.

    Returns:
        Cleaned line with OCR margin artifacts removed, or ``""`` if the line is
        purely decorative divider/punctuation noise.

    Raises:
        ValueError: If ``line`` is not a string.
    """
    _validate_str(line, "line")
    cleaned = _MULTI_SPACE_RE.sub(" ", _normalize_unicode_chars(line)).strip()
    if not cleaned:
        return ""
    if _RULE_LINE_RE.match(cleaned):
        return ""

    # Repeatedly peel off isolated crop-border characters such as '| ', '_ ', ': ', '. '.
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _LEADING_NOISE_RE.sub("", cleaned).strip()
        cleaned = _LEADING_SINGLE_DOT_RE.sub("", cleaned).strip()
        cleaned = _TRAILING_NOISE_RE.sub("", cleaned).strip()

    if not cleaned or _RULE_LINE_RE.match(cleaned):
        return ""
    if not any(ch.isalnum() for ch in cleaned):
        return ""
    return cleaned


def _fix_ocr_numeric_lookalikes(match: re.Match[str]) -> str:
    """Fix O/I/l OCR digit confusions only within currency-prefixed numeric tokens."""
    symbol = match.group(1)
    raw_num = match.group(2)
    # Require at least one genuine digit or decimal separator so pure text is untouched.
    if not any(ch.isdigit() for ch in raw_num):
        return match.group(0)
    fixed = (
        raw_num.replace("O", "0")
        .replace("o", "0")
        .replace("I", "1")
        .replace("l", "1")
    )
    return f"{symbol}{fixed}"


def clean_currency_token(text: str) -> str:
    """Normalize currency spacing and common OCR numeric spacing artifacts.

    Examples:
        - ``"$ 15.39"`` -> ``"$15.39"``
        - ``"$  14.25"`` -> ``"$14.25"``
        - ``"10 . 50"`` -> ``"10.50"``

    Args:
        text: Input text containing monetary tokens.

    Returns:
        Text with currency symbols attached cleanly to amounts.

    Raises:
        ValueError: If ``text`` is not a string.
    """
    _validate_str(text, "text")
    cleaned = _normalize_unicode_chars(text)
    cleaned = _CURRENCY_OCR_DIGIT_RE.sub(_fix_ocr_numeric_lookalikes, cleaned)
    cleaned = _CURRENCY_SPACE_RE.sub(r"\1\2", cleaned)
    cleaned = _DECIMAL_SPACE_RE.sub(r"\1.\2", cleaned)
    cleaned = _COMMA_DECIMAL_SPACE_RE.sub(r"\1,\2", cleaned)
    return cleaned


def clean_ocr_line(line: str) -> str:
    """Apply full line-level OCR cleanup (noise stripping, currency, whitespace).

    Args:
        line: Single line of raw or OCR receipt text.

    Returns:
        Cleaned line, or ``""`` if the line carries no meaningful content.

    Raises:
        ValueError: If ``line`` is not a string.
    """
    _validate_str(line, "line")
    stripped = strip_noise_characters(line)
    if not stripped:
        return ""
    currency_fixed = clean_currency_token(stripped)
    return _MULTI_SPACE_RE.sub(" ", currency_fixed).strip()


def clean_ocr_text(text: str) -> str:
    """Clean a multi-line OCR receipt transcript while preserving line structure.

    Args:
        text: Raw multi-line receipt text.

    Returns:
        Cleaned multi-line string with divider rules and blank lines removed.

    Raises:
        ValueError: If ``text`` is not a string.
    """
    _validate_str(text, "text")
    cleaned_lines: list[str] = []
    for raw_line in split_lines(text, drop_empty=True):
        cleaned_line = clean_ocr_line(raw_line)
        if cleaned_line:
            cleaned_lines.append(cleaned_line)
    return "\n".join(cleaned_lines)


def _wordnet_pos(treebank_tag: str) -> str:
    """Map a Penn Treebank POS tag to a WordNet POS tag ('a', 'v', 'n', 'r')."""
    if treebank_tag.startswith("J"):
        return "a"
    if treebank_tag.startswith("V"):
        return "v"
    if treebank_tag.startswith("R"):
        return "r"
    return "n"


def tokenize_text(
    text: str,
    *,
    lowercase: bool = False,
    strip_punctuation: bool = False,
    fallback: bool = True,
) -> list[str]:
    """Tokenize text using NLTK's ``word_tokenize`` (Punkt tokenizer).

    Args:
        text: Input text to tokenize.
        lowercase: Convert emitted tokens to lowercase when True.
        strip_punctuation: Omit tokens consisting solely of punctuation when True.
        fallback: If True, fall back to regex tokenization with a warning when
            NLTK Punkt corpora are unavailable or unreadable; if False, raise
            ``NLPResourceError``.

    Returns:
        List of word/symbol tokens.

    Raises:
        ValueError: If arguments have invalid types.
        NLPResourceError: If NLTK resources fail and ``fallback`` is False.
    """
    _validate_str(text, "text")
    if not isinstance(lowercase, bool) or not isinstance(strip_punctuation, bool) or not isinstance(fallback, bool):
        raise ValueError("lowercase, strip_punctuation, and fallback must be booleans.")

    cleaned = normalize_whitespace(text, preserve_newlines=True)
    if not cleaned:
        return []

    try:
        tokens = nltk.word_tokenize(cleaned)
    except (LookupError, PermissionError, OSError) as exc:
        if not fallback:
            raise NLPResourceError(f"NLTK word_tokenize resource unavailable: {exc}") from exc
        _log_fallback_warning("word_tokenize", "regex fallback", exc)
        tokens = _FALLBACK_TOKEN_RE.findall(cleaned)

    if lowercase:
        tokens = [tok.lower() for tok in tokens]
    if strip_punctuation:
        tokens = [tok for tok in tokens if not all(ch in _PUNCTUATION_SET for ch in tok)]
    return tokens


def pos_tag_tokens(
    tokens: Sequence[str],
    *,
    fallback: bool = True,
) -> list[tuple[str, str]]:
    """Assign Penn Treebank POS tags to tokens using NLTK's perceptron tagger.

    Args:
        tokens: Sequence of string tokens.
        fallback: If True, assign heuristic POS tags when NLTK tagger resources are
            inaccessible; if False, raise ``NLPResourceError``.

    Returns:
        List of ``(token, pos_tag)`` tuples.

    Raises:
        ValueError: If ``tokens`` is not a valid sequence of strings.
        NLPResourceError: If NLTK tagger fails and ``fallback`` is False.
    """
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise ValueError(f"tokens must be a sequence of strings, got {type(tokens).__name__}.")
    if not isinstance(fallback, bool):
        raise ValueError(f"fallback must be a bool, got {type(fallback).__name__}.")
    token_list = [_validate_str(tok, "token") for tok in tokens]
    if not token_list:
        return []

    try:
        return list(nltk.pos_tag(token_list))
    except (LookupError, PermissionError, OSError) as exc:
        if not fallback:
            raise NLPResourceError(f"NLTK pos_tag resource unavailable: {exc}") from exc
        _log_fallback_warning("pos_tag", "heuristic fallback", exc)
        tagged: list[tuple[str, str]] = []
        for tok in token_list:
            if re.fullmatch(r"\d+(?:[.,]\d+)?", tok):
                tagged.append((tok, "CD"))
            elif tok in _PUNCTUATION_SET or tok in {"$", "€", "£", "₹", "¥"}:
                tagged.append((tok, tok))
            elif tok.isupper() or tok.istitle():
                tagged.append((tok, "NNP"))
            else:
                tagged.append((tok, "NN"))
        return tagged


def remove_stopwords(
    tokens: Sequence[str],
    *,
    language: str = NLP_STOPWORD_LANGUAGE,
    keep_words: Collection[str] = (),
    fallback: bool = True,
) -> list[str]:
    """Filter English stopwords from a sequence of tokens using NLTK stopwords.

    Args:
        tokens: Input token sequence.
        language: NLTK stopword corpus language name.
        keep_words: Optional case-insensitive words to retain even if stopworded.
        fallback: If True, use a minimal built-in English stopword set when the
            NLTK corpus cannot be read; if False, raise ``NLPResourceError``.

    Returns:
        Filtered list of tokens preserving original order and casing.

    Raises:
        ValueError: If inputs have invalid types.
        NLPResourceError: If NLTK stopwords corpus fails and ``fallback`` is False.
    """
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise ValueError(f"tokens must be a sequence of strings, got {type(tokens).__name__}.")
    _validate_str(language, "language")
    if not isinstance(fallback, bool):
        raise ValueError(f"fallback must be a bool, got {type(fallback).__name__}.")

    token_list = [_validate_str(tok, "token") for tok in tokens]
    if not token_list:
        return []

    keep_lower = {str(word).strip().lower() for word in keep_words}
    try:
        stop_set = {w.lower() for w in nltk_stopwords.words(language.strip().lower())}
    except (LookupError, PermissionError, OSError) as exc:
        if not fallback:
            raise NLPResourceError(f"NLTK stopwords corpus unavailable: {exc}") from exc
        _log_fallback_warning("stopwords", "basic stopword fallback", exc)
        stop_set = set(_BASIC_ENGLISH_STOPWORDS)

    stop_set -= keep_lower
    return [tok for tok in token_list if tok.lower() not in stop_set]


def lemmatize_tokens(
    tokens: Sequence[str],
    *,
    pos_tags: Sequence[tuple[str, str]] | None = None,
    fallback: bool = True,
) -> list[str]:
    """Lemmatize tokens using NLTK's ``WordNetLemmatizer``.

    Args:
        tokens: Sequence of string tokens.
        pos_tags: Optional precomputed ``(token, pos_tag)`` pairs matching ``tokens``.
        fallback: If True, return lowercased/stripped tokens when WordNet cannot be
            loaded; if False, raise ``NLPResourceError``.

    Returns:
        List of lemmatized token strings.

    Raises:
        ValueError: If ``tokens`` or ``pos_tags`` are invalid.
        NLPResourceError: If WordNet fails and ``fallback`` is False.
    """
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise ValueError(f"tokens must be a sequence of strings, got {type(tokens).__name__}.")
    if not isinstance(fallback, bool):
        raise ValueError(f"fallback must be a bool, got {type(fallback).__name__}.")

    token_list = [_validate_str(tok, "token") for tok in tokens]
    if not token_list:
        return []

    if pos_tags is not None:
        if len(pos_tags) != len(token_list):
            raise ValueError(
                f"pos_tags length ({len(pos_tags)}) must match tokens length ({len(token_list)})."
            )
        tags = list(pos_tags)
    else:
        tags = pos_tag_tokens(token_list, fallback=fallback)

    lemmatizer = WordNetLemmatizer()
    results: list[str] = []
    for tok, (_, tag) in zip(token_list, tags):
        wn_pos = _wordnet_pos(tag)
        try:
            lemma = lemmatizer.lemmatize(tok.lower(), pos=wn_pos)
            results.append(lemma)
        except (LookupError, PermissionError, OSError) as exc:
            if not fallback:
                raise NLPResourceError(f"NLTK WordNet corpus unavailable: {exc}") from exc
            _log_fallback_warning("WordNet", "lowercased tokens", exc)
            return [t.lower() for t in token_list]
    return results


def normalize_for_comparison(text: str) -> str:
    """Normalize text for case/spacing-insensitive comparison (e.g., joined OCR words).

    Args:
        text: Input text string.

    Returns:
        Lowercase alphanumeric string with whitespace and punctuation collapsed.

    Raises:
        ValueError: If ``text`` is not a string.
    """
    _validate_str(text, "text")
    return re.sub(r"[^a-z0-9]", "", text.lower())
