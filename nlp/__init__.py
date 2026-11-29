"""NLP text cleaning and structured invoice field extraction package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
    from nlp.extract import (
        ExtractedInvoice,
        ExtractedLineItem,
        ExtractionError,
        ExtractionEvalReport,
        ExtractionEvalRow,
        evaluate_on_ground_truth_text,
        evaluate_on_ocr_images,
        extract_currency,
        extract_invoice_date,
        extract_invoice_fields,
        extract_invoice_number,
        extract_line_items,
        extract_noun_chunks,
        extract_totals,
        extract_vendor,
        format_evaluation_report,
    )

_CLEAN_EXPORTS: frozenset[str] = frozenset(
    {
        "NLPResourceError",
        "clean_currency_token",
        "clean_ocr_line",
        "clean_ocr_text",
        "lemmatize_tokens",
        "normalize_for_comparison",
        "normalize_whitespace",
        "pos_tag_tokens",
        "remove_stopwords",
        "split_lines",
        "strip_noise_characters",
        "tokenize_text",
    }
)

_EXTRACT_EXPORTS: frozenset[str] = frozenset(
    {
        "ExtractedInvoice",
        "ExtractedLineItem",
        "ExtractionError",
        "ExtractionEvalReport",
        "ExtractionEvalRow",
        "evaluate_on_ground_truth_text",
        "evaluate_on_ocr_images",
        "extract_currency",
        "extract_invoice_date",
        "extract_invoice_fields",
        "extract_invoice_number",
        "extract_line_items",
        "extract_noun_chunks",
        "extract_totals",
        "extract_vendor",
        "format_evaluation_report",
    }
)

__all__ = sorted(_CLEAN_EXPORTS | _EXTRACT_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily expose nlp submodules to avoid eager module import warnings."""
    if name in _CLEAN_EXPORTS:
        from nlp import clean

        return getattr(clean, name)
    if name in _EXTRACT_EXPORTS:
        from nlp import extract

        return getattr(extract, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
