"""Intent-based natural-language chatbot backed by SQLite, NLTK, and Phase 8-9 analytics.

Uses NLTK tokenization, POS tagging, and WordNet lemmatization to classify
user intents and extract entities (category, month, year, vendor, top_n), then
answers questions directly from SQLite via ``DatabaseManager``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from algo.duplicates import DuplicateDetector
from algo.ranking import top_n_vendors
from config import DB_PATH, DEFAULT_CATEGORIES, get_logger
from db.database import DatabaseManager
from nlp.clean import lemmatize_tokens, pos_tag_tokens, tokenize_text

logger = get_logger(__name__)

_MONTH_MAP: dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_MONTH_NUM_TO_NAME: dict[int, str] = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

_CATEGORY_SYNONYMS: dict[str, str] = {
    "food": "food", "meal": "food", "dining": "food", "coffee": "food",
    "lunch": "food", "dinner": "food", "breakfast": "food", "grocery": "food",
    "groceries": "food", "restaurant": "food", "cafe": "food", "bakery": "food",
    "travel": "travel", "flight": "travel", "hotel": "travel", "airfare": "travel",
    "taxi": "travel", "uber": "travel", "train": "travel", "rail": "travel",
    "fuel": "travel", "gas": "travel", "trip": "travel", "ride": "travel",
    "office": "office", "supply": "office", "supplies": "office", "software": "office",
    "stationery": "office", "equipment": "office", "subscription": "office",
    "paper": "office", "printer": "office", "hardware": "office",
    "utility": "utilities", "utilities": "utilities", "electric": "utilities",
    "electricity": "utilities", "water": "utilities", "internet": "utilities",
    "telecom": "utilities", "wifi": "utilities", "wireless": "utilities",
    "phone": "utilities", "bill": "utilities",
    "other": "other", "misc": "other", "miscellaneous": "other",
    "shipping": "other", "courier": "other",
}

_YEAR_MONTH_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])\b")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_TOP_N_RE = re.compile(r"\b(?:top|best|highest|biggest|largest)\s+(\d{1,3})\b")
_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True, slots=True)
class ChatbotEntities:
    """Entities extracted from a natural-language user query."""

    category: str | None = None
    month: int | None = None
    year: int | None = None
    vendor: str | None = None
    top_n: int | None = None


@dataclass(frozen=True, slots=True)
class ChatbotResponse:
    """Structured response produced by ExpenseChatbot."""

    intent: str
    answer: str
    entities: ChatbotEntities
    data: dict[str, Any] = field(default_factory=dict)


class ExpenseChatbot:
    """Intent-based natural-language expense assistant querying SQLite."""

    def __init__(self, db: DatabaseManager | None = None, db_path: Path | str = DB_PATH) -> None:
        """Initialize the chatbot with an existing DatabaseManager or path.

        Args:
            db: Optional pre-initialized DatabaseManager instance.
            db_path: SQLite path used if ``db`` is omitted.
        """
        self.db: DatabaseManager = db if db is not None else DatabaseManager(db_path=db_path)

    def preprocess_query(self, query: str) -> tuple[list[str], list[str]]:
        """Tokenize, POS-tag, and lemmatize a user query via NLTK.

        Args:
            query: Raw user query string.

        Returns:
            Tuple of ``(raw_lower_tokens, lemmatized_tokens)``.

        Raises:
            ValueError: If query is not a non-empty string.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        tokens = tokenize_text(query.strip(), lowercase=True, strip_punctuation=True)
        if not tokens:
            tokens = _WORD_RE.findall(query.lower())
        tagged = pos_tag_tokens(tokens)
        lemmas = lemmatize_tokens(tokens, pos_tags=tagged)
        return tokens, lemmas

    def extract_entities(
        self,
        query: str,
        tokens: list[str] | None = None,
        lemmas: list[str] | None = None,
    ) -> ChatbotEntities:
        """Extract category, month, year, vendor, and top_n entities from a query.

        Args:
            query: Raw user query string.
            tokens: Optional precomputed lowercased tokens.
            lemmas: Optional precomputed lemmatized tokens.

        Returns:
            Populated ``ChatbotEntities`` dataclass.
        """
        if tokens is None or lemmas is None:
            tokens, lemmas = self.preprocess_query(query)

        lowered = query.lower()
        year: int | None = None
        month: int | None = None

        ym_match = _YEAR_MONTH_RE.search(lowered)
        if ym_match:
            year = int(ym_match.group(1))
            month = int(ym_match.group(2))
        else:
            y_match = _YEAR_RE.search(lowered)
            if y_match:
                year = int(y_match.group(1))
            for tok in tokens:
                if tok in _MONTH_MAP:
                    month = _MONTH_MAP[tok]
                    break

        top_n: int | None = None
        top_match = _TOP_N_RE.search(lowered)
        if top_match:
            n_val = int(top_match.group(1))
            if n_val >= 1:
                top_n = n_val

        # Match vendor from DB (longest match first to prefer exact vendor names)
        vendor: str | None = None
        try:
            db_vendors = self.db.list_vendors()
            sorted_vendors = sorted(db_vendors, key=lambda v: len(v.name), reverse=True)
            for v in sorted_vendors:
                v_low = v.name.lower()
                if re.search(rf"\b{re.escape(v_low)}\b", lowered):
                    vendor = v.name
                    break
            if vendor is None:
                # Token match against distinctive vendor words (>= 4 chars)
                token_set = set(tokens)
                for v in sorted_vendors:
                    words = [w for w in re.findall(r"[a-z0-9]+", v.name.lower()) if len(w) >= 4]
                    if any(w in token_set for w in words):
                        vendor = v.name
                        break
        except Exception as exc:
            logger.debug("Vendor entity lookup skipped: %s", exc)

        # Match category from DB + synonym dictionary
        category: str | None = None
        known_categories = {name.lower() for name, _ in DEFAULT_CATEGORIES}
        try:
            known_categories.update(c.name.lower() for c in self.db.list_categories())
        except Exception:
            pass

        for word in lemmas + tokens:
            if word in known_categories:
                category = word
                break
            mapped = _CATEGORY_SYNONYMS.get(word)
            if mapped and mapped in known_categories:
                category = mapped
                break

        return ChatbotEntities(
            category=category,
            month=month,
            year=year,
            vendor=vendor,
            top_n=top_n,
        )

    def detect_intent(
        self,
        query: str,
        lemmas: list[str],
        entities: ChatbotEntities,
    ) -> str:
        """Classify user query into an actionable intent label."""
        lemma_set = set(lemmas)
        lowered = query.lower()

        if lemma_set & {"hi", "hello", "hey"} and len(lemmas) <= 4:
            return "greeting"
        if "help" in lemma_set or ("what" in lemma_set and "ask" in lemma_set):
            return "help"

        if lemma_set & {"suspicious", "anomaly", "anomalies", "anomalous", "outlier", "unusual", "flag", "flagged"}:
            return "suspicious_invoices"

        if lemma_set & {"duplicate", "duplicates", "repeated"}:
            return "duplicate_invoices"

        if ("top" in lemma_set or entities.top_n is not None) and (
            lemma_set & {
                "vendor", "vendors",
                "merchant", "merchants",
                "spender", "spenders",
                "supplier", "suppliers",
                "store", "stores",
            }
        ):
            return "top_vendors"

        if ("monthly" in lemma_set or ("by" in lemma_set and "month" in lemma_set) or "trend" in lemma_set) and not (
            entities.category or entities.vendor or entities.month
        ):
            return "monthly_summary"

        if ("by" in lemma_set and "category" in lemma_set) or ("category" in lemma_set and "breakdown" in lemma_set):
            return "category_breakdown"

        if (
            entities.category is not None
            or entities.month is not None
            or entities.year is not None
            or entities.vendor is not None
            or (lemma_set & {"spend", "spent", "total", "cost", "expense", "invoice", "receipt", "list", "show", "much"})
            or "how much" in lowered
        ):
            return "spend_query"

        return "fallback"

    def ask(self, query: str) -> ChatbotResponse:
        """Answer a natural-language expense question using SQLite data.

        Args:
            query: Plain-English user question.

        Returns:
            ``ChatbotResponse`` with detected intent, formatted answer, entities, and payload.
        """
        if not isinstance(query, str) or not query.strip():
            return ChatbotResponse(
                intent="fallback",
                answer="Please enter a question about your invoices or expenses.",
                entities=ChatbotEntities(),
            )

        tokens, lemmas = self.preprocess_query(query)
        entities = self.extract_entities(query, tokens=tokens, lemmas=lemmas)
        intent = self.detect_intent(query, lemmas=lemmas, entities=entities)
        logger.debug("Chatbot intent=%s entities=%s", intent, entities)

        if intent == "greeting":
            return ChatbotResponse(
                intent="greeting",
                answer=(
                    "Hello! Ask me about your expenses — for example: "
                    "'How much did I spend on travel in October?', 'Top 5 vendors', "
                    "'Show suspicious invoices', or 'Monthly spending summary'."
                ),
                entities=entities,
            )

        if intent == "help":
            return ChatbotResponse(
                intent="help",
                answer=(
                    "You can ask questions like:\n"
                    "- 'How much did I spend on travel in October?'\n"
                    "- 'Top 5 vendors'\n"
                    "- 'Show suspicious invoices'\n"
                    "- 'Show duplicate invoices'\n"
                    "- 'Monthly spending summary' or 'Spend by category'"
                ),
                entities=entities,
            )

        if intent == "suspicious_invoices":
            return self._handle_suspicious_invoices(entities)
        if intent == "duplicate_invoices":
            return self._handle_duplicate_invoices(entities)
        if intent == "top_vendors":
            return self._handle_top_vendors(entities)
        if intent == "monthly_summary":
            return self._handle_monthly_summary(entities)
        if intent == "category_breakdown":
            return self._handle_category_breakdown(entities)
        if intent == "spend_query":
            return self._handle_spend_query(query, lemmas, entities)

        return ChatbotResponse(
            intent="fallback",
            answer=(
                "I'm not sure how to answer that yet. Try asking about spending by category/month/vendor "
                "(e.g., 'How much did I spend on travel in October?'), 'Top 5 vendors', "
                "'Show suspicious invoices', or 'Spend by category'."
            ),
            entities=entities,
        )

    def _filter_invoices(self, entities: ChatbotEntities) -> list[dict[str, Any]]:
        """Query SQLite invoices matching extracted entities."""
        rows = self.db.get_invoices_with_details(
            vendor_name=entities.vendor,
            category_name=entities.category,
        )
        filtered: list[dict[str, Any]] = []
        for row in rows:
            date_str = str(row.get("invoice_date", ""))
            if len(date_str) >= 7:
                try:
                    row_year = int(date_str[:4])
                    row_month = int(date_str[5:7])
                except ValueError:
                    continue
                if entities.year is not None and row_year != entities.year:
                    continue
                if entities.month is not None and row_month != entities.month:
                    continue
            filtered.append(row)
        return filtered

    def _handle_spend_query(
        self,
        query: str,
        lemmas: list[str],
        entities: ChatbotEntities,
    ) -> ChatbotResponse:
        """Compute total/count/list for matching invoices."""
        rows = self._filter_invoices(entities)
        total_spent = round(sum(float(r["total"]) for r in rows), 2)
        count = len(rows)

        scope_parts: list[str] = []
        if entities.category:
            scope_parts.append(f"on {entities.category}")
        if entities.vendor:
            scope_parts.append(f"at {entities.vendor}")
        if entities.month:
            month_name = _MONTH_NUM_TO_NAME.get(entities.month, str(entities.month))
            scope_parts.append(f"in {month_name}" + (f" {entities.year}" if entities.year else ""))
        elif entities.year:
            scope_parts.append(f"in {entities.year}")

        scope_desc = " ".join(scope_parts) if scope_parts else "across all invoices"
        if count == 0:
            answer = f"No invoices found matching {scope_desc} ($0.00)."
        else:
            avg_spent = total_spent / count
            if "list" in lemmas or "show" in lemmas or "invoice" in lemmas:
                preview = "; ".join(
                    f"#{r['invoice_id']} {r['vendor_name']} ({r['invoice_date']}): ${float(r['total']):.2f}"
                    for r in rows[:5]
                )
                suffix = f" ... (+{count - 5} more)" if count > 5 else ""
                answer = (
                    f"Found {count} invoice(s) for {scope_desc} totaling ${total_spent:,.2f} "
                    f"(avg ${avg_spent:,.2f}): {preview}{suffix}"
                )
            else:
                answer = (
                    f"You spent ${total_spent:,.2f} {scope_desc} across {count} invoice(s) "
                    f"(average ${avg_spent:,.2f})."
                )

        return ChatbotResponse(
            intent="spend_query",
            answer=answer,
            entities=entities,
            data={"total_spent": total_spent, "invoice_count": count, "invoices": rows},
        )

    def _handle_top_vendors(self, entities: ChatbotEntities) -> ChatbotResponse:
        """Rank top-N vendors using the Phase 9 min-heap ranker on SQLite records."""
        n = entities.top_n if entities.top_n is not None else 5
        rows = self._filter_invoices(entities)
        if not rows:
            return ChatbotResponse(
                intent="top_vendors",
                answer="No invoices found in the database to rank vendors.",
                entities=entities,
                data={"vendors": []},
            )
        ranked = top_n_vendors(rows, n=n)
        lines = [
            f"{idx}. {v.vendor_name}: ${v.total_spent:,.2f} ({v.invoice_count} invoice(s))"
            for idx, v in enumerate(ranked, start=1)
        ]
        answer = f"Top {len(ranked)} vendor(s) by spend:\n" + "\n".join(lines)
        return ChatbotResponse(
            intent="top_vendors",
            answer=answer,
            entities=entities,
            data={"vendors": [{"vendor_name": v.vendor_name, "total_spent": v.total_spent, "invoice_count": v.invoice_count} for v in ranked]},
        )

    def _handle_suspicious_invoices(self, entities: ChatbotEntities) -> ChatbotResponse:
        """Return flagged anomalous invoices from SQLite."""
        rows = self.db.get_invoices_with_details(only_anomalies=True)
        if not rows:
            return ChatbotResponse(
                intent="suspicious_invoices",
                answer="No suspicious or anomalous invoices are currently flagged in the database.",
                entities=entities,
                data={"anomalies": []},
            )
        lines = [
            f"- Invoice #{r['invoice_id']} | {r['vendor_name']} | {r['category_name']} | "
            f"{r['invoice_date']} | ${float(r['total']):,.2f} — {r.get('anomaly_reason') or 'Flagged'}"
            for r in rows
        ]
        answer = f"Found {len(rows)} suspicious invoice(s):\n" + "\n".join(lines)
        return ChatbotResponse(
            intent="suspicious_invoices",
            answer=answer,
            entities=entities,
            data={"anomalies": rows},
        )

    def _handle_duplicate_invoices(self, entities: ChatbotEntities) -> ChatbotResponse:
        """Detect duplicate (vendor, date, total) groups in SQLite using DuplicateDetector."""
        rows = self.db.get_invoices_with_details()
        dups = DuplicateDetector.find_duplicates_in_records(rows) if rows else []
        if not dups:
            return ChatbotResponse(
                intent="duplicate_invoices",
                answer="No duplicate invoices (matching vendor, date, and total) were found.",
                entities=entities,
                data={"duplicates": []},
            )
        lines = [
            f"- {m.key.vendor_norm.title()} | {m.key.invoice_date} | ${m.key.total_cents / 100:.2f} ({m.count} copies)"
            for m in dups
        ]
        return ChatbotResponse(
            intent="duplicate_invoices",
            answer=f"Found {len(dups)} duplicate group(s):\n" + "\n".join(lines),
            entities=entities,
            data={"duplicates": [{"vendor": m.key.vendor_norm, "date": m.key.invoice_date, "total": m.key.total_cents / 100.0, "count": m.count} for m in dups]},
        )

    def _handle_monthly_summary(self, entities: ChatbotEntities) -> ChatbotResponse:
        """Return monthly spending summary from SQLite."""
        monthly = self.db.get_monthly_spending(year=entities.year, category_name=entities.category)
        if not monthly:
            return ChatbotResponse(
                intent="monthly_summary",
                answer="No monthly spending records found.",
                entities=entities,
                data={"monthly": []},
            )
        lines = [
            f"- {m['month']}: ${float(m['total_spent']):,.2f} across {m['invoice_count']} invoice(s) (avg ${float(m['avg_spent']):,.2f})"
            for m in monthly
        ]
        return ChatbotResponse(
            intent="monthly_summary",
            answer="Monthly spending summary:\n" + "\n".join(lines),
            entities=entities,
            data={"monthly": monthly},
        )

    def _handle_category_breakdown(self, entities: ChatbotEntities) -> ChatbotResponse:
        """Return spending aggregated by category from SQLite."""
        rows = self._filter_invoices(entities)
        if not rows:
            return ChatbotResponse(
                intent="category_breakdown",
                answer="No invoices available for category breakdown.",
                entities=entities,
                data={"categories": []},
            )
        totals: dict[str, list[float]] = {}
        for r in rows:
            totals.setdefault(str(r["category_name"]), []).append(float(r["total"]))
        summary = sorted(
            [
                {"category": cat, "count": len(vals), "total_spent": round(sum(vals), 2)}
                for cat, vals in totals.items()
            ],
            key=lambda item: -item["total_spent"],
        )
        lines = [
            f"- {c['category']}: ${c['total_spent']:,.2f} ({c['count']} invoice(s))"
            for c in summary
        ]
        return ChatbotResponse(
            intent="category_breakdown",
            answer="Spending by category:\n" + "\n".join(lines),
            entities=entities,
            data={"categories": summary},
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for asking one-off questions or interactive REPL."""
    parser = argparse.ArgumentParser(prog="chatbot.bot", description="Expense Intelligence Chatbot.")
    parser.add_argument("--db", type=str, default=str(DB_PATH), help="Path to SQLite database.")
    parser.add_argument("--query", "-q", type=str, default=None, help="Single question to answer.")
    args = parser.parse_args(argv)

    db_path = args.db.strip()
    if not db_path:
        logger.error("--db path must not be empty.")
        return 1

    bot = ExpenseChatbot(db=DatabaseManager(db_path=db_path))
    if args.query is not None:
        resp = bot.ask(args.query)
        sys.stdout.write(f"[{resp.intent}] {resp.answer}\n")
        return 0

    sys.stdout.write("Expense Chatbot ready (type 'exit' to quit).\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break
        resp = bot.ask(user_input)
        sys.stdout.write(f"Bot [{resp.intent}]: {resp.answer}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
