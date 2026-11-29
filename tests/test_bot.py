"""Unit and integration tests for chatbot.bot."""

from __future__ import annotations

from pathlib import Path

import pytest

from chatbot.bot import ChatbotEntities, ExpenseChatbot, main
from db.database import DatabaseManager, Invoice


@pytest.fixture()
def bot_db(tmp_path: Path) -> DatabaseManager:
    """Create a populated SQLite database for chatbot tests."""
    db = DatabaseManager(db_path=tmp_path / "bot_test.db")
    db.initialize(seed_categories=True)

    v_delta = db.get_or_create_vendor("Delta Air Lines")
    v_uber = db.get_or_create_vendor("Uber")
    v_starbucks = db.get_or_create_vendor("Starbucks Coffee")
    v_staples = db.get_or_create_vendor("Staples")
    v_comcast = db.get_or_create_vendor("Comcast Internet")

    c_travel = db.get_category_by_name("travel")
    c_food = db.get_category_by_name("food")
    c_office = db.get_category_by_name("office")
    c_util = db.get_category_by_name("utilities")
    assert v_delta.id and v_uber.id and v_starbucks.id and v_staples.id and v_comcast.id
    assert c_travel and c_travel.id and c_food and c_food.id and c_office and c_office.id and c_util and c_util.id

    db.create_invoice(Invoice(
        vendor_id=v_delta.id, category_id=c_travel.id,
        invoice_date="2026-10-12", total=350.00,
        is_anomaly=True, anomaly_reason="IQR outlier: $350.00",
    ))
    db.create_invoice(Invoice(
        vendor_id=v_uber.id, category_id=c_travel.id,
        invoice_date="2026-10-18", total=50.00,
    ))
    db.create_invoice(Invoice(
        vendor_id=v_starbucks.id, category_id=c_food.id,
        invoice_date="2026-10-05", total=15.00,
    ))
    db.create_invoice(Invoice(
        vendor_id=v_staples.id, category_id=c_office.id,
        invoice_date="2026-11-03", total=90.00,
    ))
    db.create_invoice(Invoice(
        vendor_id=v_comcast.id, category_id=c_util.id,
        invoice_date="2026-11-10", total=110.00,
    ))
    return db


def test_chatbot_spend_query_category_and_month(bot_db: DatabaseManager) -> None:
    """Verify 'How much did I spend on travel in October?' answers accurately from SQLite."""
    bot = ExpenseChatbot(db=bot_db)
    resp = bot.ask("How much did I spend on travel in October?")
    assert resp.intent == "spend_query"
    assert resp.entities.category == "travel"
    assert resp.entities.month == 10
    assert "$400.00" in resp.answer
    assert resp.data["total_spent"] == pytest.approx(400.00)
    assert resp.data["invoice_count"] == 2


def test_chatbot_top_vendors_and_suspicious_invoices(bot_db: DatabaseManager) -> None:
    """Verify top-N vendors and suspicious invoices queries."""
    bot = ExpenseChatbot(db=bot_db)

    top_resp = bot.ask("Top 3 vendors")
    assert top_resp.intent == "top_vendors"
    assert top_resp.entities.top_n == 3
    assert "Delta Air Lines" in top_resp.answer
    assert len(top_resp.data["vendors"]) == 3

    anom_resp = bot.ask("Show suspicious invoices")
    assert anom_resp.intent == "suspicious_invoices"
    assert "Delta Air Lines" in anom_resp.answer
    assert "$350.00" in anom_resp.answer
    assert len(anom_resp.data["anomalies"]) == 1


def test_chatbot_vendor_entity_monthly_category_and_fallback(bot_db: DatabaseManager) -> None:
    """Verify vendor extraction, monthly summary, category breakdown, and fallback."""
    bot = ExpenseChatbot(db=bot_db)

    vendor_resp = bot.ask("How much did I spend at Starbucks?")
    assert vendor_resp.intent == "spend_query"
    assert vendor_resp.entities.vendor == "Starbucks Coffee"
    assert "$15.00" in vendor_resp.answer

    monthly_resp = bot.ask("Show monthly spending summary")
    assert monthly_resp.intent == "monthly_summary"
    assert "2026-10" in monthly_resp.answer
    assert "2026-11" in monthly_resp.answer

    cat_resp = bot.ask("Show spending by category")
    assert cat_resp.intent == "category_breakdown"
    assert "travel" in cat_resp.answer

    dup_resp = bot.ask("Check duplicate invoices")
    assert dup_resp.intent == "duplicate_invoices"
    assert "No duplicate invoices" in dup_resp.answer

    greet_resp = bot.ask("hello")
    assert greet_resp.intent == "greeting"

    fallback_resp = bot.ask("What is the weather on Mars?")
    assert fallback_resp.intent == "fallback"
    assert "not sure" in fallback_resp.answer.lower()

    empty_resp = bot.ask("   ")
    assert empty_resp.intent == "fallback"


def test_chatbot_cli_and_real_db(bot_db: DatabaseManager, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify chatbot CLI entrypoint."""
    rc = main(["--db", str(bot_db.db_path), "--query", "Top 5 vendors"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[top_vendors]" in out
    assert "Delta Air Lines" in out

    assert main(["--db", ""]) == 1

    # Smoke test on project DB if available
    proj_db = Path(__file__).resolve().parent.parent / "data" / "invoices.db"
    if proj_db.is_file():
        real_bot = ExpenseChatbot(db_path=proj_db)
        res = real_bot.ask("How much did I spend on travel in October?")
        assert res.intent == "spend_query"
        assert res.data["invoice_count"] >= 1
