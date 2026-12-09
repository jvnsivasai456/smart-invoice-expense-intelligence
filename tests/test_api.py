"""Integration tests for FastAPI backend and installable PWA routes (api.py)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import api


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide a FastAPI TestClient with an isolated temporary workspaces directory."""
    ws_dir = tmp_path / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api, "WORKSPACES_DIR", ws_dir)
    application = api.create_app()
    return TestClient(application)


def test_pwa_routes_and_health(client: TestClient) -> None:
    """Verify PWA entry, manifest, service worker, icons, and health endpoint."""
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Invoice" in r_index.text

    r_manifest = client.get("/manifest.json")
    assert r_manifest.status_code == 200
    manifest = r_manifest.json()
    assert manifest["display"] == "standalone"
    assert len(manifest["icons"]) >= 2

    r_sw = client.get("/sw.js")
    assert r_sw.status_code == 200

    r_logo = client.get("/assets/icon-192.png")
    assert r_logo.status_code == 200

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"


def test_workspace_isolation_crud_export_audit_and_chat(client: TestClient) -> None:
    """Verify multi-user workspace isolation, save, delete, analytics, CSV, and chat."""
    ws_a = {"X-Workspace-Id": "user_alpha"}
    ws_b = {"X-Workspace-Id": "user_beta"}

    # Empty private workspace for user_alpha
    dash_a0 = client.get("/api/dashboard", headers=ws_a).json()
    assert dash_a0["kpis"]["invoice_count"] == 0

    # Save invoice to user_alpha
    save_payload = {
        "vendor_name": "Starbucks Coffee",
        "category_name": "food",
        "invoice_date": "2026-10-05",
        "invoice_number": "SB-101",
        "subtotal": 10.0,
        "tax": 1.0,
        "total": 11.0,
        "currency": "USD",
        "items": [{"description": "Latte", "quantity": 2.0, "unit_price": 5.0, "line_total": 10.0}],
    }
    r_save = client.post("/api/receipts", json=save_payload, headers=ws_a)
    assert r_save.status_code == 200
    saved = r_save.json()
    assert saved["is_duplicate"] is False
    inv_id = saved["invoice_id"]

    # user_beta remains completely isolated (0 invoices)
    dash_b = client.get("/api/dashboard", headers=ws_b).json()
    assert dash_b["kpis"]["invoice_count"] == 0

    # Duplicate check on user_alpha
    r_dup = client.post("/api/receipts", json=save_payload, headers=ws_a)
    assert r_dup.status_code == 200
    assert r_dup.json()["is_duplicate"] is True

    # Dashboard INR conversion (11.0 * 2 * 84 = 1848.0)
    dash_a = client.get("/api/dashboard?currency=INR&usd_to_inr=84", headers=ws_a).json()
    assert dash_a["kpis"]["invoice_count"] == 2
    assert dash_a["kpis"]["total_spend"] == pytest.approx(1848.0)
    assert len(dash_a["duplicates"]) == 1

    # Vendor autocomplete Trie
    ac = client.get("/api/vendors/autocomplete?prefix=Star", headers=ws_a).json()
    assert "Starbucks Coffee" in ac["suggestions"]

    # CSV export
    csv_resp = client.get("/api/export/csv?currency=INR", headers=ws_a)
    assert csv_resp.status_code == 200
    assert "Starbucks Coffee" in csv_resp.text

    # Chatbot query in INR
    chat = client.post(
        "/api/chat",
        json={"query": "Top 5 vendors", "currency": "INR", "usd_to_inr": 84.0},
        headers=ws_a,
    )
    assert chat.status_code == 200
    assert "₹1,848.00" in chat.json()["answer"]

    # Edit invoice vendor, total, and notes
    r_edit = client.put(
        f"/api/invoices/{inv_id}",
        json={"vendor_name": "Blue Bottle", "total": 15.0, "notes": "Team coffee"},
        headers=ws_a,
    )
    assert r_edit.status_code == 200
    assert r_edit.json()["updated"] is True
    dash_edited = client.get("/api/dashboard?currency=USD", headers=ws_a).json()
    edited_row = next(r for r in dash_edited["invoices"] if r["invoice_id"] == inv_id)
    assert edited_row["vendor_name"] == "Blue Bottle"
    assert edited_row["notes"] == "Team coffee"

    # Delete one invoice
    r_del = client.delete(f"/api/invoices/{inv_id}", headers=ws_a)
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True


def test_analyze_sample_receipt_endpoint(client: TestClient) -> None:
    """Verify OpenCV + OCR + NLTK + ML analysis via POST /api/receipts/analyze."""
    samples = client.get("/api/samples").json()["samples"]
    if not samples:
        pytest.skip("No sample receipt images available")

    r_ana = client.post(
        "/api/receipts/analyze",
        data={"sample_name": samples[0], "preprocess_stage": "deskewed"},
        headers={"X-Workspace-Id": "user_scan"},
    )
    assert r_ana.status_code == 200
    body = r_ana.json()
    assert body["ocr_confidence"] > 50.0
    assert body["original_image"].startswith("data:image/png;base64,")
    assert body["preprocessed_image"].startswith("data:image/png;base64,")
    assert body["extracted"]["total"] is not None

    # Empty upload rejected cleanly
    bad = client.post("/api/receipts/analyze", data={}, headers={"X-Workspace-Id": "user_scan"})
    assert bad.status_code == 400
