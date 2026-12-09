"""Integration tests for FastAPI backend, auth isolation, and PWA routes (api.py)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import api


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide a FastAPI TestClient with isolated temporary auth and workspace storage."""
    ws_dir = tmp_path / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api, "WORKSPACES_DIR", ws_dir)
    application = api.create_app(auth_db_path=tmp_path / "users.db")
    return TestClient(application)


def _register_and_headers(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post(
        "/api/auth/register",
        json={"username": username, "password": password, "seed_demo": False},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_pwa_routes_and_health(client: TestClient) -> None:
    """Verify PWA entry, manifest, service worker, icons, health, and 401 protection."""
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Sign In" in r_index.text

    r_manifest = client.get("/manifest.json")
    assert r_manifest.status_code == 200
    manifest = r_manifest.json()
    assert manifest["display"] == "standalone"
    assert len(manifest["icons"]) >= 2

    assert client.get("/sw.js").status_code == 200
    assert client.get("/assets/icon-192.png").status_code == 200

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Unauthenticated requests to user data endpoints must return 401
    assert client.get("/api/dashboard").status_code == 401
    assert client.post("/api/chat", json={"query": "Top 5 vendors"}).status_code == 401


def test_user_auth_isolation_crud_export_audit_and_chat(client: TestClient) -> None:
    """Verify user1 can access only user1's data across CRUD, export, audit, and chat."""
    h1 = _register_and_headers(client, "user1", "pass1234")
    h2 = _register_and_headers(client, "user2", "pass5678")

    # Wrong password returns 401; valid login works
    assert client.post("/api/auth/login", json={"username": "user1", "password": "bad"}).status_code == 401
    login_ok = client.post("/api/auth/login", json={"username": "user1", "password": "pass1234"})
    assert login_ok.status_code == 200

    # User1 empty initially
    assert client.get("/api/dashboard", headers=h1).json()["kpis"]["invoice_count"] == 0

    # Save invoice to user1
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
    r_save = client.post("/api/receipts", json=save_payload, headers=h1)
    assert r_save.status_code == 200
    saved = r_save.json()
    assert saved["is_duplicate"] is False
    inv_id = saved["invoice_id"]

    # User2 remains completely isolated and cannot see or delete User1's invoice
    assert client.get("/api/dashboard", headers=h2).json()["kpis"]["invoice_count"] == 0
    assert client.delete(f"/api/invoices/{inv_id}", headers=h2).status_code == 404

    # Duplicate check on user1
    r_dup = client.post("/api/receipts", json=save_payload, headers=h1)
    assert r_dup.status_code == 200
    assert r_dup.json()["is_duplicate"] is True

    # Dashboard INR conversion for user1 (11.0 * 2 * 84 = 1848.0)
    dash_1 = client.get("/api/dashboard?currency=INR&usd_to_inr=84", headers=h1).json()
    assert dash_1["kpis"]["invoice_count"] == 2
    assert dash_1["kpis"]["total_spend"] == pytest.approx(1848.0)
    assert len(dash_1["duplicates"]) == 1

    # Vendor autocomplete Trie
    ac = client.get("/api/vendors/autocomplete?prefix=Star", headers=h1).json()
    assert "Starbucks Coffee" in ac["suggestions"]
    assert client.get("/api/vendors/autocomplete?prefix=Star", headers=h2).json()["suggestions"] == []

    # CSV export
    csv_resp = client.get("/api/export/csv?currency=INR", headers=h1)
    assert csv_resp.status_code == 200
    assert "Starbucks Coffee" in csv_resp.text

    # Chatbot query in INR
    chat = client.post(
        "/api/chat",
        json={"query": "Top 5 vendors", "currency": "INR", "usd_to_inr": 84.0},
        headers=h1,
    )
    assert chat.status_code == 200
    assert "₹1,848.00" in chat.json()["answer"]

    # Edit invoice vendor, total, and notes
    r_edit = client.put(
        f"/api/invoices/{inv_id}",
        json={"vendor_name": "Blue Bottle", "total": 15.0, "notes": "Team coffee"},
        headers=h1,
    )
    assert r_edit.status_code == 200
    assert r_edit.json()["updated"] is True
    dash_edited = client.get("/api/dashboard?currency=USD", headers=h1).json()
    edited_row = next(r for r in dash_edited["invoices"] if r["invoice_id"] == inv_id)
    assert edited_row["vendor_name"] == "Blue Bottle"
    assert edited_row["notes"] == "Team coffee"

    # Delete invoice by owner user1 succeeds; logout invalidates token
    assert client.delete(f"/api/invoices/{inv_id}", headers=h1).status_code == 200
    assert client.post("/api/auth/logout", headers=h1).status_code == 200
    assert client.get("/api/auth/me", headers=h1).status_code == 401


def test_analyze_sample_receipt_endpoint(client: TestClient) -> None:
    """Verify OpenCV + OCR + NLTK + ML analysis via POST /api/receipts/analyze."""
    samples = client.get("/api/samples").json()["samples"]
    if not samples:
        pytest.skip("No sample receipt images available")

    h_scan = _register_and_headers(client, "user_scan", "pass1234")
    r_ana = client.post(
        "/api/receipts/analyze",
        data={"sample_name": samples[0], "preprocess_stage": "deskewed"},
        headers=h_scan,
    )
    assert r_ana.status_code == 200
    body = r_ana.json()
    assert body["ocr_confidence"] > 50.0
    assert body["original_image"].startswith("data:image/png;base64,")
    assert body["preprocessed_image"].startswith("data:image/png;base64,")
    assert body["extracted"]["total"] is not None

    # Empty upload rejected cleanly
    bad = client.post("/api/receipts/analyze", data={}, headers=h_scan)
    assert bad.status_code == 400
