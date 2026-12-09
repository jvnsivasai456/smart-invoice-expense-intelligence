"""FastAPI backend and installable PWA host for Smart Invoice & Expense Intelligence.

Wraps the core OpenCV, Tesseract OCR, NLTK extraction, Scikit-Learn classification,
SciPy anomaly detection, custom algorithm indexing, SQLite persistence, and chatbot
modules behind a clean, multi-user workspace-isolated REST API and Mobile-First PWA.
"""

from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import sys
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import nltk
import pandas as pd
from pydantic import BaseModel, Field

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from algo.duplicates import DuplicateDetector
from algo.ranking import top_n_vendors
from algo.trie import VendorTrie
from analysis.anomalies import persist_anomalies, run_anomaly_detection
from analysis.eda import clean_expenses_with_report
from chatbot.bot import ExpenseChatbot
from config import (
    ANOMALY_HYPOTHESIS_ALPHA,
    ANOMALY_IQR_MULTIPLIER,
    ANOMALY_ZSCORE_THRESHOLD,
    ASSETS_DIR,
    DEFAULT_CATEGORIES,
    DEFAULT_CURRENCY,
    EDA_TOP_VENDORS_N,
    IMAGES_DIR,
    LABELS_DIR,
    ML_MODEL_PATH,
    NLTK_DATA_DIR,
    WEB_DIR,
    WORKSPACES_DIR,
    ensure_directories,
    get_logger,
    resolve_tesseract_cmd,
)
from db.auth import AUTH_DB_PATH, AuthError, AuthManager, get_user_db_path
from db.database import DatabaseError, DatabaseManager, Invoice, InvoiceItem
from main import infer_category
from ml.predict import ExpenseClassifier, PredictionError, PredictionResult
from nlp.extract import extract_invoice_fields
from vision.ocr import OCREngine, OCRError
from vision.preprocess import PreprocessingError, preprocess_image

logger = get_logger(__name__)

DEFAULT_USD_TO_INR: float = 84.0
SUPPORTED_CURRENCIES: tuple[str, ...] = ("INR", "USD", "EUR", "GBP", "JPY", "CAD", "AUD")


class AuthRegisterRequest(BaseModel):
    """Request body for new user account creation."""

    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=4, max_length=128)
    seed_demo: bool = False


class AuthLoginRequest(BaseModel):
    """Request body for user login."""

    username: str = Field(..., min_length=1, max_length=32)
    password: str = Field(..., min_length=1, max_length=128)


class LineItemPayload(BaseModel):
    """Pydantic schema for an editable invoice line item."""

    description: str = Field(..., min_length=1)
    quantity: float = Field(default=1.0, gt=0)
    unit_price: float = Field(default=0.0, ge=0)
    line_total: float | None = Field(default=None, ge=0)


class SaveInvoiceRequest(BaseModel):
    """Pydantic schema for saving an invoice and its line items into SQLite."""

    vendor_name: str = Field(..., min_length=1)
    category_name: str = Field(default="other", min_length=1)
    invoice_date: str = Field(..., min_length=10, max_length=10)
    total: float = Field(..., ge=0)
    invoice_number: str | None = None
    subtotal: float | None = Field(default=None, ge=0)
    tax: float = Field(default=0.0, ge=0)
    currency: str = Field(default=DEFAULT_CURRENCY, min_length=3, max_length=6)
    raw_text: str | None = None
    ocr_confidence: float | None = None
    notes: str | None = None
    items: list[LineItemPayload] = Field(default_factory=list)


class UpdateInvoiceRequest(BaseModel):
    """Pydantic schema for editing an existing saved invoice."""

    vendor_name: str | None = Field(default=None, min_length=1)
    category_name: str | None = Field(default=None, min_length=1)
    invoice_date: str | None = Field(default=None, min_length=10, max_length=10)
    total: float | None = Field(default=None, ge=0)
    notes: str | None = None


class AnomalyPersistRequest(BaseModel):
    """Request body for running and persisting SciPy anomaly flags."""

    zscore_threshold: float = Field(default=ANOMALY_ZSCORE_THRESHOLD, ge=1.0, le=5.0)
    iqr_multiplier: float = Field(default=ANOMALY_IQR_MULTIPLIER, ge=0.5, le=4.0)
    hypothesis_test: str = Field(default="kruskal")


class WorkspaceResetRequest(BaseModel):
    """Request body for resetting or seeding a user workspace database."""

    seed: bool = True


class ChatRequest(BaseModel):
    """Request body for natural-language expense chatbot queries."""

    query: str = Field(..., min_length=1, max_length=500)
    currency: str = Field(default="INR")
    usd_to_inr: float = Field(default=DEFAULT_USD_TO_INR, gt=0, le=1000)


def ensure_nltk_ready() -> None:
    """Ensure required NLTK corpora exist in a writable directory."""
    if NLTK_DATA_DIR.is_dir() and str(NLTK_DATA_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DATA_DIR))
    home_nltk = Path.home() / "nltk_data"
    home_nltk.mkdir(parents=True, exist_ok=True)
    if str(home_nltk) not in nltk.data.path:
        nltk.data.path.insert(0, str(home_nltk))

    required = {
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/wordnet": "wordnet",
        "corpora/stopwords": "stopwords",
        "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
    }
    for resource_path, pkg in required.items():
        found = False
        for candidate in (resource_path, f"{resource_path}.zip"):
            try:
                nltk.data.find(candidate)
                found = True
                break
            except LookupError:
                continue
        if not found:
            try:
                nltk.download(pkg, download_dir=str(home_nltk), quiet=True)
            except Exception as exc:
                logger.warning("Could not download NLTK package %r: %s", pkg, exc)


def seed_workspace_db(db: DatabaseManager, labels_dir: Path = LABELS_DIR) -> int:
    """Populate a workspace SQLite DB with built-in demo receipts and anomaly flags."""
    if not labels_dir.is_dir():
        return 0
    inserted = 0
    for label_path in sorted(labels_dir.glob("*.json")):
        try:
            payload = json.loads(label_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        vendor_name = str(payload.get("vendor") or "").strip()
        inv_date = str(payload.get("date") or "").strip()
        total = payload.get("total")
        if not vendor_name or not inv_date or total is None:
            continue
        category_name = str(payload.get("category") or "other").strip().lower()
        vendor = db.get_or_create_vendor(vendor_name, category_hint=category_name)
        category = db.get_or_create_category(category_name)
        assert vendor.id is not None and category.id is not None
        items = [
            InvoiceItem(
                description=str(it.get("description") or "Item"),
                quantity=float(it.get("quantity") or 1.0),
                unit_price=float(it.get("unit_price") or 0.0),
                line_total=float(it.get("line_total") or 0.0),
            )
            for it in payload.get("items", [])
        ]
        db.create_invoice(
            Invoice(
                vendor_id=vendor.id,
                category_id=category.id,
                invoice_date=inv_date,
                invoice_number=payload.get("invoice_number"),
                subtotal=payload.get("subtotal"),
                tax=float(payload.get("tax") or 0.0),
                total=float(total),
                currency=str(payload.get("currency") or DEFAULT_CURRENCY),
                raw_text=str(payload.get("raw_text") or ""),
                image_path=str(IMAGES_DIR / f"{label_path.stem}.png"),
                ocr_confidence=92.0,
                items=items,
            )
        )
        inserted += 1

    if inserted > 0:
        report = run_anomaly_detection(
            db,
            zscore_threshold=ANOMALY_ZSCORE_THRESHOLD,
            iqr_multiplier=ANOMALY_IQR_MULTIPLIER,
            alpha=ANOMALY_HYPOTHESIS_ALPHA,
        )
        persist_anomalies(db, report)
    return inserted


def get_user_db(username: str) -> DatabaseManager:
    """Resolve and initialize an isolated SQLite DatabaseManager for an authenticated user."""
    ensure_directories()
    WORKSPACES_DIR.mkdir(parents=True, exist_ok=True)
    db_path = get_user_db_path(username, workspaces_dir=WORKSPACES_DIR)
    is_new = not db_path.exists()
    db = DatabaseManager(db_path=db_path)
    if is_new:
        db.initialize(seed_categories=True)
    return db


def _extract_bearer_token(authorization: str | None) -> str | None:
    """Extract bearer token string from HTTP Authorization header."""
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _encode_image_data_uri(image: Any) -> str:
    """Encode an OpenCV BGR/grayscale image array as a base64 PNG data URI."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _convert_amount(amount: float, currency: str, usd_to_inr: float) -> float:
    """Convert stored USD values into requested display currency."""
    if currency.upper() == "INR":
        return round(float(amount) * usd_to_inr, 2)
    return round(float(amount), 2)


def _localize_bot_currency(text: str, currency: str, usd_to_inr: float) -> str:
    """Convert $-formatted amounts in chatbot text into INR (₹) when INR is selected."""
    if currency.upper() != "INR":
        return text

    def _repl(match: re.Match[str]) -> str:
        val = float(match.group(1).replace(",", "")) * usd_to_inr
        return f"₹{val:,.2f}"

    return re.sub(r"\$([0-9][0-9,]*(?:\.[0-9]{1,2})?)", _repl, text)


def _filter_records(
    details: list[dict[str, Any]],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    vendor: str | None = None,
    anomalies_only: bool = False,
) -> pd.DataFrame:
    """Filter joined invoice detail dictionaries cleanly via Pandas."""
    if not details:
        return pd.DataFrame()
    clean_res = clean_expenses_with_report(pd.DataFrame(details), drop_duplicates=False)
    df = pd.DataFrame(details).copy()
    if df.empty or clean_res.cleaned_df.empty:
        return pd.DataFrame()
    df["invoice_date_str"] = df["invoice_date"].astype(str)
    df["is_anomaly_bool"] = df.get("is_anomaly", 0).astype(bool)

    if start_date:
        df = df[df["invoice_date_str"] >= start_date]
    if end_date:
        df = df[df["invoice_date_str"] <= end_date]
    if category and category.lower() != "all":
        df = df[df["category_name"].str.lower() == category.lower()]
    if vendor and vendor.lower() != "all":
        df = df[df["vendor_name"].str.lower() == vendor.lower()]
    if anomalies_only:
        df = df[df["is_anomaly_bool"]]
    return df


def create_app(auth_db_path: Path | str = AUTH_DB_PATH) -> FastAPI:
    """Construct and configure the FastAPI + PWA application with per-user auth."""
    application = FastAPI(
        title="Invoice & Expense Intelligence API",
        version="1.0.0",
        description="End-to-end Receipt OCR, NLP extraction, ML categorization, SciPy anomaly auditing, and PWA backend.",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ensure_nltk_ready()
    ensure_directories()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    WORKSPACES_DIR.mkdir(parents=True, exist_ok=True)
    auth = AuthManager(db_path=auth_db_path)

    def require_user_db(authorization: str | None) -> tuple[str, DatabaseManager]:
        token = _extract_bearer_token(authorization)
        username = auth.verify_session(token)
        if username is None:
            raise HTTPException(
                status_code=401,
                detail="Authentication required. Please sign in to access your private ledger.",
            )
        return username, get_user_db(username)

    application.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
    application.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_pwa_index() -> FileResponse:
        index_file = WEB_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="PWA frontend not found.")
        return FileResponse(str(index_file), media_type="text/html")

    @application.get("/manifest.json", include_in_schema=False)
    async def serve_manifest() -> FileResponse:
        manifest_file = WEB_DIR / "manifest.json"
        if not manifest_file.is_file():
            raise HTTPException(status_code=404, detail="PWA manifest not found.")
        return FileResponse(str(manifest_file), media_type="application/manifest+json")

    @application.get("/sw.js", include_in_schema=False)
    async def serve_sw() -> FileResponse:
        sw_file = WEB_DIR / "sw.js"
        if not sw_file.is_file():
            raise HTTPException(status_code=404, detail="Service worker not found.")
        return FileResponse(
            str(sw_file),
            media_type="application/javascript",
            headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
        )

    @application.get("/api/health")
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tesseract_available": resolve_tesseract_cmd() is not None,
            "ml_model_loaded": ML_MODEL_PATH.is_file(),
            "categories": [name for name, _ in DEFAULT_CATEGORIES],
            "currencies": list(SUPPORTED_CURRENCIES),
        }

    @application.post("/api/auth/register")
    def register_account(req: AuthRegisterRequest) -> dict[str, Any]:
        try:
            username = auth.register_user(req.username, req.password)
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        db = get_user_db(username)
        if req.seed_demo:
            seed_workspace_db(db)
        token = auth.create_session(username)
        return {"username": username, "token": token}

    @application.post("/api/auth/login")
    def login_account(req: AuthLoginRequest) -> dict[str, Any]:
        try:
            username = auth.authenticate_user(req.username, req.password)
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        token = auth.create_session(username)
        return {"username": username, "token": token}

    @application.post("/api/auth/logout")
    def logout_account(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        token = _extract_bearer_token(authorization)
        auth.revoke_session(token)
        return {"logged_out": True}

    @application.get("/api/auth/me")
    def whoami(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        username = auth.verify_session(_extract_bearer_token(authorization))
        if username is None:
            raise HTTPException(status_code=401, detail="Not authenticated.")
        return {"username": username, "authenticated": True}

    @application.get("/api/samples")
    def list_sample_receipts() -> dict[str, Any]:
        samples = sorted(p.name for p in IMAGES_DIR.glob("*.png")) if IMAGES_DIR.is_dir() else []
        return {"samples": samples}

    @application.post("/api/workspaces/reset")
    def reset_workspace(
        req: WorkspaceResetRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        username, db = require_user_db(authorization)
        db.close()
        target_path = get_user_db_path(username, workspaces_dir=WORKSPACES_DIR)
        if target_path.exists():
            target_path.unlink()
        fresh = DatabaseManager(db_path=target_path)
        fresh.initialize(seed_categories=True)
        inserted = seed_workspace_db(fresh) if req.seed else 0
        return {"username": username, "seeded": req.seed, "invoice_count": inserted}

    @application.get("/api/vendors/autocomplete")
    def autocomplete_vendors(
        prefix: str = Query(default="", max_length=60),
        limit: int = Query(default=6, ge=1, le=20),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _, db = require_user_db(authorization)
        trie = VendorTrie()
        for v in db.list_vendors():
            trie.insert(v.name)
        matches = trie.autocomplete(prefix, limit=limit) if prefix.strip() else []
        return {"prefix": prefix, "suggestions": matches}

    @application.post("/api/receipts/analyze")
    async def analyze_receipt(
        file: UploadFile | None = File(default=None),
        sample_name: str | None = Form(default=None),
        preprocess_stage: str = Form(default="deskewed"),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _, db = require_user_db(authorization)
        if preprocess_stage not in ("deskewed", "thresholded"):
            raise HTTPException(status_code=400, detail="preprocess_stage must be 'deskewed' or 'thresholded'.")

        if file is not None:
            raw_bytes = await file.read()
            filename = file.filename or "upload.png"
        elif sample_name:
            safe_name = Path(sample_name).name
            sample_path = IMAGES_DIR / safe_name
            if not sample_path.is_file():
                raise HTTPException(status_code=404, detail=f"Sample receipt '{safe_name}' not found.")
            raw_bytes = sample_path.read_bytes()
            filename = safe_name
        else:
            raise HTTPException(status_code=400, detail="Provide an image file or sample_name.")

        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

        import numpy as np

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise HTTPException(status_code=400, detail=f"Could not decode image '{filename}'.")

        try:
            prep = preprocess_image(bgr)
            engine = OCREngine(preprocess_stage=preprocess_stage)
            ocr_res = engine.recognize_image(bgr, preprocess=True)
        except (PreprocessingError, OCRError) as exc:
            raise HTTPException(status_code=422, detail=f"Vision/OCR processing failed: {exc}") from exc

        extracted = extract_invoice_fields(ocr_res.text)
        ml_pred: PredictionResult | None = None
        predicted_category = infer_category(extracted)
        if ML_MODEL_PATH.is_file():
            try:
                clf = ExpenseClassifier(model_path=ML_MODEL_PATH)
                clf.load()
                ml_pred = clf.predict_invoice(extracted)
                predicted_category = ml_pred.category
            except PredictionError as exc:
                logger.warning("ML fallback to rules for %s: %s", filename, exc)

        prep_img = prep.thresholded if preprocess_stage == "thresholded" else prep.deskewed
        dup_preview = False
        if extracted.vendor and extracted.invoice_date and extracted.total is not None:
            detector = DuplicateDetector()
            for row in db.get_invoices_with_details():
                detector.add(str(row["vendor_name"]), str(row["invoice_date"]), float(row["total"]))
            dup_preview = detector.is_duplicate(
                extracted.vendor, extracted.invoice_date, float(extracted.total)
            )

        return {
            "filename": filename,
            "preprocess_stage": preprocess_stage,
            "skew_angle": round(float(prep.skew_angle), 2),
            "perspective_applied": bool(prep.perspective_applied),
            "original_image": _encode_image_data_uri(bgr),
            "preprocessed_image": _encode_image_data_uri(prep_img),
            "ocr_text": ocr_res.text,
            "ocr_confidence": round(float(ocr_res.confidence), 2),
            "predicted_category": predicted_category,
            "ml_confidence": round(float(ml_pred.confidence) * 100.0, 2) if ml_pred else None,
            "is_potential_duplicate": dup_preview,
            "extracted": extracted.to_dict(),
        }

    @application.post("/api/receipts")
    def save_receipt(
        req: SaveInvoiceRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ws, db = require_user_db(authorization)
        existing = db.get_invoices_with_details()
        detector = DuplicateDetector()
        for row in existing:
            detector.add(str(row["vendor_name"]), str(row["invoice_date"]), float(row["total"]))
        is_dup = detector.is_duplicate(req.vendor_name, req.invoice_date, float(req.total))

        try:
            items = [
                InvoiceItem(
                    description=it.description.strip(),
                    quantity=it.quantity,
                    unit_price=it.unit_price,
                    line_total=it.line_total,
                )
                for it in req.items
                if it.description.strip()
            ]
            vendor = db.get_or_create_vendor(req.vendor_name.strip(), category_hint=req.category_name)
            category = db.get_or_create_category(req.category_name.strip().lower())
            assert vendor.id is not None and category.id is not None
            inv_id = db.create_invoice(
                Invoice(
                    vendor_id=vendor.id,
                    category_id=category.id,
                    invoice_number=req.invoice_number or None,
                    invoice_date=req.invoice_date,
                    subtotal=req.subtotal,
                    tax=req.tax,
                    total=req.total,
                    currency=req.currency.upper(),
                    raw_text=req.raw_text,
                    ocr_confidence=req.ocr_confidence,
                    notes=req.notes or None,
                    items=items,
                )
            )
        except (ValueError, DatabaseError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "workspace_id": ws,
            "invoice_id": inv_id,
            "is_duplicate": is_dup,
        }

    @application.put("/api/invoices/{invoice_id}")
    def update_invoice_endpoint(
        invoice_id: int,
        req: UpdateInvoiceRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ws, db = require_user_db(authorization)
        existing = db.get_invoice(invoice_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Invoice #{invoice_id} not found.")
        updates: dict[str, Any] = {}
        try:
            if req.category_name is not None:
                cat = db.get_or_create_category(req.category_name.strip().lower())
                assert cat.id is not None
                updates["category_id"] = cat.id
            if req.vendor_name is not None:
                vend = db.get_or_create_vendor(
                    req.vendor_name.strip(),
                    category_hint=req.category_name or "other",
                )
                assert vend.id is not None
                updates["vendor_id"] = vend.id
            if req.invoice_date is not None:
                updates["invoice_date"] = req.invoice_date
            if req.total is not None:
                updates["total"] = req.total
            if req.notes is not None:
                updates["notes"] = req.notes.strip() or None
            if updates:
                db.update_invoice(invoice_id, **updates)
        except (ValueError, DatabaseError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"workspace_id": ws, "updated": True, "invoice_id": invoice_id}

    @application.delete("/api/invoices/{invoice_id}")
    def delete_invoice(
        invoice_id: int,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ws, db = require_user_db(authorization)
        deleted = db.delete_invoice(invoice_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Invoice #{invoice_id} not found.")
        return {"workspace_id": ws, "deleted": True, "invoice_id": invoice_id}

    @application.get("/api/dashboard")
    def get_dashboard(
        currency: str = Query(default="INR"),
        usd_to_inr: float = Query(default=DEFAULT_USD_TO_INR, gt=0, le=1000),
        start_date: str | None = Query(default=None),
        end_date: str | None = Query(default=None),
        category: str | None = Query(default=None),
        vendor: str | None = Query(default=None),
        anomalies_only: bool = Query(default=False),
        zscore_threshold: float = Query(default=ANOMALY_ZSCORE_THRESHOLD, ge=1.0, le=5.0),
        iqr_multiplier: float = Query(default=ANOMALY_IQR_MULTIPLIER, ge=0.5, le=4.0),
        hypothesis_test: str = Query(default="kruskal"),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ws, db = require_user_db(authorization)
        curr = "INR" if currency.upper() == "INR" else "USD"
        symbol = "₹" if curr == "INR" else "$"
        details = db.get_invoices_with_details()

        all_categories = sorted(
            {str(d["category_name"]) for d in details if d.get("category_name")}
        )
        all_vendors = sorted({str(d["vendor_name"]) for d in details if d.get("vendor_name")})
        all_dates = sorted({str(d["invoice_date"]) for d in details if d.get("invoice_date")})

        anomaly_report = run_anomaly_detection(
            db,
            zscore_threshold=zscore_threshold,
            iqr_multiplier=iqr_multiplier,
            hypothesis_test=hypothesis_test if hypothesis_test in ("kruskal", "anova") else "kruskal",
            alpha=ANOMALY_HYPOTHESIS_ALPHA,
        )
        live_flagged_ids = {a.invoice_id: a.reason_text for a in anomaly_report.anomalies}
        duplicates = DuplicateDetector.find_duplicates_in_records(details) if details else []

        filtered = _filter_records(
            details,
            start_date=start_date,
            end_date=end_date,
            category=category,
            vendor=vendor,
            anomalies_only=anomalies_only,
        )

        if filtered.empty:
            return {
                "workspace_id": ws,
                "currency": curr,
                "symbol": symbol,
                "usd_to_inr": usd_to_inr,
                "kpis": {
                    "total_spend": 0.0,
                    "invoice_count": 0,
                    "avg_invoice": 0.0,
                    "flagged_anomalies": 0,
                },
                "filters": {
                    "categories": all_categories,
                    "vendors": all_vendors,
                    "min_date": all_dates[0] if all_dates else None,
                    "max_date": all_dates[-1] if all_dates else None,
                },
                "charts": {
                    "by_category": [],
                    "by_date": [],
                    "top_vendors": [],
                },
                "invoices": [],
                "anomalies": {
                    "total_invoices": anomaly_report.total_invoices,
                    "flagged_count": anomaly_report.total_anomalies,
                    "hypothesis_test": asdict(anomaly_report.category_test)
                    if anomaly_report.category_test
                    else None,
                    "items": [],
                },
                "duplicates": [],
            }

        filtered["display_total"] = filtered["total"].apply(
            lambda v: _convert_amount(float(v), curr, usd_to_inr)
        )
        persisted_count = int(filtered["is_anomaly_bool"].sum())
        kpi_anomaly_count = (
            anomaly_report.total_anomalies
            if (persisted_count == 0 and len(filtered) == len(details))
            else persisted_count
        )

        cat_agg = (
            filtered.groupby("category_name", as_index=False)
            .agg(spend=("display_total", "sum"), invoices=("invoice_id", "count"))
            .sort_values("spend", ascending=False)
        )
        date_agg = (
            filtered.groupby("invoice_date_str", as_index=False)
            .agg(spend=("display_total", "sum"), invoices=("invoice_id", "count"))
            .sort_values("invoice_date_str")
        )
        vend_agg = (
            filtered.groupby("vendor_name", as_index=False)
            .agg(spend=("display_total", "sum"), invoices=("invoice_id", "count"))
            .sort_values("spend", ascending=False)
            .head(EDA_TOP_VENDORS_N)
        )

        # Fallback to min-heap ranker check on full details for top spenders metadata
        _ = top_n_vendors(details, n=5)

        invoice_rows = [
            {
                "invoice_id": int(r["invoice_id"]),
                "invoice_date": str(r["invoice_date"]),
                "vendor_name": str(r["vendor_name"]),
                "category_name": str(r["category_name"]),
                "invoice_number": r.get("invoice_number"),
                "display_total": float(r["display_total"]),
                "raw_total": float(r["total"]),
                "currency": str(r.get("currency") or DEFAULT_CURRENCY),
                "ocr_confidence": round(float(r["ocr_confidence"]), 1)
                if r.get("ocr_confidence") is not None
                else None,
                "notes": r.get("notes") or "",
                "is_anomaly": bool(r["is_anomaly_bool"]) or (int(r["invoice_id"]) in live_flagged_ids),
                "anomaly_reason": r.get("anomaly_reason") or live_flagged_ids.get(int(r["invoice_id"])),
            }
            for r in filtered.sort_values("invoice_date_str", ascending=False).to_dict(orient="records")
        ]

        return {
            "workspace_id": ws,
            "currency": curr,
            "symbol": symbol,
            "usd_to_inr": usd_to_inr,
            "kpis": {
                "total_spend": round(float(filtered["display_total"].sum()), 2),
                "invoice_count": int(len(filtered)),
                "avg_invoice": round(float(filtered["display_total"].mean()), 2),
                "flagged_anomalies": kpi_anomaly_count,
            },
            "filters": {
                "categories": all_categories,
                "vendors": all_vendors,
                "min_date": all_dates[0] if all_dates else None,
                "max_date": all_dates[-1] if all_dates else None,
            },
            "charts": {
                "by_category": [
                    {
                        "category": str(r["category_name"]),
                        "spend": round(float(r["spend"]), 2),
                        "invoices": int(r["invoices"]),
                    }
                    for r in cat_agg.to_dict(orient="records")
                ],
                "by_date": [
                    {
                        "date": str(r["invoice_date_str"]),
                        "spend": round(float(r["spend"]), 2),
                        "invoices": int(r["invoices"]),
                    }
                    for r in date_agg.to_dict(orient="records")
                ],
                "top_vendors": [
                    {
                        "vendor": str(r["vendor_name"]),
                        "spend": round(float(r["spend"]), 2),
                        "invoices": int(r["invoices"]),
                    }
                    for r in vend_agg.to_dict(orient="records")
                ],
            },
            "invoices": invoice_rows,
            "anomalies": {
                "total_invoices": anomaly_report.total_invoices,
                "flagged_count": anomaly_report.total_anomalies,
                "hypothesis_test": asdict(anomaly_report.category_test)
                if anomaly_report.category_test
                else None,
                "items": [
                    {
                        "invoice_id": a.invoice_id,
                        "vendor_name": a.vendor_name,
                        "category_name": a.category_name,
                        "invoice_date": a.invoice_date,
                        "display_total": _convert_amount(a.total, curr, usd_to_inr),
                        "reasons": a.reason_text,
                    }
                    for a in anomaly_report.anomalies
                ],
            },
            "duplicates": [
                {
                    "vendor": m.key.vendor_norm.title(),
                    "date": m.key.invoice_date,
                    "display_total": _convert_amount(m.key.total_cents / 100.0, curr, usd_to_inr),
                    "occurrences": m.count,
                }
                for m in duplicates
            ],
        }

    @application.get("/api/export/csv")
    def export_csv(
        currency: str = Query(default="INR"),
        usd_to_inr: float = Query(default=DEFAULT_USD_TO_INR, gt=0, le=1000),
        start_date: str | None = Query(default=None),
        end_date: str | None = Query(default=None),
        category: str | None = Query(default=None),
        vendor: str | None = Query(default=None),
        anomalies_only: bool = Query(default=False),
        authorization: str | None = Header(default=None),
    ) -> Response:
        _, db = require_user_db(authorization)
        curr = "INR" if currency.upper() == "INR" else "USD"
        details = db.get_invoices_with_details()
        filtered = _filter_records(
            details,
            start_date=start_date,
            end_date=end_date,
            category=category,
            vendor=vendor,
            anomalies_only=anomalies_only,
        )
        if filtered.empty:
            csv_bytes = b"invoice_id,invoice_date,vendor_name,category_name,total,currency\n"
        else:
            filtered["display_total"] = filtered["total"].apply(
                lambda v: _convert_amount(float(v), curr, usd_to_inr)
            )
            cols = [
                "invoice_id",
                "invoice_date",
                "vendor_name",
                "category_name",
                "display_total",
                "currency",
                "ocr_confidence",
                "is_anomaly_bool",
                "anomaly_reason",
            ]
            out_df = filtered[[c for c in cols if c in filtered.columns]].rename(
                columns={"display_total": f"total_{curr.lower()}", "is_anomaly_bool": "is_anomaly"}
            )
            csv_bytes = out_df.to_csv(index=False).encode("utf-8")

        return StreamingResponse(
            io.BytesIO(csv_bytes),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="expenses_export.csv"'},
        )

    @application.post("/api/anomalies/persist")
    def persist_workspace_anomalies(
        req: AnomalyPersistRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ws, db = require_user_db(authorization)
        test_name = req.hypothesis_test if req.hypothesis_test in ("kruskal", "anova") else "kruskal"
        report = run_anomaly_detection(
            db,
            zscore_threshold=req.zscore_threshold,
            iqr_multiplier=req.iqr_multiplier,
            hypothesis_test=test_name,
            alpha=ANOMALY_HYPOTHESIS_ALPHA,
        )
        flagged, cleared = persist_anomalies(db, report)
        return {
            "workspace_id": ws,
            "flagged": flagged,
            "cleared": cleared,
            "total_anomalies": report.total_anomalies,
            "hypothesis_test": asdict(report.category_test) if report.category_test else None,
        }

    @application.post("/api/chat")
    def query_chatbot(
        req: ChatRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        ws, db = require_user_db(authorization)
        bot = ExpenseChatbot(db=db)
        resp = bot.ask(req.query)
        answer = _localize_bot_currency(resp.answer, req.currency, req.usd_to_inr)
        return {
            "workspace_id": ws,
            "intent": resp.intent,
            "answer": answer,
            "entities": asdict(resp.entities),
            "data": resp.data,
        }

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
