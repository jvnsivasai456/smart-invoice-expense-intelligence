"""Streamlit dashboard for the Smart Invoice & Expense Intelligence System.

Provides four interactive tabs:
1. Receipt Upload & Extraction (with OpenCV preview, OCR, ML classification, and editable fields)
2. Analytics & EDA Charts (category, monthly, and vendor spend via Pandas/Matplotlib)
3. Anomaly Detection & Duplicates (SciPy z-score/IQR, Kruskal-Wallis/ANOVA, HashMap duplicates)
4. Natural-Language Expense Chatbot (NLTK intent & entity queries over SQLite)
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any

import altair as alt
import cv2
import nltk
import numpy as np
import pandas as pd
import streamlit as st

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from algo.duplicates import DuplicateDetector, DuplicateMatch
from algo.ranking import VendorSpend, top_n_vendors
from algo.trie import VendorTrie
from analysis.anomalies import AnomalyReport, persist_anomalies, run_anomaly_detection
from analysis.eda import clean_expenses_with_report
from chatbot.bot import ExpenseChatbot
from config import (
    ANOMALY_HYPOTHESIS_ALPHA,
    ANOMALY_IQR_MULTIPLIER,
    ANOMALY_ZSCORE_THRESHOLD,
    DB_PATH,
    DEFAULT_CATEGORIES,
    DEFAULT_CURRENCY,
    EDA_TOP_VENDORS_N,
    IMAGES_DIR,
    LABELS_DIR,
    ML_MODEL_PATH,
    ensure_directories,
    get_logger,
)
import db.auth as auth_mod
from db.auth import AuthError, AuthManager
from db.database import DatabaseError, DatabaseManager, Invoice, InvoiceItem
from main import infer_category
from ml.predict import ExpenseClassifier, PredictionError, PredictionResult
from nlp.extract import ExtractedInvoice, extract_invoice_fields
from vision.ocr import OCREngine, OCRResult
from vision.preprocess import PreprocessResult, preprocess_image

logger = get_logger(__name__)


@dataclass(slots=True)
class UploadedReceiptAnalysis:
    """Intermediate analysis bundle returned for an uploaded receipt image."""

    bgr_image: np.ndarray
    preprocess_result: PreprocessResult
    ocr_result: OCRResult
    extracted: ExtractedInvoice
    predicted_category: str
    ml_prediction: PredictionResult | None = None


DEFAULT_USD_TO_INR: float = 84.0
SUPPORTED_CURRENCIES: tuple[str, ...] = ("INR", "USD", "EUR", "GBP", "JPY", "CAD", "AUD")


def _convert_amount(amount: float, display_currency: str, usd_to_inr: float) -> float:
    """Convert a USD-denominated amount to the selected display currency."""
    if display_currency == "INR":
        return amount * usd_to_inr
    return amount


def _format_money(amount: float, display_currency: str, usd_to_inr: float = 1.0) -> str:
    """Format an amount in INR (₹) or USD ($)."""
    converted = _convert_amount(amount, display_currency, usd_to_inr)
    symbol = "₹" if display_currency == "INR" else "$"
    return f"{symbol}{converted:,.2f}"


@st.cache_resource(show_spinner=False)
def _ensure_nltk_resources() -> None:
    """Ensure required NLTK corpora are available on fresh cloud containers."""
    download_dir = Path.home() / "nltk_data"
    download_dir.mkdir(parents=True, exist_ok=True)
    if str(download_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(download_dir))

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
                nltk.download(pkg, download_dir=str(download_dir), quiet=True)
            except Exception as exc:
                logger.warning("Failed to download NLTK package %r: %s", pkg, exc)


def seed_demo_database(db: DatabaseManager, labels_dir: Path = LABELS_DIR) -> int:
    """Populate SQLite with the 22 built-in ground-truth sample receipts."""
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
    return inserted


def get_db_manager(db_path: Path | str = DB_PATH) -> DatabaseManager:
    """Initialize and return a DatabaseManager instance."""
    ensure_directories()
    db = DatabaseManager(db_path=db_path)
    if not Path(db_path).exists():
        db.initialize(seed_categories=True)
    return db


def analyze_uploaded_bytes(
    image_bytes: bytes,
    filename: str = "uploaded_receipt.png",
    preprocess_stage: str = "deskewed",
    model_path: Path | str = ML_MODEL_PATH,
) -> UploadedReceiptAnalysis:
    """Decode uploaded image bytes and run OpenCV -> OCR -> NLTK -> ML classification.

    Args:
        image_bytes: Raw uploaded image bytes.
        filename: Original filename for metadata/logging.
        preprocess_stage: OpenCV stage passed to Tesseract (``'deskewed'`` or ``'thresholded'``).
        model_path: Path to trained joblib ML expense classifier.

    Returns:
        ``UploadedReceiptAnalysis`` containing preprocessed image, OCR, extraction, and category.

    Raises:
        ValueError: If bytes are empty or image cannot be decoded.
    """
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Could not decode image '{filename}'.")

    prep = preprocess_image(bgr)
    engine = OCREngine(preprocess_stage=preprocess_stage)
    ocr_res = engine.recognize_image(bgr, preprocess=True)
    extracted = extract_invoice_fields(ocr_res.text)

    ml_pred: PredictionResult | None = None
    category = infer_category(extracted)
    model_file = Path(model_path)
    if model_file.is_file():
        try:
            classifier = ExpenseClassifier(model_path=model_file)
            classifier.load()
            ml_pred = classifier.predict_invoice(extracted)
            category = ml_pred.category
        except PredictionError as exc:
            logger.warning("ML classification fallback to rules: %s", exc)

    return UploadedReceiptAnalysis(
        bgr_image=bgr,
        preprocess_result=prep,
        ocr_result=ocr_res,
        extracted=extracted,
        predicted_category=category,
        ml_prediction=ml_pred,
    )


def save_edited_invoice(
    db: DatabaseManager,
    vendor_name: str,
    category_name: str,
    invoice_date: str,
    total: float,
    invoice_number: str | None = None,
    subtotal: float | None = None,
    tax: float = 0.0,
    currency: str = DEFAULT_CURRENCY,
    raw_text: str | None = None,
    ocr_confidence: float | None = None,
    notes: str | None = None,
    items: list[dict[str, Any]] | None = None,
) -> tuple[int, bool]:
    """Validate editable invoice fields, check duplicate key, and save to SQLite.

    Args:
        db: Initialized DatabaseManager.
        vendor_name: Edited vendor name.
        category_name: Edited expense category name.
        invoice_date: ISO date (YYYY-MM-DD).
        total: Invoice total amount.
        invoice_number: Optional invoice number.
        subtotal: Optional subtotal.
        tax: Tax amount.
        currency: 3-letter currency code.
        raw_text: Optional OCR raw text.
        ocr_confidence: Optional OCR confidence score.
        notes: Optional user notes.
        items: Optional list of item dicts (description, quantity, unit_price, line_total).

    Returns:
        Tuple of ``(saved_invoice_id, is_potential_duplicate)``.
    """
    existing = db.get_invoices_with_details()
    detector = DuplicateDetector()
    for row in existing:
        detector.add(str(row["vendor_name"]), str(row["invoice_date"]), float(row["total"]), record=row["invoice_id"])
    is_dup = detector.is_duplicate(vendor_name, invoice_date, float(total))

    parsed_items: list[InvoiceItem] = []
    for item in items or []:
        desc = str(item.get("description", "")).strip()
        if not desc:
            continue
        parsed_items.append(
            InvoiceItem(
                description=desc,
                quantity=float(item.get("quantity", 1.0)),
                unit_price=float(item.get("unit_price", 0.0)),
                line_total=(
                    float(item["line_total"]) if item.get("line_total") is not None else None
                ),
            )
        )

    # Validate Invoice fields before creating vendor/category rows
    probe_invoice = Invoice(
        vendor_id=1,
        category_id=1,
        invoice_number=invoice_number or None,
        invoice_date=invoice_date,
        subtotal=subtotal,
        tax=tax,
        total=total,
        currency=currency or DEFAULT_CURRENCY,
        raw_text=raw_text,
        ocr_confidence=ocr_confidence,
        notes=notes or None,
        items=parsed_items,
    )
    vendor = db.get_or_create_vendor(vendor_name, category_hint=category_name)
    category = db.get_or_create_category(category_name)
    assert vendor.id is not None and category.id is not None
    probe_invoice.vendor_id = vendor.id
    probe_invoice.category_id = category.id
    invoice_id = db.create_invoice(probe_invoice)
    logger.info("Saved dashboard invoice id=%d vendor=%s total=%.2f", invoice_id, vendor.name, total)
    return invoice_id, is_dup


def load_dashboard_snapshot(db: DatabaseManager) -> dict[str, Any]:
    """Load joined invoices, cleaned DataFrame, vendor trie, top spenders, and duplicates."""
    details = db.get_invoices_with_details()
    raw_df = pd.DataFrame(details)
    if not raw_df.empty:
        clean_res = clean_expenses_with_report(raw_df, drop_duplicates=False)
        cleaned_df = clean_res.cleaned_df
        clean_report = clean_res.report
    else:
        cleaned_df = pd.DataFrame()
        clean_report = None

    trie = VendorTrie()
    for v in db.list_vendors():
        trie.insert(v.name)

    ranked: list[VendorSpend] = top_n_vendors(details, n=5) if details else []
    duplicates: list[DuplicateMatch] = (
        DuplicateDetector.find_duplicates_in_records(details) if details else []
    )

    return {
        "details": details,
        "cleaned_df": cleaned_df,
        "clean_report": clean_report,
        "trie": trie,
        "top_vendors": ranked,
        "duplicates": duplicates,
    }


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale or BGR numpy image to RGB for Streamlit display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _render_upload_tab(db: DatabaseManager, trie: VendorTrie) -> None:
    """Render Tab 1: Receipt Upload, Extraction, and Editable Persistence."""
    st.subheader("Upload & Extract Receipt / Invoice")
    col_opt1, col_opt2 = st.columns([2, 1])
    with col_opt1:
        uploaded = st.file_uploader(
            "Choose a receipt or invoice image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        )
    with col_opt2:
        stage = st.selectbox("OCR Preprocessing Stage", ["deskewed", "thresholded"], index=0)

    with st.expander("Scan with Mobile Camera"):
        cam_photo = st.camera_input("Take a photo of your receipt")
        if cam_photo is not None:
            uploaded = cam_photo

    sample_paths = sorted(IMAGES_DIR.glob("*.png")) if IMAGES_DIR.is_dir() else []
    if sample_paths:
        s_col1, s_col2 = st.columns([3, 1])
        with s_col1:
            selected_sample = st.selectbox(
                "Or try a built-in sample receipt (runs live OpenCV + Tesseract OCR)",
                options=sample_paths,
                format_func=lambda p: p.name,
            )
        with s_col2:
            st.write("")
            st.write("")
            run_sample = st.button("Analyze Sample", use_container_width=True)
        if run_sample and selected_sample is not None:
            sample_token = f"sample:{selected_sample.name}:{stage}"
            try:
                analysis = analyze_uploaded_bytes(
                    selected_sample.read_bytes(),
                    filename=selected_sample.name,
                    preprocess_stage=stage,
                )
                st.session_state["last_analysis"] = analysis
                st.session_state["last_file_token"] = sample_token
            except Exception as exc:
                st.error(f"Failed to process sample receipt: {exc}")
                return

    if uploaded is not None:
        file_token = f"{uploaded.name}:{uploaded.size}:{stage}"
        if st.session_state.get("last_file_token") != file_token:
            try:
                analysis = analyze_uploaded_bytes(
                    uploaded.getvalue(),
                    filename=uploaded.name,
                    preprocess_stage=stage,
                )
                st.session_state["last_analysis"] = analysis
                st.session_state["last_file_token"] = file_token
            except Exception as exc:
                st.error(f"Failed to process receipt: {exc}")
                return

    analysis: UploadedReceiptAnalysis | None = st.session_state.get("last_analysis")
    if analysis is None:
        st.info("Upload a receipt image above to run OpenCV preprocessing, Tesseract OCR, NLTK extraction, and ML classification.")
        return

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.caption("Original Image")
        st.image(_bgr_to_rgb(analysis.bgr_image), use_container_width=True)
    with img_col2:
        prep_img = (
            analysis.preprocess_result.thresholded
            if stage == "thresholded"
            else analysis.preprocess_result.deskewed
        )
        st.caption(
            f"Preprocessed ({stage}, skew={analysis.preprocess_result.skew_angle:.2f} deg, "
            f"perspective={analysis.preprocess_result.perspective_applied})"
        )
        st.image(_bgr_to_rgb(prep_img), use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("OCR Confidence", f"{analysis.ocr_result.confidence:.1f}%")
    m2.metric("Predicted Category", analysis.predicted_category.title())
    if analysis.ml_prediction is not None:
        m3.metric("ML Confidence", f"{analysis.ml_prediction.confidence * 100:.1f}%")
    else:
        m3.metric("Classifier", "Rule-based")

    with st.expander("Raw OCR Text"):
        st.text(analysis.ocr_result.text)

    st.markdown("### Review & Edit Extracted Fields")
    vendor_prefix = st.text_input(
        "Vendor Autocomplete Hint (Trie lookup)",
        value="",
        placeholder="Type prefix e.g. 'Sta' or 'Del'...",
    )
    if vendor_prefix.strip():
        suggestions = trie.autocomplete(vendor_prefix, limit=5)
        st.caption(f"Suggestions: {', '.join(suggestions) if suggestions else 'No existing matches'}")

    ext = analysis.extracted
    categories = [name for name, _ in DEFAULT_CATEGORIES]
    cat_idx = categories.index(analysis.predicted_category) if analysis.predicted_category in categories else 4

    with st.form("edit_invoice_form"):
        f1, f2, f3 = st.columns(3)
        vendor_val = f1.text_input("Vendor", value=ext.vendor or "")
        category_val = f2.selectbox("Category", options=categories, index=cat_idx)
        date_val = f3.text_input("Invoice Date (YYYY-MM-DD)", value=ext.invoice_date or date.today().isoformat())

        f4, f5, f6, f7 = st.columns(4)
        inv_num_val = f4.text_input("Invoice Number", value=ext.invoice_number or "")
        subtotal_val = f5.number_input("Subtotal", min_value=0.0, value=float(ext.subtotal or 0.0), step=0.01)
        tax_val = f6.number_input("Tax", min_value=0.0, value=float(ext.tax or 0.0), step=0.01)
        total_val = f7.number_input("Total", min_value=0.0, value=float(ext.total or 0.0), step=0.01)

        detected_curr = (ext.currency or DEFAULT_CURRENCY).upper()
        curr_options = list(SUPPORTED_CURRENCIES)
        if detected_curr not in curr_options:
            curr_options.append(detected_curr)
        currency_val = st.selectbox(
            "Currency",
            options=curr_options,
            index=curr_options.index(detected_curr),
        )
        notes_val = st.text_input("Notes", value="")

        items_seed = [
            {
                "description": it.description,
                "quantity": it.quantity,
                "unit_price": it.unit_price,
                "line_total": it.line_total,
            }
            for it in ext.items
        ] or [{"description": "", "quantity": 1.0, "unit_price": 0.0, "line_total": 0.0}]
        edited_items_df = st.data_editor(pd.DataFrame(items_seed), num_rows="dynamic", use_container_width=True)

        submitted = st.form_submit_button("Save Invoice to SQLite")
        if submitted:
            try:
                saved_id, is_dup = save_edited_invoice(
                    db=db,
                    vendor_name=vendor_val,
                    category_name=category_val,
                    invoice_date=date_val,
                    total=float(total_val),
                    invoice_number=inv_num_val or None,
                    subtotal=float(subtotal_val) if subtotal_val > 0 else None,
                    tax=float(tax_val),
                    currency=currency_val,
                    raw_text=analysis.ocr_result.text,
                    ocr_confidence=analysis.ocr_result.confidence,
                    notes=notes_val or None,
                    items=edited_items_df.to_dict(orient="records"),
                )
                if is_dup:
                    st.warning(f"Saved Invoice #{saved_id}, though a matching (vendor, date, total) duplicate already existed.")
                else:
                    st.success(f"Saved Invoice #{saved_id} to SQLite.")
            except (ValueError, DatabaseError) as exc:
                st.error(f"Validation/DB error: {exc}")


def _render_analytics_tab(
    snapshot: dict[str, Any],
    display_currency: str = "INR",
    usd_to_inr: float = DEFAULT_USD_TO_INR,
    live_anomaly_count: int | None = None,
) -> None:
    """Render Tab 2: Interactive Filters, KPIs, Altair Charts, and Exportable Table."""
    st.subheader("Interactive Expense Analytics")
    details: list[dict[str, Any]] = snapshot["details"]
    cleaned_df: pd.DataFrame = snapshot["cleaned_df"]
    if not details or cleaned_df.empty:
        st.info("No invoices in SQLite yet. Process images or upload a receipt first.")
        return

    symbol = "₹" if display_currency == "INR" else "$"
    scale = usd_to_inr if display_currency == "INR" else 1.0

    work_df = pd.DataFrame(details).copy()
    work_df["parsed_date"] = pd.to_datetime(work_df["invoice_date"], errors="coerce").dt.date
    work_df["display_total"] = (work_df["total"].astype(float) * scale).round(2)
    work_df["is_anomaly_bool"] = work_df.get("is_anomaly", 0).astype(bool)

    valid_dates = [d for d in work_df["parsed_date"].dropna().tolist()]
    min_d = min(valid_dates) if valid_dates else date.today()
    max_d = max(valid_dates) if valid_dates else date.today()

    all_cats = sorted(work_df["category_name"].dropna().astype(str).unique().tolist())
    all_vendors = sorted(work_df["vendor_name"].dropna().astype(str).unique().tolist())

    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns([1.4, 1.4, 1.6, 0.8])
        date_range = f1.date_input(
            "Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
        selected_cats = f2.multiselect("Categories", options=all_cats, default=all_cats)
        selected_vendors = f3.multiselect(
            "Vendors (leave empty for all)",
            options=all_vendors,
            default=[],
        )
        only_anomalies = f4.checkbox("Anomalies Only", value=False)

    filtered = work_df.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
        filtered = filtered[
            (filtered["parsed_date"] >= start_d) & (filtered["parsed_date"] <= end_d)
        ]
    elif not isinstance(date_range, tuple):
        filtered = filtered[filtered["parsed_date"] == date_range]

    if selected_cats:
        filtered = filtered[filtered["category_name"].isin(selected_cats)]
    else:
        filtered = filtered.iloc[0:0]

    if selected_vendors:
        filtered = filtered[filtered["vendor_name"].isin(selected_vendors)]

    if only_anomalies:
        filtered = filtered[filtered["is_anomaly_bool"]]

    if filtered.empty:
        st.warning("No invoices match the current filter selection.")
        return

    total_spend = float(filtered["total"].sum())
    avg_spend = float(filtered["total"].mean())
    persisted_anomalies = int(filtered["is_anomaly_bool"].sum())
    anomaly_count = (
        live_anomaly_count
        if (persisted_anomalies == 0 and live_anomaly_count is not None and len(filtered) == len(work_df))
        else persisted_anomalies
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Spend", _format_money(total_spend, display_currency, usd_to_inr))
    k2.metric("Invoices", str(len(filtered)))
    k3.metric("Average Invoice", _format_money(avg_spend, display_currency, usd_to_inr))
    k4.metric("Flagged Anomalies", str(anomaly_count))

    x_palette = ["#116949", "#C89B3C", "#2EAD7B", "#2B3642", "#6E8F7E"]
    cat_agg = (
        filtered.groupby("category_name", as_index=False)
        .agg(spend=("display_total", "sum"), invoices=("invoice_id", "count"))
        .sort_values("spend", ascending=False)
    )
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown(f"**Spend by Category ({symbol})**")
            cat_bar = (
                alt.Chart(cat_agg)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("spend:Q", title=f"Total Spend ({symbol})"),
                    y=alt.Y("category_name:N", sort="-x", title="Category"),
                    color=alt.Color(
                        "category_name:N",
                        scale=alt.Scale(range=x_palette),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("category_name:N", title="Category"),
                        alt.Tooltip("spend:Q", title=f"Spend ({symbol})", format=",.2f"),
                        alt.Tooltip("invoices:Q", title="Invoices"),
                    ],
                )
                .properties(height=280, background="transparent")
            )
            st.altair_chart(cat_bar, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown("**Category Share**")
            cat_donut = (
                alt.Chart(cat_agg)
                .mark_arc(innerRadius=56, outerRadius=108)
                .encode(
                    theta=alt.Theta("spend:Q"),
                    color=alt.Color(
                        "category_name:N",
                        scale=alt.Scale(range=x_palette),
                        title="Category",
                    ),
                    tooltip=[
                        alt.Tooltip("category_name:N", title="Category"),
                        alt.Tooltip("spend:Q", title=f"Spend ({symbol})", format=",.2f"),
                        alt.Tooltip("invoices:Q", title="Invoices"),
                    ],
                )
                .properties(height=280, background="transparent")
            )
            st.altair_chart(cat_donut, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.markdown(f"**Spend Over Time ({symbol})**")
            time_agg = (
                filtered.assign(date_str=filtered["invoice_date"].astype(str))
                .groupby("date_str", as_index=False)
                .agg(spend=("display_total", "sum"), invoices=("invoice_id", "count"))
                .sort_values("date_str")
            )
            trend_chart = (
                alt.Chart(time_agg)
                .mark_area(
                    line={"color": "#116949", "strokeWidth": 2.3},
                    color="#2EAD7B",
                    opacity=0.26,
                    point={"color": "#C89B3C", "size": 52},
                )
                .encode(
                    x=alt.X("date_str:T", title="Invoice Date"),
                    y=alt.Y("spend:Q", title=f"Spend ({symbol})"),
                    tooltip=[
                        alt.Tooltip("date_str:T", title="Date"),
                        alt.Tooltip("spend:Q", title=f"Spend ({symbol})", format=",.2f"),
                        alt.Tooltip("invoices:Q", title="Invoices"),
                    ],
                )
                .properties(height=280, background="transparent")
            )
            st.altair_chart(trend_chart, use_container_width=True)

    with c4:
        with st.container(border=True):
            st.markdown(f"**Top {EDA_TOP_VENDORS_N} Vendors ({symbol})**")
            vend_agg = (
                filtered.groupby("vendor_name", as_index=False)
                .agg(spend=("display_total", "sum"), invoices=("invoice_id", "count"))
                .sort_values("spend", ascending=False)
                .head(EDA_TOP_VENDORS_N)
            )
            vend_chart = (
                alt.Chart(vend_agg)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#116949")
                .encode(
                    x=alt.X("spend:Q", title=f"Spend ({symbol})"),
                    y=alt.Y("vendor_name:N", sort="-x", title="Vendor"),
                    tooltip=[
                        alt.Tooltip("vendor_name:N", title="Vendor"),
                        alt.Tooltip("spend:Q", title=f"Spend ({symbol})", format=",.2f"),
                        alt.Tooltip("invoices:Q", title="Invoices"),
                    ],
                )
                .properties(height=280, background="transparent")
            )
            st.altair_chart(vend_chart, use_container_width=True)

    st.markdown("### Filtered Invoices")
    display_cols = [
        "invoice_id", "invoice_date", "vendor_name", "category_name",
        "display_total", "currency", "ocr_confidence", "is_anomaly_bool", "anomaly_reason",
    ]
    df_view = filtered[[c for c in display_cols if c in filtered.columns]].rename(
        columns={"display_total": f"total ({symbol})", "is_anomaly_bool": "is_anomaly"}
    )
    st.dataframe(df_view, use_container_width=True)
    st.download_button(
        label="Download Filtered CSV",
        data=df_view.to_csv(index=False).encode("utf-8"),
        file_name="filtered_expenses.csv",
        mime="text/csv",
    )


def _render_anomalies_tab(
    db: DatabaseManager,
    snapshot: dict[str, Any],
    display_currency: str = "USD",
    usd_to_inr: float = DEFAULT_USD_TO_INR,
) -> None:
    """Render Tab 3: SciPy Anomaly Detection, Hypothesis Test, and Duplicate Check."""
    st.subheader("SciPy Anomaly Detection & Duplicate Inspection")
    col1, col2, col3 = st.columns(3)
    z_thr = col1.slider("Z-score Threshold", 1.5, 4.0, float(ANOMALY_ZSCORE_THRESHOLD), 0.1)
    iqr_mult = col2.slider("IQR Multiplier", 1.0, 3.0, float(ANOMALY_IQR_MULTIPLIER), 0.1)
    test_type = col3.selectbox("Category Hypothesis Test", ["kruskal", "anova"], index=0)

    report: AnomalyReport = run_anomaly_detection(
        db,
        zscore_threshold=z_thr,
        iqr_multiplier=iqr_mult,
        hypothesis_test=test_type,
        alpha=ANOMALY_HYPOTHESIS_ALPHA,
    )

    if st.button("Persist Anomaly Flags to SQLite"):
        flagged, cleared = persist_anomalies(db, report)
        st.success(f"Updated SQLite: {flagged} flagged, {cleared} cleared.")

    if report.category_test is not None:
        ct = report.category_test
        st.info(f"**Hypothesis Test:** {ct.summary}")

    symbol = "₹" if display_currency == "INR" else "$"
    if report.anomalies:
        anom_rows = [
            {
                "Invoice ID": a.invoice_id,
                "Vendor": a.vendor_name,
                "Category": a.category_name,
                "Date": a.invoice_date,
                f"Total ({symbol})": round(_convert_amount(a.total, display_currency, usd_to_inr), 2),
                "Reasons": a.reason_text,
            }
            for a in report.anomalies
        ]
        st.dataframe(pd.DataFrame(anom_rows), use_container_width=True)
    else:
        st.success("No statistical anomalies detected under current thresholds.")

    st.markdown("### Duplicate Invoice Check (HashMap: Vendor + Date + Total)")
    duplicates: list[DuplicateMatch] = snapshot["duplicates"]
    if duplicates:
        dup_rows = [
            {
                "Vendor": m.key.vendor_norm.title(),
                "Date": m.key.invoice_date,
                f"Total ({symbol})": round(
                    _convert_amount(m.key.total_cents / 100.0, display_currency, usd_to_inr), 2
                ),
                "Occurrences": m.count,
            }
            for m in duplicates
        ]
        st.dataframe(pd.DataFrame(dup_rows), use_container_width=True)
    else:
        st.caption("No duplicate invoices detected in SQLite.")


def _localize_bot_currency(text: str, display_currency: str, usd_to_inr: float) -> str:
    """Convert $-formatted amounts in chatbot responses to INR (₹) when INR is selected."""
    if display_currency != "INR":
        return text
    import re

    def _repl(match: re.Match[str]) -> str:
        val = float(match.group(1).replace(",", ""))
        return _format_money(val, "INR", usd_to_inr)

    return re.sub(r"\$([0-9][0-9,]*(?:\.[0-9]{1,2})?)", _repl, text)


def _render_chatbot_tab(
    db: DatabaseManager,
    display_currency: str = "INR",
    usd_to_inr: float = DEFAULT_USD_TO_INR,
) -> None:
    """Render Tab 4: NLTK Expense Intelligence Chatbot."""
    st.subheader("Ask Questions About Your Expenses")
    bot = ExpenseChatbot(db=db)

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    presets = [
        "How much did I spend on travel in October?",
        "Top 5 vendors",
        "Show suspicious invoices",
        "Monthly spending summary",
    ]
    selected_prompt: str | None = None
    row1 = st.columns(2)
    row2 = st.columns(2)
    chip_slots = [row1[0], row1[1], row2[0], row2[1]]
    for idx, label in enumerate(presets):
        if chip_slots[idx].button(label, use_container_width=True):
            selected_prompt = label

    user_prompt = st.chat_input("Ask about spending, categories, vendors, or anomalies...")
    prompt = selected_prompt or user_prompt

    if prompt:
        resp = bot.ask(prompt)
        formatted_answer = _localize_bot_currency(resp.answer, display_currency, usd_to_inr)
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        st.session_state["chat_history"].append(
            {"role": "assistant", "content": f"**[{resp.intent}]** {formatted_answer}"}
        )

    assets_dir = Path(__file__).resolve().parent / "assets"
    user_avatar = assets_dir / "user_avatar.png"
    bot_avatar = assets_dir / "logo.png"

    for msg in st.session_state["chat_history"]:
        avatar_arg: str | None = None
        if msg["role"] == "user" and user_avatar.is_file():
            avatar_arg = str(user_avatar)
        elif msg["role"] == "assistant" and bot_avatar.is_file():
            avatar_arg = str(bot_avatar)
        with st.chat_message(msg["role"], avatar=avatar_arg):
            st.markdown(msg["content"])


def _get_logo_data_uri() -> str | None:
    """Return base64 data URI for assets/logo.png if present."""
    logo_path = Path(__file__).resolve().parent / "assets" / "logo.png"
    if not logo_path.is_file():
        return None
    encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _inject_editorial_theme(
    invoice_count: int = 0,
    display_currency: str = "INR",
    username: str | None = None,
) -> None:
    """Apply Emerald Green & Metallic Gold palette and title matching the custom logo."""
    curr_label = "INR (₹)" if display_currency == "INR" else "USD ($)"
    status_pill = (
        f"@{username} &bull; {invoice_count} Invoices"
        if username
        else "Private Per-User Workspace"
    )
    logo_uri = _get_logo_data_uri()
    logo_html = (
        f'<img src="{logo_uri}" class="x-logo-img" alt="Invoice & Expense Intelligence Logo" />'
        if logo_uri
        else '<div class="x-logo">₹</div>'
    )
    st.markdown(
        f"""
        <style>
        /* Emerald & Gold Canvas & Spacing */
        .block-container {{
            padding-top: 4.25rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }}
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        section[data-testid="stSidebar"] {{
            background-color: #EBF3EF;
            border-right: 1px solid #D4E2DB;
        }}

        /* Top App Bar */
        .x-topbar {{
            background: #FFFFFF;
            border: 1px solid #D4E2DB;
            border-radius: 16px;
            padding: 0.9rem 1.35rem;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            box-shadow: 0 2px 8px rgba(17, 105, 73, 0.05);
        }}
        .x-brand {{
            display: flex;
            align-items: center;
            gap: 0.95rem;
        }}
        .x-logo-img {{
            width: 52px;
            height: 52px;
            border-radius: 12px;
            border: 1px solid #D4E2DB;
            background: #FFFFFF;
            object-fit: contain;
            padding: 3px;
            flex-shrink: 0;
        }}
        .x-logo {{
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: linear-gradient(135deg, #116949 0%, #C89B3C 100%);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
            font-weight: 800;
            flex-shrink: 0;
        }}
        .x-title-row {{
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }}
        .x-title {{
            color: #2B3642;
            font-size: 1.32rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .x-title-amp {{
            color: #C89B3C;
        }}
        .x-title-sub {{
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.28em;
            text-transform: uppercase;
            background: linear-gradient(90deg, #116949 0%, #4E8A58 55%, #C89B3C 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-top: 0.12rem;
        }}
        .x-verified {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 18px;
            height: 18px;
            border-radius: 9999px;
            background: #116949;
            color: #FFFFFF;
            font-size: 0.7rem;
            font-weight: 800;
        }}
        .x-subtitle {{
            color: #5C6F66;
            font-size: 0.78rem;
            margin: 0.22rem 0 0 0;
        }}
        .x-status-group {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}
        .x-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #E6F4EE;
            color: #116949;
            border: 1px solid #B8D9CA;
            border-radius: 9999px;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.3rem 0.8rem;
            white-space: nowrap;
        }}
        .x-pill-neutral {{
            background: #FDF8EC;
            color: #9A7422;
            border: 1px solid #EAD8A8;
        }}

        /* Horizontal Tab Bar */
        div[data-testid="stTabs"] div[role="tablist"] {{
            background: #FFFFFF;
            border: 1px solid #D4E2DB;
            border-radius: 12px;
            gap: 0;
            margin-bottom: 1rem;
            overflow: hidden;
        }}
        div[data-testid="stTabs"] [role="tab"],
        button[data-baseweb="tab"] {{
            flex: 1 1 0;
            justify-content: center;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.7rem 1rem !important;
            color: #5C6F66 !important;
            border: none !important;
            background: transparent !important;
            border-radius: 0 !important;
            transition: background 0.15s ease, color 0.15s ease;
        }}
        div[data-testid="stTabs"] [role="tab"]:hover,
        button[data-baseweb="tab"]:hover {{
            background: #EEF6F2 !important;
            color: #2B3642 !important;
        }}
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #116949 !important;
            background: #F5F9F7 !important;
            font-weight: 700 !important;
            box-shadow: inset 0 -3px 0 #116949 !important;
        }}

        /* KPI Cards */
        div[data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid #D4E2DB;
            border-radius: 16px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 2px 6px rgba(17, 105, 73, 0.04);
        }}
        div[data-testid="stMetric"] label {{
            color: #5C6F66;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        div[data-testid="stMetricValue"] {{
            color: #2B3642;
            font-size: clamp(1.05rem, 1.4vw, 1.45rem);
            font-weight: 800;
        }}

        /* Card Containers & Pill Buttons */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: #FFFFFF;
            border-color: #D4E2DB !important;
            border-radius: 16px !important;
            box-shadow: 0 2px 6px rgba(17, 105, 73, 0.04);
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 9999px;
            border: 1px solid #B8D9CA;
            font-weight: 600;
            background-color: #E6F4EE;
            color: #116949;
            padding: 0.45rem 1.15rem;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            background-color: #116949;
            border-color: #116949;
            color: #FFFFFF;
        }}
        div[data-testid="stChatMessage"] {{
            background: #FFFFFF;
            border: 1px solid #D4E2DB;
            border-radius: 14px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.65rem;
        }}
        div[data-testid="stChatMessageAvatarAssistant"],
        div[data-testid="stChatMessageAvatarUser"] {{
            background: #FFFFFF !important;
            border: 1px solid #D4E2DB;
            border-radius: 10px !important;
            padding: 2px;
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 3.75rem;
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }}
            .x-topbar {{
                flex-direction: column;
                align-items: flex-start;
                padding: 0.8rem 1rem;
            }}
            div[data-testid="stTabs"] div[role="tablist"] {{
                flex-wrap: wrap;
            }}
            div[data-testid="stTabs"] [role="tab"],
            button[data-baseweb="tab"] {{
                flex: 1 1 48% !important;
                font-size: 0.82rem !important;
                padding: 0.55rem 0.5rem !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    if username is None:
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] { display: none !important; }
            button[data-testid="stSidebarCollapseButton"] { display: none !important; }
            .x-auth-brand {
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                text-align: center;
                padding: 2.5rem 1.5rem;
            }
            .x-auth-logo-wrap {
                background: #FFFFFF;
                border: 1px solid #D4E2DB;
                border-radius: 32px;
                padding: 1.5rem;
                box-shadow: 0 12px 32px rgba(17, 105, 73, 0.08);
                margin-bottom: 1.5rem;
            }
            .x-auth-logo {
                width: 150px;
                height: 150px;
                object-fit: contain;
                display: block;
            }
            .x-auth-hero-title {
                color: #2B3642;
                font-size: 2.35rem;
                font-weight: 900;
                letter-spacing: -0.03em;
                line-height: 1.1;
                margin: 0 0 0.4rem 0;
            }
            .x-auth-hero-sub {
                color: #5C6F66;
                font-size: 1.05rem;
                font-weight: 500;
                margin: 0 0 1.25rem 0;
            }
            @media (max-width: 768px) {
                .x-auth-brand { padding: 1rem 0.5rem; }
                .x-auth-logo { width: 96px; height: 96px; }
                .x-auth-hero-title { font-size: 1.65rem; }
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="x-topbar">
                <div class="x-brand">
                    {logo_html}
                    <div>
                        <div class="x-title-row">
                            <div class="x-title">Invoice <span class="x-title-amp">&amp;</span> Expense</div>
                            <span class="x-verified">✓</span>
                        </div>
                        <div class="x-title-sub">INTELLIGENCE</div>
                        <div class="x-subtitle">
                            Receipt OCR &bull; ML Categorization &bull; SciPy Anomaly Auditing
                        </div>
                    </div>
                </div>
                <div class="x-status-group">
                    <span class="x-pill">● {status_pill}</span>
                    <span class="x-pill x-pill-neutral">{curr_label}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _clear_user_session_cache() -> None:
    """Reset transient receipt/chat state on account login or logout."""
    for key in ("chat_history", "last_analysis", "last_file_token"):
        st.session_state.pop(key, None)


def _render_auth_screen(auth: AuthManager) -> None:
    """Render X-style 2-column split Sign In / Create Account screen."""
    logo_uri = _get_logo_data_uri()
    logo_img = (
        f'<div class="x-auth-logo-wrap"><img src="{logo_uri}" class="x-auth-logo" alt="Logo" /></div>'
        if logo_uri
        else ""
    )

    left_col, right_col = st.columns([1.05, 1.0], gap="large")
    with left_col:
        st.markdown(
            f"""
            <div class="x-auth-brand">
                {logo_img}
                <div class="x-title" style="font-size: 1.7rem;">
                    Invoice <span class="x-title-amp">&amp;</span> Expense
                </div>
                <div class="x-title-sub" style="font-size: 0.92rem; margin-top: 0.25rem;">
                    INTELLIGENCE
                </div>
                <p class="x-subtitle" style="margin-top: 0.75rem; font-size: 0.9rem;">
                    Smart Receipt OCR &bull; Expense Analytics &bull; Anomaly Alerts &bull; AI Assistant
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown(
            """
            <h1 class="x-auth-hero-title">Track every rupee.</h1>
            <p class="x-auth-hero-sub">Sign in or create your private ledger today.</p>
            """,
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            login_tab, signup_tab = st.tabs(["Sign In", "Create Account"])

            with login_tab:
                with st.form("login_form"):
                    u_in = st.text_input("Username", placeholder="e.g. user1")
                    p_in = st.text_input("Password", type="password", placeholder="Enter password")
                    login_btn = st.form_submit_button("Sign In", use_container_width=True)
                    if login_btn:
                        try:
                            authed_user = auth.authenticate_user(u_in, p_in)
                            _clear_user_session_cache()
                            st.session_state["auth_user"] = authed_user
                            st.rerun()
                        except AuthError as exc:
                            st.error(str(exc))

            with signup_tab:
                with st.form("signup_form"):
                    new_u = st.text_input("Choose Username", placeholder="e.g. user1 (3-32 chars)")
                    new_p = st.text_input("Create Password", type="password", placeholder="At least 4 characters")
                    new_p2 = st.text_input("Confirm Password", type="password")
                    seed_demo = st.checkbox("Start with 22 sample demo receipts", value=False)
                    reg_btn = st.form_submit_button("Create Account", use_container_width=True)
                    if reg_btn:
                        if new_p != new_p2:
                            st.error("Passwords do not match.")
                        else:
                            try:
                                created_user = auth.register_user(new_u, new_p)
                                user_db_file = auth_mod.get_user_db_path(created_user)
                                user_db = get_db_manager(user_db_file)
                                if seed_demo:
                                    seed_demo_database(user_db)
                                _clear_user_session_cache()
                                st.session_state["auth_user"] = created_user
                                st.success(f"Account '{created_user}' created!")
                                st.rerun()
                            except AuthError as exc:
                                st.error(str(exc))

        st.caption("Private per-user SQLite workspace — User 1 can only access User 1's data.")


def _render_sidebar(
    db: DatabaseManager,
    snapshot: dict[str, Any],
    user_db_path: Path,
    username: str,
) -> tuple[str, float, int]:
    """Render sidebar account info, KPIs, currency selector, and user DB controls."""
    with st.sidebar:
        st.markdown(f"### Signed in as `@{username}`")
        if st.button("Log Out", use_container_width=True):
            _clear_user_session_cache()
            st.session_state.pop("auth_user", None)
            st.rerun()
        st.divider()

        st.header("System Controls")
        currency_choice = st.radio(
            "Display Currency",
            options=["INR (₹)", "USD ($)"],
            index=0,
            horizontal=True,
        )
        display_currency = "INR" if currency_choice.startswith("INR") else "USD"
        usd_to_inr = DEFAULT_USD_TO_INR
        if display_currency == "INR":
            usd_to_inr = st.number_input(
                "USD → INR Rate",
                min_value=1.0,
                max_value=500.0,
                value=DEFAULT_USD_TO_INR,
                step=0.5,
            )

        df: pd.DataFrame = snapshot["cleaned_df"]
        anomaly_count = (
            run_anomaly_detection(
                db,
                zscore_threshold=ANOMALY_ZSCORE_THRESHOLD,
                iqr_multiplier=ANOMALY_IQR_MULTIPLIER,
                alpha=ANOMALY_HYPOTHESIS_ALPHA,
            ).total_anomalies
            if not df.empty
            else 0
        )

        total_spend = float(df["total"].sum()) if not df.empty else 0.0
        st.metric("Your Invoices", len(df))
        st.metric("Your Total Spend", _format_money(total_spend, display_currency, usd_to_inr))
        st.metric("Flagged Anomalies", anomaly_count)

        st.divider()
        st.subheader("Your Ledger Data")
        if st.button("Load 22 Sample Receipts", use_container_width=True):
            db.close()
            if user_db_path.exists():
                user_db_path.unlink()
            fresh_db = get_db_manager(user_db_path)
            count = seed_demo_database(fresh_db)
            st.success(f"Loaded {count} sample receipts into @{username}.")
            st.rerun()

        if st.button("Clear My Data", use_container_width=True):
            db.close()
            if user_db_path.exists():
                user_db_path.unlink()
            get_db_manager(user_db_path)
            st.info(f"Cleared @{username}'s database.")
            st.rerun()

        st.divider()
        st.caption(
            f"Isolated Ledger: @{username} | OpenCV + Tesseract + NLTK + ML + SciPy + SQLite"
        )
    return display_currency, float(usd_to_inr), anomaly_count


def main() -> None:
    """Run the Streamlit Smart Invoice & Expense Intelligence dashboard."""
    logo_file = Path(__file__).resolve().parent / "assets" / "logo.png"
    st.set_page_config(
        page_title="Invoice & Expense Intelligence",
        page_icon=str(logo_file) if logo_file.is_file() else "🧾",
        layout="wide",
    )
    _ensure_nltk_resources()
    ensure_directories()

    auth = AuthManager(db_path=auth_mod.AUTH_DB_PATH)
    current_user: str | None = st.session_state.get("auth_user")

    if not current_user:
        _inject_editorial_theme(invoice_count=0, display_currency="INR", username=None)
        _render_auth_screen(auth)
        return

    user_db_path = auth_mod.get_user_db_path(current_user)
    db = get_db_manager(user_db_path)
    snapshot = load_dashboard_snapshot(db)
    display_currency, usd_to_inr, live_anomaly_count = _render_sidebar(
        db,
        snapshot,
        user_db_path=user_db_path,
        username=current_user,
    )
    _inject_editorial_theme(
        invoice_count=len(snapshot["cleaned_df"]),
        display_currency=display_currency,
        username=current_user,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Receipt Upload & Extract",
        "EDA & Charts",
        "Anomalies & Duplicates",
        "Chatbot",
    ])
    with tab1:
        _render_upload_tab(db, snapshot["trie"])
    with tab2:
        _render_analytics_tab(
            snapshot,
            display_currency=display_currency,
            usd_to_inr=usd_to_inr,
            live_anomaly_count=live_anomaly_count,
        )
    with tab3:
        _render_anomalies_tab(db, snapshot, display_currency=display_currency, usd_to_inr=usd_to_inr)
    with tab4:
        _render_chatbot_tab(db, display_currency=display_currency, usd_to_inr=usd_to_inr)


if __name__ == "__main__":
    main()
