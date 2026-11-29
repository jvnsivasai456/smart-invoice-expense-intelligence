"""Training and cross-validated evaluation for the ML expense classifier.

Builds a balanced synthetic expense dataset (kept strictly disjoint from the
ground-truth evaluation receipts in ``data/labels/``), trains a scikit-learn
``Pipeline(TfidfVectorizer, LogisticRegression)`` using ``StratifiedKFold`` and
``GridSearchCV``, logs per-class precision/recall/F1 and confusion matrix
metrics, benchmarks generalization on ``data/labels/``, and persists the fitted
model bundle via ``joblib``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import (
    LABELS_DIR,
    ML_CATEGORIES,
    ML_CV_FOLDS,
    ML_MODEL_PATH,
    ML_RANDOM_STATE,
    ML_SYNTHETIC_SAMPLES_PER_CLASS,
    get_logger,
)
from ml.predict import compose_expense_text
from nlp.extract import extract_invoice_fields

logger = get_logger(__name__)

# Disjoint synthetic catalogs (intentionally excluding the 22 vendors in data/labels/).
_SYNTHETIC_CATALOG: dict[str, dict[str, Any]] = {
    "food": {
        "vendors": [
            "PEETS COFFEE",
            "DUNKIN DONUTS",
            "SWEETGREEN",
            "TRADER JOES",
            "PRET A MANGER",
            "SHAKE SHACK",
            "CORNER BAKERY CAFE",
            "PHILZ COFFEE",
            "SUBWAY SANDWICHES",
            "NOODLES AND COMPANY",
            "SAFEWAY GROCERY",
            "KROGER MARKET",
            "OLIVE GARDEN BISTRO",
            "TACO CANTINA",
            "MENDOCINO FARMS",
            "BISTRO EXPRESS",
        ],
        "items": [
            "Iced Oat Latte",
            "Pour Over Espresso",
            "Cappuccino Grande",
            "Almond Croissant",
            "Blueberry Muffin",
            "Artisan Bagel",
            "Harvest Chicken Salad",
            "Quinoa Grain Bowl",
            "Steak Burrito Bowl",
            "Tortilla Chips Salsa",
            "Turkey Club Sandwich",
            "Roasted Tomato Soup",
            "Fresh Organic Produce",
            "Sparkling Mineral Water",
            "Artisan Sourdough Bread",
            "Team Lunch Catering",
            "Breakfast Pastry Box",
            "Grilled Veggie Wrap",
            "Pasta Lunch Entree",
            "Cold Brew Coffee",
        ],
        "notes": [
            "client coffee meeting",
            "team lunch meal",
            "grocery snacks for breakroom",
            "breakfast pastry and espresso",
            "dinner takeout order",
            "cafe dining receipt",
        ],
    },
    "travel": {
        "vendors": [
            "LYFT RIDE",
            "SOUTHWEST AIRLINES",
            "UNITED AIRLINES",
            "HILTON GARDEN INN",
            "HYATT REGENCY",
            "HERTZ CAR RENTAL",
            "AVIS RENT A CAR",
            "CHEVRON GAS",
            "EXXON MOBIL",
            "YELLOW CAB TAXI",
            "CALTRAIN TRANSIT",
            "EUROSTAR RAIL",
            "AIRPORT PARKING GARAGE",
            "ENTERPRISE RENTALS",
            "ALASKA AIRLINES",
            "SHERATON HOTEL",
        ],
        "items": [
            "Roundtrip Economy Flight",
            "One Way Airfare Ticket",
            "Checked Luggage Fee",
            "Boarding Pass Upgrade",
            "Deluxe Hotel Room Night",
            "Executive Lodging Stay",
            "Airport Valet Parking",
            "Terminal Shuttle Ride",
            "Downtown Rideshare Trip",
            "Midsize Rental Car",
            "Regular Unleaded Gasoline",
            "Highway Diesel Fuel",
            "Expressway Toll Charge",
            "Commuter Rail Pass",
            "Reserved Train Seat",
            "Garage Overnight Parking",
        ],
        "notes": [
            "business trip flight and hotel",
            "airport taxi transfer",
            "fuel pump fill up",
            "conference lodging stay",
            "rail commute ticket",
            "rental vehicle travel expense",
        ],
    },
    "office": {
        "vendors": [
            "CDW WORKSPACE",
            "QUILL SUPPLIES",
            "MICROSOFT STORE",
            "LOGITECH DIRECT",
            "APPLE BUSINESS",
            "NEWEGG BUSINESS",
            "MUJI STATIONERY",
            "B&H WORKPLACE",
            "HP SUPPLIES DIRECT",
            "SLACK TECHNOLOGIES",
            "ZOOM VIDEO COMMS",
            "NOTION LABS",
            "DELL WORKPLACE",
            "VISTAPRINT BUSINESS",
            "BROTHER DIRECT",
            "CONTAINER WORKSPACE",
        ],
        "items": [
            "Multipurpose Copy Paper",
            "Black Gel Pen Pack",
            "Heavy Duty Binder Clips",
            "Black Laser Toner Cartridge",
            "Yellow Sticky Notes",
            "Mechanical Ergonomic Keyboard",
            "Wireless Optical Mouse",
            "USB-C Multiport Hub",
            "Dual Monitor Desk Stand",
            "Annual Software License",
            "Cloud Workspace Subscription",
            "Design Suite Monthly Plan",
            "Printer Ink Multipack",
            "Spiral Notebook Set",
            "Desk Organizer Tray",
            "HDMI Display Cable",
        ],
        "notes": [
            "monthly software subscription",
            "workstation peripheral hardware",
            "printer paper and toner refill",
            "stationery and desk supplies",
            "cloud productivity license",
            "ergonomic office equipment",
        ],
    },
    "utilities": {
        "vendors": [
            "CONEDISON POWER",
            "DUKE ENERGY",
            "VERIZON WIRELESS",
            "T-MOBILE BUSINESS",
            "SPECTRUM BUSINESS",
            "COX COMMUNICATIONS",
            "MUNICIPAL WATER WORKS",
            "METRO SEWER DISTRICT",
            "PACIFIC GAS SERVICE",
            "SOUTHERN CALIFORNIA EDISON",
            "XFINITY FIBER",
            "GOOGLE FIBER",
            "CENTURYLINK TELECOM",
            "NATIONAL GRID POWER",
            "METRO WATER AUTHORITY",
            "FRONTIER BROADBAND",
        ],
        "items": [
            "Monthly Electricity Usage",
            "Commercial Power Grid Fee",
            "Business Fiber 1G Internet",
            "Cable Modem Equipment Rental",
            "Unlimited Wireless Data Plan",
            "International Roaming Pass",
            "Municipal Water Supply Charge",
            "Wastewater Sewer Service",
            "Natural Gas Heating Usage",
            "Dedicated Broadband Line",
            "VoIP Telecom Trunk Fee",
            "Peak Kilowatt Delivery",
            "Meter Reading Service Fee",
            "Fiber Optic Network Access",
            "Cellular Voice Data Plan",
            "Stormwater Utility Assessment",
        ],
        "notes": [
            "monthly electric utility bill",
            "office broadband internet service",
            "business mobile wireless plan",
            "municipal water and sewer invoice",
            "telecom and fiber billing cycle",
            "power grid energy statement",
        ],
    },
    "other": {
        "vendors": [
            "DHL EXPRESS",
            "USPS POSTAL SERVICE",
            "PITNEY BOWES",
            "SHIPBOB LOGISTICS",
            "TRUE VALUE HARDWARE",
            "HOME DEPOT PRO",
            "LOWES CONTRACTOR",
            "ULINE PACKAGING",
            "IRON MOUNTAIN",
            "CINTAS FACILITY",
            "SERVPRO MAINTENANCE",
            "ACME CONSULTING",
            "LEGALZOOM SERVICES",
            "STATE FARM COMMERCIAL",
            "PUBLIC STORAGE",
            "NOTARY PUBLIC CENTER",
        ],
        "items": [
            "Express International Parcel",
            "Priority Ground Shipping",
            "Corrugated Packing Box",
            "Bubble Wrap Cushion Roll",
            "Heavy Duty Packing Tape",
            "Steel Tool Organizer",
            "Cordless Drill Bit Set",
            "Document Shredding Service",
            "Certified Notary Seal",
            "Commercial Janitorial Service",
            "Warehouse Storage Unit",
            "Advisory Consulting Retainer",
            "Freight Courier Pickup",
            "Postage Meter Refill",
            "General Liability Insurance",
            "Equipment Repair Labor",
        ],
        "notes": [
            "courier parcel shipping label",
            "packaging boxes and bubble wrap",
            "hardware tools and repair supplies",
            "document shredding and storage",
            "legal filing and notary fee",
            "miscellaneous contractor service",
        ],
    },
}


class MLTrainingError(Exception):
    """Raised when training data, cross-validation, or model persistence fails."""


@dataclass(frozen=True, slots=True)
class ExpenseSample:
    """Single labeled text sample used for classifier training or evaluation."""

    text: str
    category: str
    source: str = "synthetic"


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    """Precision, recall, F1 score, and support for one category."""

    category: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class TrainingReport:
    """Comprehensive training, cross-validation, and benchmark evaluation report."""

    model_path: str | None
    train_size: int
    cv_folds: int
    best_params: dict[str, Any]
    best_cv_score: float
    cv_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    labels: tuple[str, ...]
    per_class: tuple[ClassMetrics, ...]
    confusion_matrix: list[list[int]]
    classification_report_text: str
    benchmark_accuracy: float | None = None
    benchmark_macro_f1: float | None = None
    benchmark_count: int = 0
    benchmark_confusion_matrix: list[list[int]] | None = None
    benchmark_report_text: str | None = None
    benchmark_mismatches: tuple[dict[str, str], ...] = ()


def _render_synthetic_receipt(
    rng: random.Random,
    vendor: str,
    selected_items: list[str],
    note: str,
) -> str:
    """Generate varied receipt-formatted documents or concise expense memos."""
    style = rng.choice(["receipt", "receipt", "terse_receipt", "memo"])
    if style == "memo":
        item_clause = " and ".join(selected_items)
        return compose_expense_text(
            vendor=vendor,
            items=selected_items,
            cleaned_text=f"{vendor} - {item_clause} ({note})",
        )

    if style == "terse_receipt":
        single_item = selected_items[0]
        amt = round(rng.uniform(4.5, 180.0), 2)
        raw_text = "\n".join(
            [
                vendor,
                f"Date: 2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                f"{single_item} 1 ${amt:.2f}",
                f"TOTAL: ${amt:.2f}",
            ]
        )
        return compose_expense_text(vendor=vendor, items=[single_item], raw_text=raw_text)

    inv_num = f"{vendor[:2].strip() or 'INV'}-{rng.randint(1000, 9999)}"
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    date_str = f"2026-{month:02d}-{day:02d}"
    lines = [vendor, f"Invoice: {inv_num}", f"Date: {date_str}"]
    subtotal = 0.0
    for desc in selected_items:
        qty = rng.randint(1, 3)
        unit_price = round(rng.uniform(3.5, 95.0), 2)
        line_total = round(qty * unit_price, 2)
        subtotal += line_total
        lines.append(f"{desc}   {qty}   ${line_total:.2f}")
    tax = round(subtotal * 0.08, 2)
    total = round(subtotal + tax, 2)
    lines.extend(
        [
            f"SUBTOTAL: ${subtotal:.2f}",
            f"TAX: ${tax:.2f}",
            f"TOTAL: ${total:.2f}",
            "THANK YOU FOR YOUR BUSINESS",
        ]
    )
    raw_text = "\n".join(lines)
    return compose_expense_text(vendor=vendor, items=selected_items, raw_text=raw_text)


def build_synthetic_dataset(
    samples_per_class: int = ML_SYNTHETIC_SAMPLES_PER_CLASS,
    *,
    random_state: int = ML_RANDOM_STATE,
) -> list[ExpenseSample]:
    """Generate a balanced synthetic dataset across all 5 expense categories.

    The synthetic vendor catalog is strictly disjoint from ``data/labels/`` so
    subsequent benchmark evaluations on the 22 ground-truth receipts have zero
    vendor or template leakage.

    Args:
        samples_per_class: Number of samples to generate per expense category.
        random_state: Deterministic seed controlling sampling and shuffling.

    Returns:
        Shuffled list of ``ExpenseSample`` items.

    Raises:
        ValueError: If ``samples_per_class`` or ``random_state`` is invalid.
    """
    if isinstance(samples_per_class, bool) or not isinstance(samples_per_class, int) or samples_per_class < 5:
        raise ValueError(
            f"samples_per_class must be an integer >= 5, got {samples_per_class!r}."
        )
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(f"random_state must be an integer, got {random_state!r}.")

    rng = random.Random(random_state)
    samples: list[ExpenseSample] = []

    for category in ML_CATEGORIES:
        spec = _SYNTHETIC_CATALOG[category]
        vendors: list[str] = spec["vendors"]
        items: list[str] = spec["items"]
        notes: list[str] = spec["notes"]

        for idx in range(samples_per_class):
            vendor = vendors[idx % len(vendors)] if idx < len(vendors) else rng.choice(vendors)
            num_items = rng.choice([1, 2, 2, 3])
            selected_items = rng.sample(items, k=num_items)
            note = rng.choice(notes)
            text = _render_synthetic_receipt(rng, vendor, selected_items, note)
            samples.append(ExpenseSample(text=text, category=category, source="synthetic"))

    rng.shuffle(samples)
    return samples


def load_external_dataset(path: Path | str) -> list[ExpenseSample]:
    """Load optional labeled expense samples from a CSV or JSON file.

    Supported formats:
    - ``.csv`` with ``category`` and either ``text`` or ``vendor``/``items``/``raw_text`` columns.
    - ``.json`` containing a list of objects with the same fields.

    Args:
        path: Path to the CSV or JSON dataset file.

    Returns:
        Validated list of ``ExpenseSample`` records.

    Raises:
        ValueError: If ``path`` or its category/text fields are invalid.
        FileNotFoundError: If ``path`` does not exist.
        MLTrainingError: If parsing fails or no valid samples are found.
    """
    if isinstance(path, str):
        if not path.strip():
            raise ValueError("Dataset path must be non-empty.")
        file_path = Path(path)
    elif isinstance(path, Path):
        if not str(path).strip():
            raise ValueError("Dataset path must be non-empty.")
        file_path = path
    else:
        raise ValueError(f"path must be Path or str, got {type(path).__name__}.")

    if not file_path.is_file():
        raise FileNotFoundError(f"External dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    records: list[dict[str, Any]]
    try:
        if suffix == ".csv":
            with file_path.open("r", encoding="utf-8", newline="") as handle:
                records = [dict(row) for row in csv.DictReader(handle)]
        elif suffix == ".json":
            loaded = json.loads(file_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, list):
                raise MLTrainingError("JSON dataset must be a list of objects.")
            if any(not isinstance(item, dict) for item in loaded):
                raise MLTrainingError("Every entry in JSON dataset must be an object.")
            records = list(loaded)
        else:
            raise MLTrainingError(
                f"Unsupported external dataset format '{suffix}'; expected .csv or .json."
            )
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        raise MLTrainingError(f"Failed to read external dataset '{file_path}': {exc}") from exc

    allowed = set(ML_CATEGORIES)
    samples: list[ExpenseSample] = []
    for idx, rec in enumerate(records):
        raw_cat = str(rec.get("category") or rec.get("category_name") or "").strip().lower()
        if raw_cat not in allowed:
            raise MLTrainingError(
                f"Invalid category {raw_cat!r} at record {idx} in '{file_path}'; "
                f"expected one of {sorted(allowed)}."
            )
        explicit_text = rec.get("text")
        if isinstance(explicit_text, str) and explicit_text.strip():
            text = compose_expense_text(cleaned_text=explicit_text)
        else:
            raw_items = rec.get("items")
            item_list: list[str] | None = None
            if isinstance(raw_items, list):
                item_list = [
                    str(it.get("description") if isinstance(it, dict) else it)
                    for it in raw_items
                    if (isinstance(it, dict) and it.get("description")) or isinstance(it, str)
                ]
            elif isinstance(raw_items, str) and raw_items.strip():
                item_list = [part.strip() for part in raw_items.split(";") if part.strip()]
            text = compose_expense_text(
                vendor=str(rec["vendor"]) if rec.get("vendor") else None,
                items=item_list,
                cleaned_text=str(rec["cleaned_text"]) if rec.get("cleaned_text") else None,
                raw_text=str(rec["raw_text"]) if rec.get("raw_text") else None,
            )
        if not text:
            raise MLTrainingError(f"Empty expense text at record {idx} in '{file_path}'.")
        samples.append(ExpenseSample(text=text, category=raw_cat, source=file_path.name))

    if not samples:
        raise MLTrainingError(f"No labeled samples found in '{file_path}'.")
    return samples


def build_pipeline(random_state: int = ML_RANDOM_STATE) -> Pipeline:
    """Create the TF-IDF + Logistic Regression scikit-learn pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9&'-]{1,}\b",
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_on_ground_truth_labels(
    estimator: Any,
    labels_dir: Path | str = LABELS_DIR,
) -> dict[str, Any]:
    """Evaluate a fitted classifier on unseen ground-truth receipts in ``data/labels/``.

    Extracts fields from each label's ``raw_text`` using ``extract_invoice_fields``
    and builds feature strings via ``compose_expense_text`` to mirror production
    pipeline inference without training leakage.
    """
    if isinstance(labels_dir, str):
        if not labels_dir.strip():
            raise ValueError("labels_dir must be a non-empty path string.")
        lbl_dir = Path(labels_dir)
    elif isinstance(labels_dir, Path):
        if not str(labels_dir).strip():
            raise ValueError("labels_dir must be a non-empty Path.")
        lbl_dir = labels_dir
    else:
        raise ValueError(f"labels_dir must be Path or str, got {type(labels_dir).__name__}.")

    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {lbl_dir}")

    label_paths = sorted(p for p in lbl_dir.glob("*.json") if p.is_file())
    if not label_paths:
        raise MLTrainingError(f"No JSON label files found in {lbl_dir}.")

    texts: list[str] = []
    y_true: list[str] = []
    receipt_ids: list[str] = []
    vendors: list[str] = []

    for label_path in label_paths:
        try:
            payload = json.loads(label_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MLTrainingError(f"Failed to read label file '{label_path}': {exc}") from exc

        category = str(payload.get("category") or "").strip().lower()
        raw_text = str(payload.get("raw_text") or "")
        if not category or not raw_text.strip():
            raise MLTrainingError(f"Label file '{label_path}' missing category or raw_text.")

        extracted = extract_invoice_fields(raw_text)
        feature_text = compose_expense_text(
            vendor=extracted.vendor,
            items=[item.description for item in extracted.items],
            cleaned_text=extracted.cleaned_text,
            raw_text=extracted.raw_text,
        )
        texts.append(feature_text)
        y_true.append(category)
        receipt_ids.append(str(payload.get("receipt_id") or label_path.stem))
        vendors.append(str(payload.get("vendor") or extracted.vendor or ""))

    y_pred = [str(label) for label in estimator.predict(texts)]
    labels = list(ML_CATEGORIES)
    acc = float(accuracy_score(y_true, y_pred))
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report_text = str(
        classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)
    )
    mismatches = tuple(
        {
            "receipt_id": rid,
            "vendor": vendor,
            "expected": exp,
            "predicted": pred,
        }
        for rid, vendor, exp, pred in zip(receipt_ids, vendors, y_true, y_pred, strict=True)
        if exp != pred
    )

    return {
        "count": len(y_true),
        "accuracy": acc,
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm,
        "report_text": report_text,
        "mismatches": mismatches,
    }


def train_and_evaluate(
    *,
    samples: Sequence[ExpenseSample] | None = None,
    samples_per_class: int = ML_SYNTHETIC_SAMPLES_PER_CLASS,
    extra_data_path: Path | str | None = None,
    cv_folds: int = ML_CV_FOLDS,
    random_state: int = ML_RANDOM_STATE,
    model_path: Path | str | None = ML_MODEL_PATH,
    save_model: bool = True,
    eval_labels_dir: Path | str | None = LABELS_DIR,
) -> TrainingReport:
    """Train TF-IDF + Logistic Regression via GridSearchCV and evaluate with StratifiedKFold.

    Args:
        samples: Optional explicit sequence of ``ExpenseSample`` records.
        samples_per_class: Synthetic samples per class when ``samples`` is omitted.
        extra_data_path: Optional CSV/JSON path to append extra labeled samples.
        cv_folds: Number of stratified folds for GridSearchCV and OOF evaluation.
        random_state: Seed for dataset generation, CV splitting, and LogisticRegression.
        model_path: Target path for ``joblib`` serialization when ``save_model`` is True.
        save_model: Whether to persist the fitted model bundle to disk.
        eval_labels_dir: Optional directory of unseen ground-truth receipt JSON labels.

    Returns:
        ``TrainingReport`` containing CV metrics, confusion matrix, and benchmark results.

    Raises:
        ValueError: If arguments are invalid.
        MLTrainingError: If dataset size/class counts are insufficient or training fails.
    """
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 2:
        raise ValueError(f"cv_folds must be an integer >= 2, got {cv_folds!r}.")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(f"random_state must be an integer, got {random_state!r}.")
    if isinstance(save_model, bool) is False:
        raise ValueError(f"save_model must be a bool, got {type(save_model).__name__}.")

    if eval_labels_dir is not None:
        if isinstance(eval_labels_dir, str):
            if not eval_labels_dir.strip():
                raise ValueError("eval_labels_dir must be a non-empty path string or None.")
            resolved_eval_dir = Path(eval_labels_dir)
        elif isinstance(eval_labels_dir, Path):
            if not str(eval_labels_dir).strip():
                raise ValueError("eval_labels_dir must be a non-empty Path or None.")
            resolved_eval_dir = eval_labels_dir
        else:
            raise ValueError(
                f"eval_labels_dir must be Path, str, or None, got {type(eval_labels_dir).__name__}."
            )
        if not resolved_eval_dir.is_dir():
            raise FileNotFoundError(f"Labels directory not found: {resolved_eval_dir}")
    else:
        resolved_eval_dir = None

    dataset: list[ExpenseSample]
    if samples is not None:
        if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
            raise ValueError("samples must be a sequence of ExpenseSample or None.")
        dataset = []
        for idx, item in enumerate(samples):
            if not isinstance(item, ExpenseSample):
                raise ValueError(
                    f"samples[{idx}] must be an ExpenseSample, got {type(item).__name__}."
                )
            norm_text = item.text.strip() if isinstance(item.text, str) else ""
            norm_cat = item.category.strip().lower() if isinstance(item.category, str) else ""
            if not norm_text:
                raise MLTrainingError(f"samples[{idx}] has empty text.")
            if not norm_cat:
                raise MLTrainingError(f"samples[{idx}] has empty category.")
            dataset.append(
                ExpenseSample(text=norm_text, category=norm_cat, source=item.source)
            )
    else:
        dataset = build_synthetic_dataset(
            samples_per_class=samples_per_class,
            random_state=random_state,
        )
    if extra_data_path is not None:
        dataset.extend(load_external_dataset(extra_data_path))

    if not dataset:
        raise MLTrainingError("Training dataset is empty.")

    counts = Counter(sample.category for sample in dataset)
    min_class_count = min(counts.values())
    if len(counts) < 2:
        raise MLTrainingError("At least 2 distinct categories are required for classification.")
    if min_class_count < cv_folds:
        raise MLTrainingError(
            f"Smallest class has {min_class_count} sample(s), which is less than cv_folds={cv_folds}."
        )

    texts = [sample.text for sample in dataset]
    labels = [sample.category for sample in dataset]
    ordered_labels = tuple(cat for cat in ML_CATEGORIES if cat in counts) + tuple(
        sorted(cat for cat in counts if cat not in ML_CATEGORIES)
    )

    pipeline = build_pipeline(random_state=random_state)
    param_grid: dict[str, list[Any]] = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "tfidf__stop_words": [None, "english"],
        "clf__C": [0.5, 1.0, 2.0, 5.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        refit=True,
        n_jobs=1,
    )

    try:
        grid.fit(texts, labels)
        oof_preds = cross_val_predict(grid.best_estimator_, texts, labels, cv=cv, n_jobs=1)
    except Exception as exc:
        raise MLTrainingError(f"GridSearchCV training failed: {exc}") from exc

    label_list = list(ordered_labels)
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        labels, oof_preds, labels=label_list, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels, oof_preds, labels=label_list, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        labels, oof_preds, labels=label_list, average="weighted", zero_division=0
    )
    cv_acc = float(accuracy_score(labels, oof_preds))
    cm = confusion_matrix(labels, oof_preds, labels=label_list).tolist()
    report_text = str(
        classification_report(labels, oof_preds, labels=label_list, digits=4, zero_division=0)
    )

    per_class = tuple(
        ClassMetrics(
            category=cat,
            precision=float(p),
            recall=float(r),
            f1=float(f1),
            support=int(sup),
        )
        for cat, p, r, f1, sup in zip(
            label_list, precisions, recalls, f1s, supports, strict=True
        )
    )

    benchmark_accuracy: float | None = None
    benchmark_macro_f1: float | None = None
    benchmark_count = 0
    benchmark_cm: list[list[int]] | None = None
    benchmark_report_text: str | None = None
    benchmark_mismatches: tuple[dict[str, str], ...] = ()

    if resolved_eval_dir is not None:
        bench = evaluate_on_ground_truth_labels(grid.best_estimator_, resolved_eval_dir)
        benchmark_accuracy = bench["accuracy"]
        benchmark_macro_f1 = bench["macro_f1"]
        benchmark_count = bench["count"]
        benchmark_cm = bench["confusion_matrix"]
        benchmark_report_text = bench["report_text"]
        benchmark_mismatches = bench["mismatches"]

    saved_path_str: str | None = None
    if save_model:
        if model_path is None or not str(model_path).strip():
            raise ValueError("model_path must be a non-empty Path or str when save_model=True.")
        target_path = Path(model_path)
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            bundle = {
                "pipeline": grid.best_estimator_,
                "classes": tuple(str(c) for c in grid.best_estimator_.classes_),
                "model_version": "1.0.0",
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "random_state": random_state,
                "cv_folds": cv_folds,
                "train_size": len(dataset),
                "best_params": dict(grid.best_params_),
                "best_cv_f1_macro": float(grid.best_score_),
                "oof_accuracy": cv_acc,
                "oof_macro_f1": float(macro_f1),
                "oof_weighted_f1": float(weighted_f1),
            }
            joblib.dump(bundle, target_path)
        except OSError as exc:
            raise MLTrainingError(f"Failed to save model to '{target_path}': {exc}") from exc
        saved_path_str = str(target_path)
        logger.info("Saved trained expense classifier to '%s'.", target_path)

    logger.info(
        "Training complete: samples=%d cv_folds=%d best_cv_f1=%.4f oof_acc=%.4f oof_macro_f1=%.4f",
        len(dataset),
        cv_folds,
        float(grid.best_score_),
        cv_acc,
        float(macro_f1),
    )

    return TrainingReport(
        model_path=saved_path_str,
        train_size=len(dataset),
        cv_folds=cv_folds,
        best_params=dict(grid.best_params_),
        best_cv_score=float(grid.best_score_),
        cv_accuracy=cv_acc,
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f1),
        weighted_f1=float(weighted_f1),
        labels=tuple(label_list),
        per_class=per_class,
        confusion_matrix=cm,
        classification_report_text=report_text,
        benchmark_accuracy=benchmark_accuracy,
        benchmark_macro_f1=benchmark_macro_f1,
        benchmark_count=benchmark_count,
        benchmark_confusion_matrix=benchmark_cm,
        benchmark_report_text=benchmark_report_text,
        benchmark_mismatches=benchmark_mismatches,
    )


def _format_confusion_matrix(labels: Sequence[str], matrix: Sequence[Sequence[int]]) -> str:
    """Format a labeled confusion matrix table."""
    col_width = max(10, *(len(lbl) + 2 for lbl in labels))
    header = f"{'actual\\pred':<{col_width}}" + "".join(f"{lbl:>{col_width}}" for lbl in labels)
    lines = [header, "-" * len(header)]
    for lbl, row in zip(labels, matrix, strict=True):
        lines.append(f"{lbl:<{col_width}}" + "".join(f"{val:>{col_width}}" for val in row))
    return "\n".join(lines)


def format_training_report(report: TrainingReport) -> str:
    """Render a human-readable summary of CV and unseen benchmark evaluation."""
    lines = [
        "ML Expense Classifier Training & Evaluation Report",
        "=" * 80,
        f"Training samples     : {report.train_size}",
        f"Stratified CV folds  : {report.cv_folds}",
        f"Best GridSearchCV F1 : {report.best_cv_score:.4f}",
        f"Best hyperparameters : {report.best_params}",
        f"OOF Accuracy         : {report.cv_accuracy * 100:.2f}%",
        f"OOF Macro F1         : {report.macro_f1:.4f}",
        f"OOF Weighted F1      : {report.weighted_f1:.4f}",
        f"Saved model path     : {report.model_path or '(not saved)'}",
        "-" * 80,
        "Out-of-Fold Classification Report (StratifiedKFold):",
        report.classification_report_text.rstrip(),
        "-" * 80,
        "Out-of-Fold Confusion Matrix:",
        _format_confusion_matrix(report.labels, report.confusion_matrix),
    ]

    if report.benchmark_count > 0 and report.benchmark_accuracy is not None:
        lines.extend(
            [
                "=" * 80,
                f"Unseen Ground-Truth Receipts Benchmark (n={report.benchmark_count}, zero training overlap):",
                f"Benchmark Accuracy   : {report.benchmark_accuracy * 100:.2f}%",
                f"Benchmark Macro F1   : {(report.benchmark_macro_f1 or 0.0):.4f}",
                "-" * 80,
                (report.benchmark_report_text or "").rstrip(),
                "-" * 80,
                "Benchmark Confusion Matrix:",
                _format_confusion_matrix(
                    report.labels, report.benchmark_confusion_matrix or []
                ),
            ]
        )
        if report.benchmark_mismatches:
            lines.append("Benchmark Mismatches:")
            for m in report.benchmark_mismatches:
                lines.append(
                    f"  - {m['receipt_id']} ({m['vendor']}): "
                    f"predicted={m['predicted']} expected={m['expected']}"
                )
        else:
            lines.append("Benchmark Mismatches: none")

    lines.append("=" * 80)
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``python -m ml.train``."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the TF-IDF + Logistic Regression expense classifier."
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=ML_SYNTHETIC_SAMPLES_PER_CLASS,
        help="Number of synthetic training samples generated per category.",
    )
    parser.add_argument(
        "--extra-data",
        type=Path,
        default=None,
        help="Optional CSV or JSON file with additional labeled expense examples.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=ML_CV_FOLDS,
        help="Number of StratifiedKFold splits for GridSearchCV.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=ML_RANDOM_STATE,
        help="Random seed for dataset generation and model training.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=ML_MODEL_PATH,
        help="Output path for the joblib model bundle.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=LABELS_DIR,
        help="Directory of unseen ground-truth receipt JSON labels for benchmark eval.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run training and evaluation without writing a joblib model file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to train, evaluate, and save the ML expense classifier."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        report = train_and_evaluate(
            samples_per_class=args.samples_per_class,
            extra_data_path=args.extra_data,
            cv_folds=args.cv_folds,
            random_state=args.random_state,
            model_path=args.model_out,
            save_model=not args.no_save,
            eval_labels_dir=args.labels_dir,
        )
    except (FileNotFoundError, ValueError, MLTrainingError) as exc:
        logger.error("ML training failed: %s", exc)
        return 1

    sys.stdout.write(format_training_report(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
