"""Unit and integration tests for ml.predict."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import ML_CATEGORIES
from ml.predict import (
    ExpenseClassifier,
    ModelLoadError,
    PredictionResult,
    compose_expense_text,
    load_classifier,
    main as predict_main,
    predict_expense,
    predict_invoice_category,
)
from ml.train import train_and_evaluate
from nlp.extract import ExtractedInvoice, ExtractedLineItem


@pytest.fixture(scope="module")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train and persist an isolated classifier model once for prediction tests."""
    model_path = tmp_path_factory.mktemp("ml_models") / "test_classifier.joblib"
    train_and_evaluate(
        samples_per_class=20,
        cv_folds=3,
        random_state=42,
        model_path=model_path,
        save_model=True,
        eval_labels_dir=None,
    )
    return model_path


def test_compose_expense_text_and_validation() -> None:
    """Verify feature text composition strips receipt boilerplate and validates inputs."""
    composed = compose_expense_text(
        vendor="PEETS COFFEE",
        items=["Iced Latte", "Almond Croissant"],
        raw_text="PEETS COFFEE\nInvoice: PC-101\nDate: 2026-10-05\nSUBTOTAL: $10.00\nTAX: $0.80\nTOTAL: $10.80\nTHANK YOU FOR YOUR BUSINESS",
    )
    assert "PEETS COFFEE" in composed
    assert "Iced Latte" in composed
    assert "SUBTOTAL" not in composed
    assert "THANK YOU" not in composed
    assert "PC-101" not in composed
    assert "2026-10-05" not in composed
    assert compose_expense_text() == ""

    # Vendor/item names beginning with "TOTAL" or "TAX" must NOT be stripped as summary lines.
    total_wireless = compose_expense_text(
        raw_text="TOTAL WIRELESS\nTAX CONSULTING LLC\nUnlimited Data Plan 1 $45.00\nTOTAL: $45.00"
    )
    assert "TOTAL WIRELESS" in total_wireless
    assert "TAX CONSULTING LLC" in total_wireless
    assert "$45.00" in total_wireless
    assert "TOTAL: $45.00" not in total_wireless

    # Merged CamelCase OCR tokens must be split cleanly.
    camel = compose_expense_text(raw_text="ADOBE SYSTEMS\nCreativeCloudPlan 1 $59.99\nCarWash 1 $11.00")
    assert "Creative Cloud Plan" in camel
    assert "Car Wash" in camel

    with pytest.raises(ValueError):
        compose_expense_text(vendor=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compose_expense_text(items="not_a_sequence")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compose_expense_text(items=["valid", 99])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        compose_expense_text(cleaned_text="", raw_text=123)  # type: ignore[arg-type]


def test_expense_classifier_predict_text_batch_and_invoice(trained_model_path: Path) -> None:
    """Verify text, batch, and ExtractedInvoice prediction outputs and probability calibration."""
    clf = load_classifier(model_path=trained_model_path)
    assert clf.is_loaded is True
    assert set(clf.classes) == set(ML_CATEGORIES)
    assert clf.metadata["train_size"] == 100

    res = clf.predict_text("Southwest Airlines economy flight and hotel stay")
    assert isinstance(res, PredictionResult)
    assert res.category == "travel"
    assert 0.0 < res.confidence <= 1.0
    assert set(res.probabilities.keys()) == set(ML_CATEGORIES)
    assert sum(res.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert res.confidence == pytest.approx(res.probabilities[res.category], abs=1e-6)

    batch = clf.predict_batch(
        [
            "Peets Coffee espresso and bagel",
            "Verizon Wireless monthly fiber internet",
            "Logitech ergonomic keyboard and toner",
            "DHL Express international parcel shipping",
        ]
    )
    assert [item.category for item in batch] == ["food", "utilities", "office", "other"]

    extracted = ExtractedInvoice(
        vendor="DUNKIN DONUTS",
        items=[ExtractedLineItem(description="Iced Coffee", quantity=1, unit_price=4.5, line_total=4.5)],
        raw_text="DUNKIN DONUTS\nIced Coffee 1 $4.50\nTOTAL: $4.50",
    )
    inv_res = predict_invoice_category(extracted, classifier=clf)
    assert inv_res.category == "food"
    assert clf(extracted) == "food"

    # ExtractedInvoice with only raw_text (cleaned_text defaults to "") must still use raw_text.
    raw_only_inv = ExtractedInvoice(
        raw_text="VERIZON WIRELESS\nUnlimited Data Plan 1 $85.00\nTOTAL: $85.00"
    )
    raw_only_res = clf.predict_invoice(raw_only_inv)
    assert raw_only_res.category == "utilities"
    assert raw_only_res.text != ""
    assert raw_only_res.confidence > 0.0

    # Convenience function loading directly from disk
    direct = predict_expense("Municipal water and sewer utility bill", model_path=trained_model_path)
    assert direct.category == "utilities"

    # Empty ExtractedInvoice falls back cleanly without crashing
    empty_res = clf.predict_invoice(ExtractedInvoice())
    assert empty_res.category == "other"
    assert empty_res.confidence == 0.0
    assert empty_res.is_low_confidence is True

    # Numeric/punctuation-only text yields all-zero TF-IDF vector without crashing
    numeric_res = clf.predict_text("12345 $$$ 99.99")
    assert numeric_res.category in ML_CATEGORIES
    assert sum(numeric_res.probabilities.values()) == pytest.approx(1.0, abs=1e-4)


def test_expense_classifier_error_paths(tmp_path: Path, trained_model_path: Path) -> None:
    """Verify missing/corrupt model files and invalid inputs raise explicit errors."""
    with pytest.raises(ModelLoadError):
        ExpenseClassifier(model_path=tmp_path / "does_not_exist.joblib")

    with pytest.raises(ModelLoadError):
        ExpenseClassifier(model_path=tmp_path)

    corrupt_file = tmp_path / "corrupt.joblib"
    corrupt_file.write_bytes(b"corrupt joblib payload")
    with pytest.raises(ModelLoadError):
        ExpenseClassifier(model_path=corrupt_file)

    wrong_bundle = tmp_path / "wrong_bundle.joblib"
    joblib.dump({"not_a_pipeline": 42}, wrong_bundle)
    with pytest.raises(ModelLoadError):
        ExpenseClassifier(model_path=wrong_bundle)

    unfitted_bundle = tmp_path / "unfitted.joblib"
    joblib.dump(
        {
            "pipeline": Pipeline(
                [("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())]
            )
        },
        unfitted_bundle,
    )
    with pytest.raises(ModelLoadError):
        ExpenseClassifier(model_path=unfitted_bundle)

    unloaded = ExpenseClassifier(model_path=trained_model_path, auto_load=False)
    assert unloaded.is_loaded is False
    with pytest.raises(ModelLoadError):
        unloaded.predict_text("coffee")

    clf = load_classifier(model_path=trained_model_path)
    with pytest.raises(ValueError):
        ExpenseClassifier(model_path="")
    with pytest.raises(ValueError):
        ExpenseClassifier(model_path=trained_model_path, min_confidence=1.5)
    with pytest.raises(ValueError):
        clf.predict_text("")
    with pytest.raises(ValueError):
        clf.predict_batch([])
    with pytest.raises(ValueError):
        clf.predict_batch(["valid", "   "])
    with pytest.raises(ValueError):
        clf.predict_invoice("not_an_invoice")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        predict_expense("coffee", classifier="not_a_classifier")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        predict_invoice_category(ExtractedInvoice(), classifier="not_a_classifier")  # type: ignore[arg-type]


def test_predict_cli_entrypoint(
    trained_model_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify python -m ml.predict CLI table/JSON output and missing-model failure exit code."""
    exit_ok = predict_main(
        [
            "--model",
            str(trained_model_path),
            "--text",
            "Peets Coffee espresso and croissant",
            "--json",
        ]
    )
    assert exit_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["category"] == "food"
    assert sum(payload[0]["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)

    assert predict_main(["--model", str(tmp_path / "missing.joblib")]) == 1
